"""
LoRA fine-tuning experiment (Hu et al., 2021, "LoRA: Low-Rank Adaptation of Large Language Models").

Takes the GPT that mini_gpt.py pretrained on TinyStories and teaches it Shakespeare in three ways,
with the same data, number of steps and batch size:
    lora     freeze every pretrained weight matrix W and train only a low-rank "diff" AB,
             so each adapted layer computes x(W + AB). With lora_train_vocab = True, the token
             embeddings and the output layer are trained fully as well (shown as lora+vocab)
    full     train every weight, starting from the pretrained ones
    scratch  train a new model of the same size from random weights, with no pretraining

Run mini_gpt.py first (it saves ckpt_tinystories.pt), then: python lora_finetune.py
"""
import math
import os
import time
import torch
import torch.nn as nn

import mini_gpt as G # the model classes; mini_gpt's data loading and training run only when it is the main script
from regex_tokenizer import RegexTokenizer # importing mini_gpt put ../mini-tokenizer on the path

# settings
pretrained = 'ckpt_tinystories.pt' # saved by mini_gpt.py
finetune_file = 'input.txt' # Shakespeare
methods = ['lora', 'full', 'scratch']
max_iters = 1000
eval_interval = 250
eval_iters = 50
batch_size = 32
# LoRA's new weights start at zero and are few, so they take a larger step. Full fine-tuning takes a smaller one,
# so it doesn't wipe out what pretraining learned. Scratch uses the pretraining rate.
learning_rate = {'lora': 1e-3, 'full': 3e-4, 'scratch': 1e-3}
lora_rank = 8 # k on the slide: A is d x k, B is k x d
lora_alpha = 16 # AB is scaled by alpha / rank, so changing the rank doesn't change the size of the update
lora_targets = ('query', 'value') # which weight matrices get a LoRA diff: any of 'query', 'key', 'value', 'proj', 'ffwd'
# Also train the token embedding table and lm_head fully (the vocabulary layers). Tokens that were rare in
# pretraining, such as Shakespeare's capitalised speaker names, have embedding and output rows that pretraining
# barely trained, and a low-rank diff on attention can't fix them. Costs 2 * vocab_size * n_embd more trainable
# weights (and adapter file size), which is still far less than full fine-tuning in a large model.
lora_train_vocab = False
prompt = 'Once upon a time' # a TinyStories opening, to see whether the style has changed
sample_tokens = 150
# ------------

here = os.path.dirname(os.path.abspath(__file__))

# Rebuild the model with the sizes it was pretrained with. The model classes read these settings from
# mini_gpt's module globals when a model is built, so setting them here is enough.
checkpoint = torch.load(os.path.join(here, pretrained), map_location='cpu')
for k, v in checkpoint['config'].items():
    setattr(G, k, v)
G.batch_size = batch_size

# Fine-tune with the pretraining tokenizer: row i of the embedding table belongs to token id i, so the ids must
# keep their meaning. The tokenizer works on bytes, so it can encode Shakespeare too, only in more tokens.
tokenizer = RegexTokenizer()
tokenizer.load(os.path.join(here, checkpoint['tokenizer']))
with open(os.path.join(here, finetune_file), 'r', encoding='utf-8') as f:
    text = f.read()
data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
n = int(0.9 * len(data))
G.train_data, G.val_data = data[:n], data[n:] # G.get_batch samples from these
print(f"{finetune_file}: {len(data):,} tokens, {len(text) / len(data):.2f} characters per token")

class LoRALinear(nn.Module):
    """ Wraps a pretrained nn.Linear: output = x W + x A B · (alpha / rank), with W frozen.
    On the slide W is d x d. Here W can be any shape, in_features x out_features:
        A: in_features x rank    projects x down to a few numbers
        B: rank x out_features   projects them back up
    so AB has the shape of W but only rank * (in + out) numbers behind it. """

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(base.in_features, rank))
        nn.init.kaiming_uniform_(self.A.T, a=math.sqrt(5)) # the same random start nn.Linear uses
        # B starts at zero, so AB = 0 and the model starts out exactly as pretrained
        self.B = nn.Parameter(torch.zeros(rank, base.out_features))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + (x @ self.A @ self.B) * self.scale # x(W + AB), without ever building AB

    @torch.no_grad()
    def merged(self):
        """ Fold AB into W and return a plain nn.Linear: no extra cost at inference.
        nn.Linear stores its weight transposed (out_features x in_features), hence the .T """
        self.base.weight += self.scale * (self.A @ self.B).T
        return self.base

def add_lora(model):
    """ Freeze the whole model, then wrap each targeted nn.Linear in a LoRALinear. """
    for p in model.parameters():
        p.requires_grad_(False)
    for module in list(model.modules()): # a list, because the loop replaces modules
        if isinstance(module, G.Head):
            for name in ('query', 'key', 'value'):
                if name in lora_targets:
                    setattr(module, name, LoRALinear(getattr(module, name), lora_rank, lora_alpha))
        elif isinstance(module, G.MultiHeadAttention) and 'proj' in lora_targets:
            module.proj = LoRALinear(module.proj, lora_rank, lora_alpha)
        elif isinstance(module, G.FeedForward) and 'ffwd' in lora_targets:
            module.net[0] = LoRALinear(module.net[0], lora_rank, lora_alpha) # n_embd -> 4 * n_embd
            module.net[2] = LoRALinear(module.net[2], lora_rank, lora_alpha) # 4 * n_embd -> n_embd

def merge_lora(model):
    """ Replace every LoRALinear with its merged nn.Linear. """
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, name, child.merged())

def build(method):
    torch.manual_seed(1337) # the same random start for every method
    model = G.GPTLanguageModel()
    if method != 'scratch':
        model.load_state_dict(checkpoint['model'])
    if method == 'lora':
        add_lora(model)
        if lora_train_vocab: # train these fully, alongside the LoRA weights
            for layer in (model.token_embedding_table, model.lm_head):
                for p in layer.parameters():
                    p.requires_grad_(True)
    return model.to(G.device)

@torch.no_grad()
def val_loss(model):
    """ Mean loss over the same eval_iters val batches every time, so the methods are compared fairly. """
    rng = torch.get_rng_state()
    torch.manual_seed(0)
    model.eval()
    loss = sum(model(*G.get_batch('val'))[1].item() for _ in range(eval_iters)) / eval_iters
    model.train()
    torch.set_rng_state(rng) # leave the training batches as they were
    return loss

@torch.no_grad()
def sample(model):
    torch.manual_seed(42)
    model.eval()
    context = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=G.device)
    out = tokenizer.decode(model.generate(context, max_new_tokens=sample_tokens)[0].tolist())
    model.train()
    return out

pretrained_model = build('pretrained')
print(f"pretrained model: {sum(p.numel() for p in pretrained_model.parameters()) / 1e6:.2f}M parameters, "
      f"Shakespeare val loss before fine-tuning {val_loss(pretrained_model):.4f}")
samples = {'pretrained (before fine-tuning)': sample(pretrained_model)}
del pretrained_model

results = {}
for method in methods:
    name = 'lora+vocab' if method == 'lora' and lora_train_vocab else method
    print(f"\n=== {name}")
    model = build(method)
    params = [p for p in model.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in params)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable parameters: {trainable:,} of {total:,} ({trainable / total:.2%})")
    optimizer = torch.optim.AdamW(params, lr=learning_rate[method]) # only the trainable weights get optimizer state
    start = time.time()
    for step in range(max_iters):
        if step % eval_interval == 0:
            print(f"step {step}: val loss {val_loss(model):.4f}")
        xb, yb = G.get_batch('train')
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    seconds = time.time() - start
    final = val_loss(model)
    print(f"step {max_iters}: val loss {final:.4f} ({seconds:.0f}s)")

    if method == 'lora':
        # What LoRA needs to keep: every weight it trained (A and B for each adapted layer, plus the vocabulary
        # layers if lora_train_vocab). The pretrained file stays as it is. To use the adapter later: build the
        # pretrained model, call add_lora (and unfreeze the vocabulary layers), then
        # model.load_state_dict(file['adapter'], strict=False).
        adapter = {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad}
        adapter_path = os.path.join(here, 'lora_shakespeare.pt')
        torch.save({'adapter': adapter, 'rank': lora_rank, 'alpha': lora_alpha, 'targets': lora_targets,
                    'train_vocab': lora_train_vocab, 'pretrained': pretrained}, adapter_path)
        stored = os.path.getsize(adapter_path)
        # merging AB into W gives a plain model with the same outputs
        model.eval()
        x, _ = G.get_batch('val')
        before = model(x)[0]
        merge_lora(model)
        diff = (model(x)[0] - before).abs().max().item()
        model.train()
        print(f"saved the adapter to {os.path.basename(adapter_path)}; merged into W, outputs change by at most {diff:.1e}")
    else:
        stored = sum(v.numel() * v.element_size() for v in model.state_dict().values()) # a full copy of the model
    results[name] = dict(trainable=trainable, val=final, seconds=seconds, stored=stored)
    samples[name] = sample(model)
    del model, optimizer

print(f"\n{'method':10} {'trainable':>12} {'Shakespeare val loss':>21} {'time':>6} {'to store':>10}")
for method, r in results.items():
    print(f"{method:10} {r['trainable']:>12,} {r['val']:>21.4f} {r['seconds']:>5.0f}s {r['stored'] / 1e6:>8.2f}MB")
for name, text in samples.items():
    print(f"\n--- {name}\n{text}")
