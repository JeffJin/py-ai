"""
Fine-tune a model that mini_gpt.py pre-trained: start from its saved weights instead of random ones, and
continue training on a different, smaller text.

    python mini_gpt.py    # 1. pre-train on TinyStories, writes tinystories_gpt.pt
    python finetune.py    # 2. adapt it to Shakespeare, writes tinystories_gpt_finetuned_shakespeare.pt

The training loop is the same as in pre-training. What changes is marked (1) to (5) below:
  (1) the model's shape comes from the checkpoint, not from settings in this file
  (2) the weights start from the checkpoint
  (3) the new text is encoded with the OLD tokenizer
  (4) the learning rate is about 10x smaller, and there are far fewer steps
  (5) optionally, the first blocks are frozen
"""
import os
import torch
import mini_gpt # importing it only defines the model; it doesn't train
from regex_tokenizer import RegexTokenizer # mini_gpt put its folder on sys.path

# hyperparameters
here = os.path.dirname(os.path.abspath(__file__))
checkpoint_path = os.path.join(here, 'tinystories_gpt.pt') # the pre-trained model
data_path = os.path.join(here, 'input.txt') # the new text: tiny shakespeare
out_path = os.path.join(here, 'tinystories_gpt_finetuned_shakespeare.pt')
batch_size = 16
max_iters = 500 # (4) pre-training: 5000
learning_rate = 3e-5 # (4) pre-training: 3e-4. Large steps would wipe out what the model already knows
eval_interval = 50
eval_iters = 50
n_frozen_blocks = 0 # (5) 0 trains everything. k > 0 freezes the embeddings and the first k blocks: faster, less memory, less overfitting
device = mini_gpt.device
# ------------
torch.manual_seed(1337)

if not os.path.exists(checkpoint_path):
    raise SystemExit(f"{checkpoint_path} not found: run mini_gpt.py first to pre-train a model")
ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
config = ckpt['config']
if config['objective'] != 'gpt':
    raise SystemExit("this script fine-tunes a 'gpt' checkpoint, not a 'bert' one")

# (1) Rebuild the same architecture. mini_gpt's classes read their sizes from its module-level settings, so
# overwrite those with the checkpoint's values before creating the model.
for name, value in config.items():
    setattr(mini_gpt, name, value)
block_size = config['block_size']
model = mini_gpt.GPTLanguageModel().to(device)

# (2) Replace the random initial weights. This raises an error if any name or shape doesn't match.
model.load_state_dict(ckpt['model'])
print(f"loaded {os.path.basename(checkpoint_path)}: step {ckpt['step']}, val loss {ckpt['val_loss']:.4f} on its own dataset")

# (3) Token id 300 means whatever it meant in pre-training, so the tokenizer must be the same one. A tokenizer
# trained on the new text would give every id a new meaning and make the loaded embeddings useless.
tokenizer = RegexTokenizer()
tokenizer.load(os.path.join(here, ckpt['tokenizer']))

with open(data_path, 'r', encoding='utf-8') as f:
    text = f.read()
n = int(0.9*len(text)) # first 90% will be train, rest val
train_data = torch.tensor(tokenizer.encode(text[:n]), dtype=torch.long)
val_data = torch.tensor(tokenizer.encode(text[n:]), dtype=torch.long)
print(f"{len(train_data)} train tokens, {len(val_data)} val tokens")

# (5) Frozen parameters get no gradient and are never updated.
if n_frozen_blocks > 0:
    frozen = [model.token_embedding_table, *model.blocks[:n_frozen_blocks]]
    if config['pos_encoding'] == 'learned':
        frozen.append(model.position_embedding_table)
    for module in frozen:
        module.requires_grad_(False)
trainable = [p for p in model.parameters() if p.requires_grad]
print(f"training {sum(p.numel() for p in trainable)/1e6:.2f} of {sum(p.numel() for p in model.parameters())/1e6:.2f} M parameters")

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]) # x shifted left by one
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {split: sum(model(*get_batch(split))[1].item() for _ in range(eval_iters)) / eval_iters
           for split in ('train', 'val')}
    model.train()
    return out

@torch.no_grad()
def sample(prompt='\n', max_new_tokens=200):
    model.eval() # turn dropout off
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    out = tokenizer.decode(model.generate(idx, max_new_tokens)[0].tolist())
    model.train()
    return out

print('--- sample before fine-tuning ---', sample(), sep='\n')

optimizer = torch.optim.AdamW(trainable, lr=learning_rate) # a fresh optimizer: this is a new training run
best_val_loss = float('inf')
best_step = 0
for iter in range(max_iters + 1):

    if iter % eval_interval == 0 or iter == max_iters:
        losses = estimate_loss() # step 0 is the pre-trained model on the new text: the number to beat
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        if losses['val'] < best_val_loss:
            best_val_loss = losses['val']
            if iter > 0: # keep only the best model: on a text this small, overfitting starts early
                torch.save({**ckpt, 'model': model.state_dict(), 'step': iter, 'val_loss': best_val_loss}, out_path + '.tmp')
                os.replace(out_path + '.tmp', out_path)
                best_step = iter
    if iter == max_iters:
        break

    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# sample from the best weights, which may not be the last ones
if best_step > 0:
    print(f"best: step {best_step}, val loss {best_val_loss:.4f}, saved to {out_path}")
    model.load_state_dict(torch.load(out_path, map_location=device, weights_only=True)['model'])
else:
    print('no step beat the pre-trained model, so nothing was saved')
print('--- sample after fine-tuning ---', sample(), sep='\n')
