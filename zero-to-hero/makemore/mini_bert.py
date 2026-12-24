"""
BERT-style masked language modelling (Devlin et al., 2018): hide some tokens at random and train the model
to recover them from the context on both sides. The causal counterpart is mini_gpt.py.
"""
import math
import os
import sys
import torch
import torch.nn as nn
from torch.nn import functional as F

# the BPE tokenizer lives in the sibling folder ../mini-tokenizer
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'mini-tokenizer'))
from regex_tokenizer import RegexTokenizer

# hyperparameters: a small model that trains in minutes; BERT-base sizes are far too big for this data
batch_size = 64 # how many independent sequences will we process in parallel?
block_size = 128 # what is the maximum context length for predictions? (BERT: 512)
max_iters = 5000
eval_interval = 500
learning_rate = 1e-3
device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu' # mps: Apple GPU
eval_iters = 50
n_embd = 256 # BERT-base: 768
n_head = 4 # BERT-base: 12 (head_size = 256 // 4 = 64)
n_layer = 4 # BERT-base: 12
dropout = 0.1 # BERT: 0.1
pos_encoding = 'learned' # 'learned' (BERT: trained table), 'sinusoidal' (original Transformer: fixed sin/cos) or 'rope' (LLaMA: rotate q and k)
attention = 'manual' # 'manual' (the written-out softmax(q·kᵀ/√d)·v in Head) or 'flash' (PyTorch's fused version: same result, never stores the T×T matrix)
use_bf16 = False # True: run matrix math in 16-bit bfloat16 (half the memory, faster on CUDA GPUs from the RTX 30 series on); weights stay 32-bit
mask_prob = 0.15 # fraction of positions picked as prediction targets (BERT: 0.15)
dataset = 'tinystories' # 'tinystories' (22 MB of simple stories) or 'shakespeare' (1 MB)
bpe_vocab_size = {'shakespeare': 512, 'tinystories': 2048}[dataset] # 256 bytes + learned merges (BERT: 30522 WordPiece tokens)
# ------------
if attention not in ('manual', 'flash'):
    raise ValueError(f"attention must be 'manual' or 'flash', got {attention!r}")

torch.manual_seed(1337)

# shakespeare: wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
# tinystories: curl -L -o tinystories.txt https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
#              (22 MB of short, simple stories. It is the dataset's validation file; here it is split into our own train and val)
data_file = {'shakespeare': 'input.txt', 'tinystories': 'tinystories.txt'}[dataset]
with open(os.path.join(here, data_file), 'r', encoding='utf-8') as f:
    text = f.read()
text = text.replace('<|endoftext|>', '') # the separator between stories

# Train and test splits. Split the text before tokenizing, so the tokenizer never learns from the val text
n = int(0.9*len(text)) # first 90% will be train, rest val
train_text, val_text = text[:n], text[n:]

# BPE tokenizer: learn the merges once, then reuse the saved file on later runs.
# Delete the .model file if the data file changes: the merges, and so the meaning of every id, depend on it.
tokenizer = RegexTokenizer()
tokenizer_prefix = os.path.join(here, f'{dataset}_bpe{bpe_vocab_size}')
if os.path.exists(tokenizer_prefix + '.model'):
    tokenizer.load(tokenizer_prefix + '.model')
else:
    print('training the tokenizer...')
    tokenizer.train(train_text, bpe_vocab_size)
    tokenizer.save(tokenizer_prefix)
encode = tokenizer.encode # encoder: take a string, output a list of integers
decode = tokenizer.decode # decoder: take a list of integers, output a string

# One extra token, [MASK], that never occurs in the text. It takes the id after the last BPE token.
n_tokens = len(tokenizer.vocab)
mask_token = n_tokens
vocab_size = n_tokens + 1
tokenizer.vocab[mask_token] = b'_' # how decode displays [MASK]

train_data = torch.tensor(encode(train_text), dtype=torch.long)
val_data = torch.tensor(encode(val_text), dtype=torch.long)
# losses are per token; divide by this to compare with a character-level model
print(f"{len(text) / (len(train_data) + len(val_data)):.2f} characters per token")

def mask_tokens(tokens):
    """ BERT's corruption. Pick mask_prob of the positions as targets, and of those replace
        80% with [MASK], 10% with a random token, and leave 10% unchanged.
    Returns x (the corrupted input) and y (the original token at picked positions, -100 elsewhere;
    F.cross_entropy skips -100 by default, so only picked positions count in the loss). """
    picked = torch.rand(tokens.shape) < mask_prob
    y = tokens.masked_fill(~picked, -100)
    r = torch.rand(tokens.shape) # one draw per position decides which of the three cases applies
    x = tokens.masked_fill(picked & (r < 0.8), mask_token)
    x = torch.where(picked & (r >= 0.8) & (r < 0.9), torch.randint(n_tokens, tokens.shape), x)
    return x, y

# data loading
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    x, y = mask_tokens(x) # targets are the hidden tokens themselves, not shifted
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

@torch.no_grad()
def mask_accuracy():
    """ How often the model recovers a [MASK] in the val text, over eval_iters batches.
    Returns top-1 accuracy, top-5 accuracy, and the baseline of always guessing the most common token. """
    model.eval()
    most_common = train_data.bincount().argmax().item()
    top1 = top5 = base = total = 0
    for _ in range(eval_iters):
        x, y = get_batch('val')
        hidden = x == mask_token # skip the picked tokens that were left visible or replaced at random
        logits, _ = model(x)
        answer = y[hidden]                                     # (N,)
        best5 = logits[hidden][:, :n_tokens].topk(5).indices   # (N, 5), most likely first
        top1 += (best5[:, 0] == answer).sum().item()
        top5 += (best5 == answer[:, None]).sum().item()
        base += (answer == most_common).sum().item()
        total += len(answer)
    model.train()
    return top1 / total, top5 / total, base / total

def rope_cache(max_len, d, base=10000.0):
    """ cos/sin tables for Rotary Position Embedding (Su et al., 2021, "RoFormer").
    Dimension pair (2i, 2i+1) at position m is rotated by the angle m·θ_i, θ_i = base^(-2i/d):
    the same frequencies as the sinusoidal encoding, used as rotation angles instead of added values.
    Returns cos, sin, each (max_len, d/2). """
    assert d % 2 == 0, "RoPE needs an even head_size"
    theta = base ** (-torch.arange(0, d, 2, dtype=torch.float32) / d) # (d/2,)
    pos = torch.arange(max_len, dtype=torch.float32)                 # (max_len,)
    angles = torch.outer(pos, theta)                                 # (max_len, d/2): m·θ_i
    return angles.cos(), angles.sin()

def apply_rope(x, cos, sin):
    """ Rotate each pair (x_2i, x_2i+1) of x (..., T, d) by its angle, a 2D rotation:
        x'_2i   = x_2i·cos − x_2i+1·sin
        x'_2i+1 = x_2i·sin + x_2i+1·cos
    For a rotated query at position m and key at position n, q'·k' depends only on (m − n):
    rotating both by their own angle leaves just the difference. """
    x1, x2 = x[..., 0::2], x[..., 1::2] # (..., T, d/2) each
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1) # (..., T, d/2, 2)
    return out.flatten(-2) # interleave the pairs back: (..., T, d)

class RotaryEmbedding(nn.Module):
    """ Holds the RoPE cos/sin tables and applies the rotation. The tables depend only on
    (position, head_size), never on the layer or head, so the model builds ONE instance and
    every Head gets that same object: one copy of the tables instead of n_layer * n_head copies. """

    def __init__(self, head_size, max_len):
        super().__init__()
        cos, sin = rope_cache(max_len, head_size)
        # fixed tables, not parameters; persistent=False keeps them out of the state_dict
        self.register_buffer('cos', cos, persistent=False)
        self.register_buffer('sin', sin, persistent=False)

    def forward(self, x):
        T = x.shape[-2]
        return apply_rope(x, self.cos[:T], self.sin[:T]) # tables sliced to (T, hs/2)

class Head(nn.Module):
    """ one head of self-attention """

    def __init__(self, head_size, rope=None):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # the shared RotaryEmbedding (or None). Assigning the same module object in every head
        # registers it in each, but PyTorch stores a reference, so its buffers exist once.
        self.rope = rope

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # input of size (batch, time-step, channels)
        # output of size (batch, time-step, head size)
        B,T,C = x.shape
        k = self.key(x)   # (B,T,hs)
        q = self.query(x) # (B,T,hs)
        if self.rope is not None:
            # position enters here, in every layer, and only through q and k (values are not rotated)
            q = self.rope(q)   # row m of q rotated by angles m·θ_i
            k = self.rope(k)   # row n of k rotated by angles n·θ_i
        v = self.value(x) # (B,T,hs)
        if attention == 'flash':
            # One fused call for everything below: scores, softmax, dropout and the weighted sum.
            # It works through the scores in tiles and recomputes them in the backward pass instead of storing
            # them, so memory grows with T, not T². On CUDA it uses the FlashAttention kernel when the inputs
            # are 16-bit (use_bf16 = True), and a similar memory-efficient kernel for 32-bit inputs.
            return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout if self.training else 0.0) # (B,T,hs)
        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5 # (B, T, hs) @ (B, hs, T) -> (B, T, T), q @ k.t ← entry [m, n] = q'_m · k'_n, which depends only on m − n
        # No causal mask: every position attends in both directions. That is safe because
        # mask_tokens already removed the answers from the input.
        wei = F.softmax(wei, dim=-1) # (B, T, T)
        wei = self.dropout(wei)
        # perform the weighted aggregation of the values
        out = wei @ v # (B, T, T) @ (B, T, hs) -> (B, T, hs)
        return out

class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """

    def __init__(self, num_heads, head_size, rope=None):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size, rope) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        if use_bf16:
            # cast once here: otherwise autocast casts x separately in each of the 3 * n_head Linears,
            # and each saves its own 16-bit copy for the backward pass, using more memory than float32
            x = x.to(torch.bfloat16)
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    """ a simple linear layer followed by a non-linearity """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    """ Transformer block: communication followed by computation """

    def __init__(self, n_embd, n_head, rope=None):
        # n_embd: embedding dimension, n_head: the number of heads we'd like
        # rope: the model's shared RotaryEmbedding, or None when pos_encoding isn't 'rope'
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size, rope)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))  # (B,T,C) + (B,T,C): the shapes must match
        x = x + self.ffwd(self.ln2(x)) # (B,T,C) + (B,T,C): the shapes must match
        return x

def sinusoidal_position_encoding(max_len, d):
    """ Fixed sin/cos position encoding from "Attention Is All You Need" (Vaswani et al., 2017).
        PE[pos, 2i]   = sin(pos / 10000^(2i/d))
        PE[pos, 2i+1] = cos(pos / 10000^(2i/d))
    Each pair of dimensions is a sine wave of a different wavelength (2π up to 10000·2π),
    so every position gets a unique pattern. Nothing is trained. Returns (max_len, d). """
    assert d % 2 == 0, "sinusoidal encoding needs an even n_embd"
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)                          # (max_len, 1)
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))  # (d/2,) = 1 / 10000^(2i/d)
    pe = torch.zeros(max_len, d)
    pe[:, 0::2] = torch.sin(pos * div)  # even dimensions
    pe[:, 1::2] = torch.cos(pos * div)  # odd dimensions
    return pe

class BERTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # one trained vector per token, including [MASK]
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        if pos_encoding == 'learned':
            # one trained vector per position: block_size * n_embd parameters
            self.position_embedding_table = nn.Embedding(block_size, n_embd)
        elif pos_encoding == 'sinusoidal':
            # fixed formula: a buffer (saved and moved with .to(device)) but NOT a parameter, so 0 extra params
            self.register_buffer('pos_enc', sinusoidal_position_encoding(block_size, n_embd))
        elif pos_encoding == 'rope':
            pass # nothing at the input: each attention Head rotates its q and k instead
        else:
            raise ValueError(f"pos_encoding must be 'learned', 'sinusoidal' or 'rope', got {pos_encoding!r}")
        # built once here and passed down to every Head, so all heads share one set of tables
        rope = RotaryEmbedding(n_embd // n_head, block_size) if pos_encoding == 'rope' else None
        #  nn.Sequential calls its modules one after another, passing each output to the next module. The line below is equivalent to writing the loop yourself:
        #  for block in self.blocks:      # n_layer blocks
        #       x = block(x)               # block l's output becomes block l+1's input
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head, rope=rope) for _ in range(n_layer)]) # * here means "expand the list into positional arguments"
        self.ln_f = nn.LayerNorm(n_embd) # final layer norm
        self.lm_head = nn.Linear(n_embd, vocab_size)

        # better init, not covered in the original GPT video, but important, will cover in followup video
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        # autocast runs each operation in bfloat16 where that is safe (matrix multiplies) and keeps the rest,
        # such as softmax, layer norm and the loss, in float32. Parameters and gradients stay float32,
        # so small AdamW updates aren't rounded away. enabled=False makes this a no-op.
        with torch.autocast(device_type=idx.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            return self._forward(idx, targets)

    def _forward(self, idx, targets=None):
        B, T = idx.shape

        # idx and targets are both (B,T) tensor of integers
        tok_emb = self.token_embedding_table(idx) # (B,T,C)
        if pos_encoding == 'learned':
            x = tok_emb + self.position_embedding_table(torch.arange(T, device=idx.device)) # (B,T,C)
        elif pos_encoding == 'sinusoidal':
            # sin/cos values are in [-1, 1] while token embeddings start at std 0.02, so the position
            # signal would drown out the token signal. As in the original paper, scale the token
            # embeddings by sqrt(n_embd) (0.02 * sqrt(256) = 0.32) to put them on a similar scale.
            tok_emb = tok_emb * math.sqrt(n_embd)
            x = tok_emb + self.pos_enc[:T] # (B,T,C)
        else: # 'rope': no position added here, and no scaling needed since nothing competes with tok_emb
            x = tok_emb # (B,T,C)
        x = self.blocks(x) # (B,T,C)
        x = self.ln_f(x) # (B,T,C)
        logits = self.lm_head(x).float() # (B,T,vocab_size); float32 even under bf16, for softmax and sampling

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    @torch.no_grad()
    def fill_mask(self, idx):
        """ Replace every [MASK] in idx (B, T), T <= block_size, with the most likely
        token. All blanks are filled in one pass, each independently of the others. """
        was_training = self.training
        self.eval() # turn dropout off for the predictions
        logits, _ = self(idx) # (B, T, vocab_size)
        self.train(was_training)
        best = logits[:, :, :n_tokens].argmax(dim=-1) # (B, T), never predicting [MASK] itself
        return torch.where(idx == mask_token, best, idx)

model = BERTLanguageModel()
m = model.to(device)
# print the number of parameters in the model
print(sum(p.numel() for p in m.parameters())/1e6, 'M parameters')

# create a PyTorch optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# hide some tokens of the validation text and let the model fill them in
original = val_data[:min(block_size, 500)].unsqueeze(0).to(device) # (1, T)
hidden = torch.rand(original.shape, device=device) < mask_prob
masked = original.masked_fill(hidden, mask_token)
filled = m.fill_mask(masked)
print('--- masked ---', decode(masked[0].tolist()), sep='\n')
print('--- filled ---', decode(filled[0].tolist()), sep='\n')
print('--- original ---', decode(original[0].tolist()), sep='\n')
# one passage is too few blanks to judge by, so measure over many val batches
top1, top5, base = mask_accuracy()
print(f"recovered hidden tokens: top-1 {top1:.1%}, top-5 {top5:.1%} (always guessing the most common token: {base:.1%})")
