import math
import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
batch_size = 64 # how many independent sequences will we process in parallel?
block_size = 1024 # what is the maximum context length for predictions? (GPT-2: 1024)
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
n_embd = 768 # GPT-2 small: 768
n_head = 12 # GPT-2 small: 12 (head_size = 768 // 12 = 64)
n_layer = 12 # GPT-2 small: 12
dropout = 0.1 # GPT-2: 0.1
pos_encoding = 'learned' # 'learned' (GPT-2: trained table), 'sinusoidal' (original Transformer: fixed sin/cos) or 'rope' (LLaMA: rotate q and k)
objective = 'gpt' # 'gpt' (causal: predict the next token) or 'bert' (masked: recover hidden tokens from both sides)
mask_prob = 0.15 # 'bert' only: fraction of positions picked as prediction targets (BERT: 0.15)
# ------------
if objective not in ('gpt', 'bert'):
    raise ValueError(f"objective must be 'gpt' or 'bert', got {objective!r}")

torch.manual_seed(1337)

# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# here are all the unique characters that occur in this text
chars = sorted(list(set(text)))
vocab_size = len(chars)
# create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

# BERT needs one extra token, [MASK], that never occurs in the text. It takes the id after the last character.
n_chars = len(chars)
mask_token = n_chars
if objective == 'bert':
    vocab_size = n_chars + 1
    itos[mask_token] = '_' # how decode displays [MASK]

# Train and test splits
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data)) # first 90% will be train, rest val
train_data = data[:n]
val_data = data[n:]

def mask_tokens(tokens):
    """ BERT's corruption. Pick mask_prob of the positions as targets, and of those replace
        80% with [MASK], 10% with a random character, and leave 10% unchanged.
    Returns x (the corrupted input) and y (the original token at picked positions, -100 elsewhere;
    F.cross_entropy skips -100 by default, so only picked positions count in the loss). """
    picked = torch.rand(tokens.shape) < mask_prob
    y = tokens.masked_fill(~picked, -100)
    r = torch.rand(tokens.shape) # one draw per position decides which of the three cases applies
    x = tokens.masked_fill(picked & (r < 0.8), mask_token)
    x = torch.where(picked & (r >= 0.8) & (r < 0.9), torch.randint(n_chars, tokens.shape), x)
    return x, y

# data loading
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    if objective == 'bert':
        x, y = mask_tokens(x) # targets are the hidden tokens themselves, not shifted
    else:
        y = torch.stack([data[i+1:i+block_size+1] for i in ix]) # x shifted left by one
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
        if objective == 'gpt': # BERT attends in both directions, so it has no causal mask
            self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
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
        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5 # (B, T, hs) @ (B, hs, T) -> (B, T, T), q @ k.t ← entry [m, n] = q'_m · k'_n, which depends only on m − n
        if objective == 'gpt':
            # GPT's input contains the answers one step to the right, so block attention to them.
            # BERT's answers were already removed from the input by mask_tokens.
            wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
        wei = F.softmax(wei, dim=-1) # (B, T, T)
        wei = self.dropout(wei)
        # perform the weighted aggregation of the values
        v = self.value(x) # (B,T,hs)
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
        x = x + self.sa(self.ln1(x))  # (B,T,768) + (B,T,768): the shapes must match
        x = x + self.ffwd(self.ln2(x)) # (B,T,768) + (B,T,768): the shapes must match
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

class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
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
        #  nn.Sequential calls its modules one after another, passing each output to the next module. Line 247 is equivalent to writing the loop yourself:
        #  for block in self.blocks:      # 12 blocks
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
        B, T = idx.shape

        # idx and targets are both (B,T) tensor of integers
        tok_emb = self.token_embedding_table(idx) # (B,T,C)
        if pos_encoding == 'learned':
            x = tok_emb + self.position_embedding_table(torch.arange(T, device=idx.device)) # (B,T,C)
        elif pos_encoding == 'sinusoidal':
            # sin/cos values are in [-1, 1] while token embeddings start at std 0.02, so the position
            # signal would drown out the token signal. As in the original paper, scale the token
            # embeddings by sqrt(n_embd) (0.02 * sqrt(768) ~ 0.55) to put them on a similar scale.
            tok_emb = tok_emb * math.sqrt(n_embd)
            x = tok_emb + self.pos_enc[:T] # (B,T,C)
        else: # 'rope': no position added here, and no scaling needed since nothing competes with tok_emb
            x = tok_emb # (B,T,C)
        x = self.blocks(x) # (B,T,C)
        x = self.ln_f(x) # (B,T,C)
        logits = self.lm_head(x) # (B,T,vocab_size)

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
        """ 'bert' only: replace every [MASK] in idx (B, T), T <= block_size, with the most likely
        character. All blanks are filled in one pass, each independently of the others. """
        if objective != 'bert':
            raise RuntimeError("fill_mask needs objective = 'bert'")
        was_training = self.training
        self.eval() # turn dropout off for the predictions
        logits, _ = self(idx) # (B, T, vocab_size)
        self.train(was_training)
        best = logits[:, :, :n_chars].argmax(dim=-1) # (B, T), never predicting [MASK] itself
        return torch.where(idx == mask_token, best, idx)

    def generate(self, idx, max_new_tokens):
        if objective != 'gpt':
            raise RuntimeError("generate needs objective = 'gpt': BERT never learns p(next token | past)")
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -block_size:]
            # get the predictions
            logits, loss = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

model = GPTLanguageModel()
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

if objective == 'gpt':
    # generate from the model
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
    #open('more.txt', 'w').write(decode(m.generate(context, max_new_tokens=10000)[0].tolist()))
else:
    # hide some characters of the validation text and let the model fill them in
    original = val_data[:min(block_size, 500)].unsqueeze(0).to(device) # (1, T)
    hidden = torch.rand(original.shape, device=device) < mask_prob
    masked = original.masked_fill(hidden, mask_token)
    filled = m.fill_mask(masked)
    print('--- masked ---', decode(masked[0].tolist()), sep='\n')
    print('--- filled ---', decode(filled[0].tolist()), sep='\n')
    print(f"recovered {(filled == original)[hidden].float().mean().item():.1%} of {hidden.sum().item()} hidden characters")
