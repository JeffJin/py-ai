import contextlib
import math
import os
import sys
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

# the BPE tokenizer lives in the sibling folder ../mini-tokenizer
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'mini-tokenizer'))
from regex_tokenizer import RegexTokenizer

# hyperparameters
batch_size = 32 # sequences in one forward pass on one GPU (the micro-batch; 32 x 1024 tokens fits in 24 GB with flash + bf16)
total_batch_size = 64 # sequences per optimizer step, summed over all GPUs and gradient-accumulation steps
block_size = 1024 # what is the maximum context length for predictions? (GPT-2: 1024)
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu' # mps: Apple GPU
eval_iters = 200
n_embd = 768 # GPT-2 small: 768
n_head = 12 # GPT-2 small: 12 (head_size = 768 // 12 = 64)
n_layer = 12 # GPT-2 small: 12
dropout = 0.1 # GPT-2: 0.1
pos_encoding = 'learned' # 'learned' (GPT-2: trained table), 'sinusoidal' (original Transformer: fixed sin/cos) or 'rope' (LLaMA: rotate q and k)
objective = 'gpt' # 'gpt' (causal: predict the next token) or 'bert' (masked: recover hidden tokens from both sides)
attention = 'flash' # 'manual' (the written-out softmax(q·kᵀ/√d)·v in Head) or 'flash' (PyTorch's fused version: same result, never stores the T×T matrix)
use_bf16 = True # True: run matrix math in 16-bit bfloat16 (half the memory, faster on CUDA GPUs from the RTX 30 series on); weights stay 32-bit
mask_prob = 0.15 # 'bert' only: fraction of positions picked as prediction targets (BERT: 0.15)
save_checkpoint = True # write the weights to {dataset}_{objective}.pt whenever the val loss reaches a new low
dataset = 'tinystories' # 'tinystories' (22 MB of simple stories) or 'shakespeare' (1 MB)
bpe_vocab_size = {'shakespeare': 512, 'tinystories': 2048}[dataset] # 256 bytes + learned merges (GPT-2: 50257)
if objective == 'bert': # a small model that trains in minutes; the GPT-2 sizes above are far too big for this data
    block_size = 128
    n_embd = 256
    n_head = 4
    n_layer = 4
    learning_rate = 1e-3
    eval_iters = 50
# ------------
if objective not in ('gpt', 'bert'):
    raise ValueError(f"objective must be 'gpt' or 'bert', got {objective!r}")
if attention not in ('manual', 'flash'):
    raise ValueError(f"attention must be 'manual' or 'flash', got {attention!r}")

# Setup and training run only when this file is started as a script. `import mini_gpt` (see finetune.py) gets just
# the settings above and the functions and classes below.
if __name__ == '__main__':
    # Distributed Data Parallel (DDP). Run on one GPU with `python mini_gpt.py`, or on several with
    #   torchrun --nproc_per_node=2 mini_gpt.py
    # torchrun starts one copy of this script per GPU and sets RANK / LOCAL_RANK / WORLD_SIZE for each.
    # Every copy holds a full model and trains on its own random batches. During backward, DDP averages
    # the gradients across GPUs (an all-reduce), so every copy takes the same optimizer step and the
    # weights stay identical. N GPUs see N times as many sequences per step as one.
    ddp = 'RANK' in os.environ
    if ddp:
        local_rank = int(os.environ['LOCAL_RANK']) # this copy's index on this machine, used to pick the GPU
        device = f'cuda:{local_rank}'
        torch.cuda.set_device(device)
        # NCCL: NVIDIA's library for GPU-to-GPU communication
        dist.init_process_group(backend='nccl', device_id=torch.device(device))
        rank = dist.get_rank()                     # its index over all GPUs: 0 .. world_size-1
        world_size = dist.get_world_size()
    else:
        rank, local_rank, world_size = 0, 0, 1
    master = rank == 0 # only this copy prints, saves files and samples from the model

    # a different seed per copy, so each GPU draws different batches (and dropout masks).
    # The initial weights differ too, but DDP copies rank 0's weights to every GPU when it wraps the model.
    torch.manual_seed(1337 + rank)

    assert total_batch_size % (batch_size * world_size) == 0, "total_batch_size must be a multiple of batch_size * number of GPUs"
    grad_accum_steps = total_batch_size // (batch_size * world_size) # 64 // (32 * 2) = 1 on two GPUs, 2 on one
    if master:
        print(f"{world_size} GPU(s), {grad_accum_steps} accumulation step(s) of {batch_size} sequences each: {total_batch_size} sequences per step")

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
    if master and not os.path.exists(tokenizer_prefix + '.model'):
        print('training the tokenizer...')
        tokenizer.train(train_text, bpe_vocab_size)
        tokenizer.save(tokenizer_prefix)
    if ddp:
        dist.barrier() # the other copies wait here until rank 0 has written the .model file
    tokenizer.load(tokenizer_prefix + '.model')
    encode = tokenizer.encode # encoder: take a string, output a list of integers
    decode = tokenizer.decode # decoder: take a list of integers, output a string

    # BERT needs one extra token, [MASK], that never occurs in the text. It takes the id after the last BPE token.
    n_tokens = len(tokenizer.vocab)
    vocab_size = n_tokens
    mask_token = n_tokens
    if objective == 'bert':
        vocab_size = n_tokens + 1
        tokenizer.vocab[mask_token] = b'_' # how decode displays [MASK]

    train_data = torch.tensor(encode(train_text), dtype=torch.long)
    val_data = torch.tensor(encode(val_text), dtype=torch.long)
    # losses are per token; divide by this to compare with a character-level model
    if master:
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
    if objective == 'bert':
        x, y = mask_tokens(x) # targets are the hidden tokens themselves, not shifted
    else:
        y = torch.stack([data[i+1:i+block_size+1] for i in ix]) # x shifted left by one
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    raw_model.eval() # the unwrapped model: evaluation needs no gradient sync
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = raw_model(X, Y)
            losses[k] = loss.item()
        mean = losses.mean().to(device)
        if ddp:
            # each GPU measured its own eval_iters batches; average them, so rank 0 reports all world_size * eval_iters
            dist.all_reduce(mean, op=dist.ReduceOp.AVG)
        out[split] = mean.item()
    raw_model.train()
    return out

@torch.no_grad()
def mask_accuracy():
    """ 'bert' only: how often the model recovers a [MASK] in the val text, over eval_iters batches.
    Returns top-1 accuracy, top-5 accuracy, and the baseline of always guessing the most common token. """
    raw_model.eval()
    most_common = train_data.bincount().argmax().item()
    top1 = top5 = base = total = 0
    for _ in range(eval_iters):
        x, y = get_batch('val')
        hidden = x == mask_token # skip the picked tokens that were left visible or replaced at random
        logits, _ = raw_model(x)
        answer = y[hidden]                                     # (N,)
        best5 = logits[hidden][:, :n_tokens].topk(5).indices   # (N, 5), most likely first
        top1 += (best5[:, 0] == answer).sum().item()
        top5 += (best5 == answer[:, None]).sum().item()
        base += (answer == most_common).sum().item()
        total += len(answer)
    raw_model.train()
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
        if objective == 'gpt' and attention == 'manual': # BERT attends in both directions, so it has no causal mask; 'flash' builds its own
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
        v = self.value(x) # (B,T,hs)
        if attention == 'flash':
            # One fused call for everything below: scores, causal mask, softmax, dropout and the weighted sum.
            # It works through the scores in tiles and recomputes them in the backward pass instead of storing
            # them, so memory grows with T, not T². On CUDA it uses the FlashAttention kernel when the inputs
            # are 16-bit (use_bf16 = True), and a similar memory-efficient kernel for 32-bit inputs.
            return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout if self.training else 0.0,
                                                  is_causal=(objective == 'gpt')) # (B,T,hs)
        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5 # (B, T, hs) @ (B, hs, T) -> (B, T, T), q @ k.t ← entry [m, n] = q'_m · k'_n, which depends only on m − n
        if objective == 'gpt':
            # GPT's input contains the answers one step to the right, so block attention to them.
            # BERT's answers were already removed from the input by mask_tokens.
            wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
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
            # embeddings by sqrt(n_embd) (0.02 * sqrt(768) ~ 0.55) to put them on a similar scale.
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
        """ 'bert' only: replace every [MASK] in idx (B, T), T <= block_size, with the most likely
        token. All blanks are filled in one pass, each independently of the others. """
        if objective != 'bert':
            raise RuntimeError("fill_mask needs objective = 'bert'")
        was_training = self.training
        self.eval() # turn dropout off for the predictions
        logits, _ = self(idx) # (B, T, vocab_size)
        self.train(was_training)
        best = logits[:, :, :n_tokens].argmax(dim=-1) # (B, T), never predicting [MASK] itself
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

if __name__ == '__main__':
    raw_model = GPTLanguageModel().to(device)
    m = raw_model
    model = raw_model
    if ddp:
        # forward_sync_buffers=False: the buffers (causal mask, sin/cos tables) are fixed and the same on
        # every GPU, so skip re-sending them before every forward pass
        model = DDP(raw_model, device_ids=[local_rank], forward_sync_buffers=False)
    # print the number of parameters in the model
    if master:
        print(sum(p.numel() for p in raw_model.parameters())/1e6, 'M parameters')

    # create a PyTorch optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # Checkpoint: the weights plus the settings needed to rebuild a model they fit into. To use it later:
    #   ckpt = torch.load(path, map_location=device); raw_model.load_state_dict(ckpt['model'])
    # The ids only mean something with the same tokenizer, so keep its .model file too.
    checkpoint_path = os.path.join(here, f'{dataset}_{objective}.pt')
    best_val_loss = float('inf')

    def write_checkpoint(step, val_loss):
        checkpoint = {
            'model': raw_model.state_dict(), # the unwrapped model: DDP would prefix every name with 'module.'
            'config': dict(vocab_size=vocab_size, block_size=block_size, n_embd=n_embd, n_head=n_head, n_layer=n_layer,
                           dropout=dropout, pos_encoding=pos_encoding, objective=objective, attention=attention),
            'tokenizer': os.path.basename(tokenizer_prefix) + '.model',
            'step': step,
            'val_loss': val_loss,
        }
        # write to a temporary file, then rename: a crash while saving can't destroy the previous checkpoint
        torch.save(checkpoint, checkpoint_path + '.tmp')
        os.replace(checkpoint_path + '.tmp', checkpoint_path)
        print(f"saved {checkpoint_path}")

    for iter in range(max_iters):

        # every once in a while evaluate the loss on train and val sets (every GPU joins in, for the all-reduce)
        if iter % eval_interval == 0 or iter == max_iters - 1:
            losses = estimate_loss()
            if master:
                print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
                # keep only the best model: once it overfits, val loss rises and later weights are worse. Step 0 is untrained
                if save_checkpoint and iter > 0 and losses['val'] < best_val_loss:
                    best_val_loss = losses['val']
                    write_checkpoint(iter, best_val_loss)

        optimizer.zero_grad(set_to_none=True)
        for micro_step in range(grad_accum_steps):
            # sample a batch of data
            xb, yb = get_batch('train')

            # DDP all-reduces the gradients during every backward(). With accumulation, only the last
            # micro-step needs that; no_sync() skips it for the others, which just add into the local .grad
            last = micro_step == grad_accum_steps - 1
            with model.no_sync() if ddp and not last else contextlib.nullcontext():
                # evaluate the loss; backward() adds into .grad, so dividing each loss by grad_accum_steps
                # makes the summed gradient the mean over all batch_size * grad_accum_steps sequences
                # (and DDP's average over GPUs makes it the mean over all total_batch_size sequences)
                logits, loss = model(xb, yb)
                (loss / grad_accum_steps).backward()
        optimizer.step()

    if ddp:
        dist.destroy_process_group()
    if not master:
        sys.exit(0) # sampling below is done once, by rank 0

    if objective == 'gpt':
        # generate from the model
        context = torch.tensor([encode('\n')], dtype=torch.long, device=device) # (1, 1): start from a newline
        print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
        #open('more.txt', 'w').write(decode(m.generate(context, max_new_tokens=10000)[0].tolist()))
    else:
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
