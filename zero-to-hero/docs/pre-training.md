# Pre-training

## What it is

**Pre-training** is the first and by far the largest stage of training a language model. You take a huge
amount of raw, unlabelled text and train the model on one task: **predict the next token**. Formally, it
minimises

  L = −(1/T) Σₜ log p_θ(xₜ₊₁ | x₁, …, xₜ)

which is the cross-entropy between the model's predicted distribution and the token that actually came next.

- **Where the labels come from:** nobody writes them. The text supplies them: the target at each position is
  just the next token. This is called *self-supervised* learning, and it's why pre-training can use trillions
  of tokens of web text, books and code. Its scale is limited only by data and compute, not by human annotation.
- **Why next-token prediction teaches so much:** to predict well, the model has to capture whatever makes text
  predictable. That includes spelling and grammar first, then facts, style, and eventually some reasoning.
  Prediction and compression are the same problem. Cross-entropy in nats is, up to a factor of ln 2, the
  number of bits per token an ideal coder would need to encode the text using the model's predictions. Lower
  loss means the model has found more of the structure in the data.
- **What comes out:** a *base model*. It continues documents, but it isn't an assistant. Turning it into one
  is *post-training*: supervised fine-tuning on instruction/response examples, then RLHF or other
  reinforcement learning. Pre-training supplies the knowledge, and post-training shapes how the model uses it.

## How it maps onto mini_gpt

The whole [`makemore/mini_gpt.py`](../makemore/mini_gpt.py) script is a pre-training run, just at small scale.
It has no post-training stage.

| Pre-training ingredient | mini_gpt |
|---|---|
| Unlabelled corpus | `input.txt`: tinyshakespeare, about 1.1M characters |
| Tokenizer | character-level (`stoi` / `itos`, `encode` / `decode`): each of the 65 distinct characters is one token |
| Held-out data, to check generalisation | 90/10 split into `train_data` / `val_data` |
| Self-supervised targets | in `get_batch`, `y` is `x` shifted by one position |
| Next-token loss | `F.cross_entropy(logits, targets)` in `GPTLanguageModel.forward` |
| Optimisation | AdamW in the training loop, `max_iters` steps |
| Using the base model | `generate` samples a continuation |

The self-supervised targets, from `get_batch`:

```python
ix = torch.randint(len(data) - block_size, (batch_size,))
x = torch.stack([data[i:i+block_size] for i in ix])
y = torch.stack([data[i+1:i+block_size+1] for i in ix])  # x shifted left by one
```

- **Each sequence gives T training examples at once.** For a window `x = data[i:i+T]`, the targets
  `y = data[i+1:i+T+1]` hold the right next token for every prefix length, so one forward pass trains T
  predictions. This only works because of the causal mask in `Head.forward`
  (`wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))`). Without the mask, position t could attend to
  token t+1, its own answer, and the loss would collapse to near zero without the model learning anything.
  See [attention.md](attention.md).
- **The step-0 loss checks the theory.** An untrained model guesses roughly uniformly over 65 characters, so
  the loss should be −ln(1/65) = ln 65 ≈ 4.17. A small test run started at 4.186, as expected.
- **The output is base-model behaviour.** `generate` produces text that looks like Shakespeare because it
  continues the distribution it was trained on. It can't answer questions or follow instructions, since
  nothing taught it to.

## Watch out: model size vs data size

The default architecture is GPT-2-small sized (`n_embd` 768, 12 layers, 12 heads). That's about 85M
parameters: roughly 12·d² per layer × 12 layers. But the data is tiny compared with real pre-training:

- **Tokens processed:** 5000 steps × 64 sequences × 1024 tokens ≈ 328M tokens.
- **Training set:** about 1M tokens, so the model sees the same data about 330 times.
- **Compute-optimal rule of thumb** (Chinchilla, about 20 tokens per parameter): an 85M-parameter model would
  want about 1.7B *unique* tokens.

So this config will most likely memorise the training set. The sign is train loss still falling while
validation loss flattens and then rises; `estimate_loss` prints both. Real pre-training sees most data only
once or a few times, which is why training loss there tracks generalisation. For tinyshakespeare, something
like Karpathy's original settings (`n_embd` 384, 6 layers, `block_size` 256, about 10M parameters) is a
better fit for the data size.

**For fine-tuning later:** the script doesn't save its weights. Adding
`torch.save(model.state_dict(), ...)` after the training loop would give you a checkpoint to fine-tune on
another dataset. That's the "pre-train once, adapt many times" pattern behind real LLMs.
