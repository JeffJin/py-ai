Notes:

• Attention is a communication mechanism. Can be seen as nodes in a directed graph looking at each other and aggregating information with a weighted sum from all nodes that point to them, with data-dependent weights.

• There is no notion of space. Attention simply acts over a set of vectors. This is why we need to positionally encode tokens.

• Each example across batch dimension is of course processed completely independently and never "talk" to each other

• "self-attention" just means that the keys and values are produced from the same source as queries. In "cross-attention", the queries get produced from x, but the keys and values come from some other, external source (e.g. an encoder module)

• In an "encoder" attention block just delete the single line that does masking with tril, allowing all tokens to communicate. Here is called a "decoder" attention block because it has triangular masking, and is usually used in autoregressive settings, like language modeling.

• "Scaled" attention additional divides wei by 1/sqrt(head_size). This makes it so when input Q,K are unit variance, wei will be too and Softmax will stay diffuse and not saturate too much

---

## RoPE: why q'·k' depends on position only through (m − n)

> For a rotated query at position m and key at position n, q'·k' depends only on (m − n).
> Where is this used in `mini_gpt.py`?

It's used in **`Head.forward`**, at the step where the rotated `q` and `k` are multiplied together. It's only active when `pos_encoding = 'rope'`. Nothing in the code computes `m − n` directly. The relative position appears automatically when `q @ kᵀ` multiplies a query rotated by its position with a key rotated by its position.

### Where it happens in `makemore/mini_gpt.py`

```python
# Head.forward
k = self.key(x)                    # (B,T,hs)
q = self.query(x)                  # (B,T,hs)
if self.rope is not None:
    q = self.rope(q)               # row m of q rotated by angles m·θ_i
    k = self.rope(k)               # row n of k rotated by angles n·θ_i
wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5    # ← entry [m, n] = q'_m · k'_n, position enters only as m − n
```

| Code | Role |
|---|---|
| `rope_cache` | builds the angles `m·θ_i` (`θ_i = 10000^(-2i/d)`) for every position `m` and dimension pair `i`, stored as `cos` and `sin` tables |
| `apply_rope` | rotates each pair `(x_2i, x_2i+1)` by its angle, a 2-D rotation |
| `RotaryEmbedding.forward` | slices the tables to the current `T` and applies the rotation to the whole sequence |
| `Head.forward`, `wei = q @ kᵀ` | **uses the property**: every score compares a rotated query with a rotated key |

### Why the dot product depends only on m − n

Take one dimension pair. Rotating by angle `mθ` is a 2×2 rotation matrix `R(mθ)`. For a query at position `m` and a key at position `n`:

```
q'_m · k'_n = (R(mθ) q)ᵀ (R(nθ) k)
            = qᵀ R(mθ)ᵀ R(nθ) k
            = qᵀ R(−mθ) R(nθ) k        (Rᵀ = R⁻¹ = rotation the other way)
            = qᵀ R((n − m)θ) k          (rotations add their angles)
```

The absolute positions cancel and only the difference is left. Each dimension pair has its own frequency `θ_i`, so the score combines rotations at many scales, but every one depends only on `m − n`.

Here `q` and `k` are the vectors **before** rotation. In the model they come from the tokens at those positions (`q_m = W_Q x_m`, `k_n = W_K x_n`), so the full score is `q_mᵀ R((n − m)θ) k_n`: the rotation part depends only on `m − n`, but the score as a whole also depends on the contents (see [What "only m − n" means](#what-only-m--n-means) below).

### Numerical check

Using `rope_cache` and `apply_rope` from `mini_gpt.py` (`d = 64`), with the **same** random `q` and `k` placed at different positions. This holds the contents fixed, so only the rotation changes:

```
m= 5 n= 2  m-n=3  q'.k' = -8.28110
m=10 n= 7  m-n=3  q'.k' = -8.28110     ← same q and k, same distance → same score
m=50 n=47  m-n=3  q'.k' = -8.28110
m= 5 n= 4  m-n=1  q'.k' = -11.45627
m=40 n=39  m-n=1  q'.k' = -11.45627
m= 3 n= 3  m-n=0  q'.k' = -11.43447
m=77 n=77  m-n=0  q'.k' = -11.43447
```

What this shows is that the rotation part, `R(mθ)ᵀ R(nθ) = R((n − m)θ)`, is the same whenever `m − n` is the same. It does **not** show that real attention scores are equal at equal distances. (At `m − n = 0` the rotations cancel completely, so `-11.43447` is just the plain `q · k`.)

### What "only m − n" means

The full score has three parts:

```
q'_m · k'_n = q_mᵀ  R((n − m)θ)  k_n
              ↑          ↑          ↑
         content at m   distance   content at n
```

`q_4 · k_1` and `q_10 · k_7` share the same middle factor, `R(−3θ)`, but they generally have different `q`s and `k`s, because different tokens sit at those positions. So their scores differ.

The accurate statement is: **position affects the score only through `m − n`**. The score depends on the two tokens' contents and their relative distance, not on where they are in the sequence.

- **Same tokens, same distance, anywhere → same score.** If "the" is 3 tokens before "cat" at positions 2 and 5, or at positions 47 and 50, the score is identical. That's what the numerical check shows. (Strictly, it needs the same `q` and `k` vectors. In layer 1 those come only from the token embeddings, but in later layers each `x` has also mixed in context from earlier tokens.)
- **Different tokens → different scores**, even at the same distance. That's how attention prefers some words over others.

With learned or sinusoidal positions, by contrast, the absolute position is added into `x` before `W_Q` and `W_K`. The same pair of tokens 3 apart at positions 2/5 and at positions 47/50 would then get **different** scores, because their `q` and `k` already contain different position vectors.

### How this differs from the learned and sinusoidal options

| | learned / sinusoidal | RoPE |
|---|---|---|
| Where position enters | **added once** at the input (`x = tok_emb + pos_emb`) | **inside every attention head, in every layer**, through `q` and `k` |
| What a score sees | absolute positions, mixed into `x` and then passed through `W_Q` and `W_K` | **relative** distance `m − n`, built into the score |
| Values `v` | carry the position too, since they come from `x` | **not rotated**: position affects only *where* to attend, not *what* is passed along |
| Parameters | `block_size × n_embd` for learned, 0 for sinusoidal | 0 |

That's why `GPTLanguageModel.forward` adds nothing at the input in RoPE mode (the `else: # 'rope'` branch). Position is handled entirely in `Head.forward`.
