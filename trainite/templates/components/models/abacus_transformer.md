# Abacus Transformer model

It is a decoder-only Transformer with **Abacus Positional Embeddings** and optional **input injection**, designed for length generalization on multi-digit arithmetic ([McLeish et al., 2024](https://arxiv.org/abs/2405.17399)).

## What goes in / out

- **Input**:
  - `input_ids` with shape `(batch, seq_len)`
  - `attention_mask` (optional) with shape `(batch, seq_len)`
  - `position_ids` (optional) with shape `(batch, seq_len)`
- **Output**: logits with shape `(batch, seq_len, vocab_size)`

## What the model is made of

1. **Token + Abacus Embeddings**
   Each contiguous span of digit tokens is numbered `1, 2, 3, ...` (with `0` for non-digits). During training, a single random offset `k ~ Uniform[0, max_offset]` is added per batch so the model learns embeddings for digit columns well beyond the training length; at inference `k = 0`.
2. **Transformer blocks with input injection**
   When `input_injection: true`, the initial token + Abacus embedding is re-added before every decoder block so deep layers can directly read the aligned input digits.
3. **Optional RoPE (`use_rope`)**
   Off by default (NoPE + Abacus), or set `use_rope: true` to combine Abacus with Rotary Position Embeddings.
4. **Final LayerNorm + projection**
   Maps hidden states back to vocabulary logits.

## Practical notes

- **LSB-first data format**: Use `reverse_digits: true` on `ArithmeticAdditionDataset` so units digits align at column `1`, tens at column `2`, etc.
- **Digit token detection**: The trainer passes the tokenizer automatically so `'0'..'9'` token IDs are resolved for any `CharTokenizer` charset. Set `digit_token_ids` explicitly only if using a custom tokenizer.

## Config knobs

- `hidden_size`: Embedding and hidden dimension (must be divisible by `num_heads`).
- `num_layers`: Number of decoder blocks (paper uses `16`).
- `num_heads`: Number of attention heads (paper uses `16` for `hidden_size=1024`).
- `feedforward_dim`: FFN inner width (must be even when `use_glu: true`).
- `max_seq_len`: Embedding table size (should cover `max_offset + max_eval_digits`).
- `max_offset`: Maximum random column shift during training (paper uses `100` for 100+ digit generalization).
- `input_injection`: Re-add initial embeddings before every layer (`true` in paper Figure 7).
- `use_rope`: Combine Abacus with RoPE (`false` by default).
- `norm_scheme`: `"post"` (paper default) or `"pre"`.
- `use_glu`: Use gated GELU-GLU FFN (`true` in paper Table 5) or standard GELU FFN.

## Minimal config example

```yaml
model:
  _target_: models.abacus_transformer.AbacusTransformerModel
  hidden_size: 128
  num_layers: 4
  num_heads: 4
  feedforward_dim: 256
  dropout: 0.0
  max_seq_len: 512
  max_offset: 100
  input_injection: true
  use_rope: false
  norm_scheme: post
  use_glu: true
```
