# Arithmetic Addition — Length Generalization with Abacus Embeddings

This Trainite example reproduces the core length-generalization experiment from
*Transformers Can Do Arithmetic with the Right Embeddings* (McLeish et al., 2024,
[arXiv:2405.17399](https://arxiv.org/abs/2405.17399)):

1. Show that standard Transformers (`BasicTransformerModel`, `RoPETransformerModel`) fail to generalize to unseen operand lengths.
2. Show that **Abacus positional embeddings + input injection** (`AbacusTransformerModel`) with LSB-first digits (`reverse_digits: true`) generalize well beyond the training digit range.

## Setup

```bash
cd examples/arithmetic_addition
uv sync
```

## Training

Every experiment runs with the standard Trainite entry point (`main.py`):

```bash
# 1. Baseline: absolute positional embeddings, MSD-first (fails OOD)
uv run python main.py configs/baseline.yaml

# 2. RoPE + LSB-first digits
uv run python main.py configs/rope_reversed.yaml

# 3. Compact Abacus + input injection + LSB-first (fast local/single-GPU run)
uv run python main.py configs/abacus.yaml

# 4. Paper-scale Abacus (16 layers, 1024 hidden, 1..20 digits, bf16, grad accum 4)
uv run python main.py configs/abacus_paper.yaml
```

## Evaluation (Exact-Match Grid + Heatmap)

Evaluate any saved Ignite checkpoint (`best.pt`) over a `1..N × 1..N` digit-length grid
(uses an exact pre-allocated KV-cache for `AbacusTransformerModel` and saves resumable
progress in `progress.json`):

```bash
# Compact 1..15 grid
uv run python evaluate.py configs/abacus.yaml outputs/abacus_lsd/<timestamp>/best.pt \
  --max-digits 15 --samples 100

# Full paper 100x100 grid + 101..120 extreme OOD diagonal
uv run python evaluate.py configs/abacus_paper.yaml outputs/abacus_paper_16l_20d/<timestamp>/best.pt \
  --max-digits 100 --extended-max 120 --samples 100
```

Outputs are written to `eval_outputs/` (`accs_<N>x<N>.json` and, if `matplotlib` is installed, `heatmap_<N>x<N>.png` with the red in-distribution box).
