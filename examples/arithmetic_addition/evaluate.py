"""Grid exact-match evaluator and paper-style heatmap plotter for arithmetic addition checkpoints.

Uses an exact pre-allocated KV-cache for ``AbacusTransformerModel`` (10-20x faster on
100x100 grids with identical greedy predictions) and falls back to standard decoding for
other models (``BasicTransformerModel``, ``RoPETransformerModel``).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from config import ProjectConfig
from models.abacus_transformer import AbacusTransformerModel, _apply_rope
from utils import build_model, instantiate, load_config


def generate_pair_batch(
    n: int,
    m: int,
    tokenizer,
    samples: int = 100,
    seed: int = 42,
    reverse_digits: bool = True,
) -> tuple[torch.Tensor, list[str]]:
    """Build greedy evaluation prompts ([BOS] + source + [SEP]) and expected target strings."""
    rng = random.Random(seed)
    lo1, hi1 = 10 ** (n - 1), 10**n - 1
    lo2, hi2 = 10 ** (m - 1), 10**m - 1

    prompts: list[list[int]] = []
    targets: list[str] = []
    bos = tokenizer.bos_token_id
    sep = tokenizer.sep_token_id

    for _ in range(samples):
        a = rng.randint(lo1, hi1)
        b = rng.randint(lo2, hi2)
        if reverse_digits:
            src = f"{str(a)[::-1]}+{str(b)[::-1]}"
            tgt = str(a + b)[::-1]
        else:
            src = f"{a}+{b}"
            tgt = str(a + b)
        prompts.append([bos] + tokenizer.encode(src) + [sep])
        targets.append(tgt)

    return torch.tensor(prompts, dtype=torch.long), targets


@torch.no_grad()
def greedy_decode(
    model: torch.nn.Module,
    prompts: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int,
) -> torch.Tensor:
    """Standard autoregressive greedy decoding (fallback for non-Abacus models)."""
    seq = prompts
    finished = torch.zeros(seq.size(0), dtype=torch.bool, device=seq.device)
    generated = []

    for _ in range(max_new_tokens):
        logits = model(seq)[:, -1, :]
        next_tok = torch.argmax(logits, dim=-1, keepdim=True)
        generated.append(next_tok)
        seq = torch.cat([seq, next_tok], dim=1)
        finished |= next_tok.squeeze(-1) == eos_token_id
        if finished.all():
            break

    return torch.cat(generated, dim=1)


@torch.no_grad()
def greedy_decode_abacus_kv(
    model: AbacusTransformerModel,
    prompts: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int,
    amp_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Mathematically exact pre-allocated KV-cache greedy decoding for AbacusTransformerModel."""
    B, S = prompts.shape
    total_len = S + max_new_tokens
    device = prompts.device
    num_layers = len(model.blocks)
    num_heads = model.blocks[0].attention.num_heads
    head_dim = model.blocks[0].attention.head_dim
    hidden_size = num_heads * head_dim
    cache_dtype = amp_dtype if (amp_dtype is not None and device.type == "cuda") else model.proj.weight.dtype

    k_bufs = [
        torch.empty((B, num_heads, total_len, head_dim), device=device, dtype=cache_dtype) for _ in range(num_layers)
    ]
    v_bufs = [
        torch.empty((B, num_heads, total_len, head_dim), device=device, dtype=cache_dtype) for _ in range(num_layers)
    ]

    digit_ids = model.abacus_emb.digit_ids_tensor
    max_abacus_idx = model.abacus_emb.max_seq_len - 1
    use_amp = amp_dtype is not None and device.type == "cuda"

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        # Prefill prompt
        injected = model.emb_norm(model.embedding(prompts) + model.abacus_emb(prompts))
        cos_all, sin_all = (
            model.rotary_emb(injected, seq_len=total_len) if model.rotary_emb is not None else (None, None)
        )
        cos_prefill = cos_all[:, :, :S, :] if cos_all is not None else None
        sin_prefill = sin_all[:, :, :S, :] if sin_all is not None else None

        x = torch.zeros_like(injected) if model.input_injection else injected
        for li, block in enumerate(model.blocks):
            if model.input_injection:
                x = x + injected
            attn_in = block.norm1(x) if block.norm_scheme == "pre" else x
            q, k, v = block.attention.qkv_projection(attn_in).chunk(3, dim=-1)
            q = q.view(B, S, num_heads, head_dim).transpose(1, 2)
            k = k.view(B, S, num_heads, head_dim).transpose(1, 2)
            v = v.view(B, S, num_heads, head_dim).transpose(1, 2)
            if cos_prefill is not None and sin_prefill is not None:
                q, k = _apply_rope(q, k, cos_prefill, sin_prefill)
            k_bufs[li][:, :, :S, :] = k
            v_bufs[li][:, :, :S, :] = v
            ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn_out = block.attention.out(ctx.transpose(1, 2).contiguous().view(B, S, hidden_size))
            if block.norm_scheme == "pre":
                x = x + attn_out
                x = x + block.feedforward(block.norm2(x))
            else:
                x = block.norm1(x + attn_out)
                x = block.norm2(x + block.feedforward(x))

        logits = model.proj(model.norm(x[:, -1:, :]))[:, 0, :]
        next_tok = torch.argmax(logits, dim=-1, keepdim=True)
        preds = [next_tok]
        finished = next_tok.squeeze(-1) == eos_token_id

        # Prompt ends with [SEP] (a non-digit), so first generated digit starts at column 1.
        is_digit = torch.isin(next_tok, digit_ids)
        digit_pos = is_digit.long()

        # Decode remaining tokens one at a time using cached K/V.
        for step in range(1, max_new_tokens):
            if finished.all():
                break
            pos = S + step - 1
            clamped_pos = digit_pos.clamp(max=max_abacus_idx)
            injected = model.emb_norm(model.embedding(next_tok) + model.abacus_emb.embedding(clamped_pos))
            cos_step = cos_all[:, :, pos : pos + 1, :] if cos_all is not None else None
            sin_step = sin_all[:, :, pos : pos + 1, :] if sin_all is not None else None

            x = torch.zeros_like(injected) if model.input_injection else injected
            for li, block in enumerate(model.blocks):
                if model.input_injection:
                    x = x + injected
                attn_in = block.norm1(x) if block.norm_scheme == "pre" else x
                q, k, v = block.attention.qkv_projection(attn_in).chunk(3, dim=-1)
                q = q.view(B, 1, num_heads, head_dim).transpose(1, 2)
                k = k.view(B, 1, num_heads, head_dim).transpose(1, 2)
                v = v.view(B, 1, num_heads, head_dim).transpose(1, 2)
                if cos_step is not None and sin_step is not None:
                    q, k = _apply_rope(q, k, cos_step, sin_step)
                k_bufs[li][:, :, pos : pos + 1, :] = k
                v_bufs[li][:, :, pos : pos + 1, :] = v
                ctx = F.scaled_dot_product_attention(
                    q,
                    k_bufs[li][:, :, : pos + 1, :],
                    v_bufs[li][:, :, : pos + 1, :],
                    is_causal=False,
                )
                attn_out = block.attention.out(ctx.transpose(1, 2).contiguous().view(B, 1, hidden_size))
                if block.norm_scheme == "pre":
                    x = x + attn_out
                    x = x + block.feedforward(block.norm2(x))
                else:
                    x = block.norm1(x + attn_out)
                    x = block.norm2(x + block.feedforward(x))

            logits = model.proj(model.norm(x))[:, 0, :]
            next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            preds.append(next_tok)
            finished |= next_tok.squeeze(-1) == eos_token_id
            is_digit = torch.isin(next_tok, digit_ids)
            digit_pos = torch.where(is_digit, digit_pos + 1, torch.zeros_like(digit_pos))

    return torch.cat(preds, dim=1)


def _resolve_amp_dtype(dtype_name: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda" or dtype_name == "fp32":
        return None
    if dtype_name == "bf16":
        return torch.bfloat16
    if dtype_name == "fp16":
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def evaluate_cell(
    model: torch.nn.Module,
    tokenizer,
    n: int,
    m: int,
    samples: int,
    seed: int,
    reverse_digits: bool,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> float:
    eos_id = tokenizer.eos_token_id
    prompts, targets = generate_pair_batch(n, m, tokenizer, samples=samples, seed=seed, reverse_digits=reverse_digits)
    max_new_tokens = max(n, m) + 2
    correct = 0

    for start in range(0, samples, batch_size):
        end = min(start + batch_size, samples)
        p_batch = prompts[start:end].to(device)
        if isinstance(model, AbacusTransformerModel):
            preds = greedy_decode_abacus_kv(model, p_batch, max_new_tokens, eos_id, amp_dtype=amp_dtype)
        else:
            preds = greedy_decode(model, p_batch, max_new_tokens, eos_id)

        for pred_row, target_str in zip(preds.tolist(), targets[start:end]):
            if eos_id in pred_row:
                pred_row = pred_row[: pred_row.index(eos_id)]
            if tokenizer.decode(pred_row, skip_special_tokens=True) == target_str:
                correct += 1

    return correct / samples


def save_heatmap(grid: list[list[float | None]], train_max: int, out_path: Path, title: str) -> dict:
    try:
        import matplotlib.patches as patches
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed; skipping heatmap plot (JSON results still saved).")
        return {}

    pct = np.array([[np.nan if v is None else v * 100.0 for v in row] for row in grid], dtype=float)
    size = pct.shape[0]
    valid = ~np.isnan(pct)
    id_mask = np.zeros_like(valid)
    id_mask[:train_max, :train_max] = True
    id_valid = valid & id_mask
    ood_valid = valid & (~id_mask)

    id_acc = float(np.nanmean(pct[id_valid])) if id_valid.any() else float("nan")
    ood_acc = float(np.nanmean(pct[ood_valid])) if ood_valid.any() else float("nan")

    fig, ax = plt.subplots(figsize=(9.0, 7.8), dpi=180)
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad(color="#eeeeee")
    im = ax.imshow(pct, origin="upper", cmap=cmap, vmin=0.0, vmax=100.0, aspect="equal")
    ax.add_patch(
        patches.Rectangle((-0.5, -0.5), train_max, train_max, linewidth=2.2, edgecolor="#e63946", facecolor="none")
    )
    step = 10 if size >= 40 else 5
    ticks = [1] + list(range(step, size + 1, step))
    ax.set_xticks([t - 1 for t in ticks])
    ax.set_xticklabels(ticks)
    ax.set_yticks([t - 1 for t in ticks])
    ax.set_yticklabels(ticks)
    ax.set_xlabel("2nd Operand Length (digits)")
    ax.set_ylabel("1st Operand Length (digits)")
    ax.set_title(f"{title}\nID (<= {train_max}): {id_acc:.2f}% | OOD (> {train_max}): {ood_acc:.2f}%")
    fig.colorbar(im, ax=ax, label="Exact Match Accuracy (%)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "id_mean_acc_pct": None if math.isnan(id_acc) else id_acc,
        "ood_mean_acc_pct": None if math.isnan(ood_acc) else ood_acc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an arithmetic addition checkpoint on an N x N digit grid.")
    parser.add_argument("config", type=Path, help="Path to the run's config.yaml")
    parser.add_argument("checkpoint", type=Path, help="Path to the saved Ignite checkpoint (.pt)")
    parser.add_argument("--max-digits", type=int, default=30, help="Evaluate all (i, j) pairs in 1..max_digits")
    parser.add_argument("--samples", type=int, default=100, help="Examples per (i, j) pair")
    parser.add_argument("--batch-size", type=int, default=100, help="Inference batch size per cell")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--checkerboard", choices=["none", "even", "odd"], default="none")
    parser.add_argument(
        "--extended-max", type=int, default=0, help="Optional diagonal i=j beyond max-digits (e.g. 120)"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("eval_outputs"))
    args = parser.parse_args()

    cfg = load_config(args.config, ProjectConfig)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = _resolve_amp_dtype(args.dtype, device)
    tokenizer = instantiate(cfg.preprocessor)
    model = build_model(
        cfg.model,
        device,
        vocab_size=tokenizer.vocab_size,
        pad_token_id=tokenizer.pad_token_id,
        tokenizer=tokenizer,
    )

    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model_state = state["model"] if isinstance(state, dict) and "model" in state else state
    model.load_state_dict(model_state)
    model.eval()

    ds_cfg = cfg.data.dataset if hasattr(cfg.data, "dataset") else cfg.data.train.dataset
    reverse_digits = bool(getattr(ds_cfg, "reverse_digits", False))
    train_max = int(getattr(ds_cfg, "max_digits", 6))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.output_dir / "progress.json"
    done: dict[str, float] = json.loads(progress_path.read_text()) if progress_path.exists() else {}

    t0 = time.time()
    for i in range(1, args.max_digits + 1):
        row_accs = []
        for j in range(1, args.max_digits + 1):
            if args.checkerboard == "even" and (i + j) % 2 != 0:
                continue
            if args.checkerboard == "odd" and (i + j) % 2 != 1:
                continue
            key = f"{i},{j}"
            if key not in done:
                done[key] = evaluate_cell(
                    model, tokenizer, i, j, args.samples, args.seed, reverse_digits, args.batch_size, device, amp_dtype
                )
            row_accs.append(done[key])
        progress_path.write_text(json.dumps(done))
        if row_accs:
            elapsed = (time.time() - t0) / 60.0
            print(
                f"Row {i:3d}/{args.max_digits} mean acc: {sum(row_accs) / len(row_accs) * 100:5.1f}% | elapsed={elapsed:.1f}m",
                flush=True,
            )

    ext_diag: dict[str, float] = {}
    if args.extended_max > args.max_digits:
        for d in range(args.max_digits + 1, args.extended_max + 1):
            key = f"{d},{d}"
            if key not in done:
                done[key] = evaluate_cell(
                    model, tokenizer, d, d, args.samples, args.seed, reverse_digits, args.batch_size, device, amp_dtype
                )
            ext_diag[str(d)] = done[key]
        progress_path.write_text(json.dumps(done))

    grid: list[list[float | None]] = [
        [done.get(f"{i},{j}") for j in range(1, args.max_digits + 1)] for i in range(1, args.max_digits + 1)
    ]
    summary = save_heatmap(
        grid, train_max, args.output_dir / f"heatmap_{args.max_digits}x{args.max_digits}.png", cfg.output.run_name
    )
    json_path = args.output_dir / f"accs_{args.max_digits}x{args.max_digits}.json"
    json_path.write_text(
        json.dumps(
            {
                "max_digits": args.max_digits,
                "train_max": train_max,
                "summary": summary,
                "grid": grid,
                "extended_diagonal": ext_diag,
            },
            indent=2,
        )
    )
    print(f"Saved evaluation results to {args.output_dir}")


if __name__ == "__main__":
    main()
