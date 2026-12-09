from typing import Any, Literal

import torch
from torch import nn
from torch.nn import functional as F


def resolve_digit_token_ids(
    tokenizer: Any | None = None,
    digit_token_ids: tuple[int, ...] | list[int] | None = None,
) -> tuple[int, ...]:
    """Resolve the vocabulary IDs corresponding to digits '0'..'9'."""
    if digit_token_ids is not None:
        return tuple(int(i) for i in digit_token_ids)

    if tokenizer is not None:
        if hasattr(tokenizer, "char_to_id"):
            ids = [tokenizer.char_to_id[d] for d in "0123456789" if d in tokenizer.char_to_id]
            if ids:
                return tuple(ids)
        if hasattr(tokenizer, "encode"):
            ids = []
            for d in "0123456789":
                encoded = tokenizer.encode(d)
                if len(encoded) == 1:
                    ids.append(int(encoded[0]))
            if ids:
                return tuple(ids)

    # Default for CharTokenizer with digits starting right after the 5 special tokens.
    return tuple(range(5, 15))


def compute_abacus_positions(
    input_ids: torch.Tensor,
    digit_mask: torch.Tensor,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Assign 1-based span-local positions to contiguous digit tokens; 0 elsewhere.

    For LSB-first arithmetic strings (e.g. ``321+654=975``), each operand and the
    answer receive positions ``1, 2, 3, ...`` from least-significant digit upward.
    """
    bsz, seq_len = input_ids.shape
    device = input_ids.device

    shifted_mask = torch.cat(
        [torch.zeros((bsz, 1), device=device, dtype=torch.bool), digit_mask[:, :-1]],
        dim=1,
    )
    starts = digit_mask & (~shifted_mask)

    if doc_ids is not None:
        doc_boundary = torch.cat(
            [torch.ones((bsz, 1), device=device, dtype=torch.bool), doc_ids[:, 1:] != doc_ids[:, :-1]],
            dim=1,
        )
        starts = starts | (digit_mask & doc_boundary)

    segment_ids = torch.cumsum(starts.long(), dim=1)
    index = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, seq_len)
    reset_index = torch.zeros((bsz, seq_len + 1), device=device, dtype=torch.long)
    reset_index.scatter_add_(1, segment_ids, index * starts.long())
    positions = index - reset_index.gather(1, segment_ids) + 1
    return positions * digit_mask.long()


class AbacusEmbedding(nn.Module):
    """Learned Abacus positional embeddings with random training offset.

    Reference: "Transformers Can Do Arithmetic with the Right Embeddings"
    (McLeish et al., 2024). https://arxiv.org/abs/2405.17399
    """

    def __init__(
        self,
        embedding_dim: int,
        max_seq_len: int,
        max_offset: int = 100,
        digit_token_ids: tuple[int, ...] = tuple(range(5, 15)),
    ) -> None:
        super().__init__()
        if max_offset < 0:
            raise ValueError(f"max_offset must be non-negative, got {max_offset}.")
        self.max_offset = max_offset
        self.max_seq_len = max_seq_len
        self.embedding = nn.Embedding(max_seq_len, embedding_dim)
        self.register_buffer(
            "digit_ids_tensor",
            torch.tensor(digit_token_ids, dtype=torch.long),
            persistent=False,
        )

    def forward(self, input_ids: torch.Tensor, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
        digit_mask = torch.isin(input_ids, self.digit_ids_tensor)
        positions = compute_abacus_positions(input_ids, digit_mask, doc_ids=doc_ids)

        if self.training and self.max_offset > 0:
            # Cap random shift so indices remain inside the embedding table.
            max_pos = int(positions.max().item()) if positions.numel() > 0 else 0
            upper = min(self.max_offset, max(0, self.max_seq_len - 1 - max_pos))
            if upper > 0:
                offset = int(torch.randint(0, upper + 1, (1,)).item())
                positions = torch.where(positions > 0, positions + offset, positions)

        positions = positions.clamp(max=self.max_seq_len - 1)
        return self.embedding(positions)


class RotaryEmbedding(nn.Module):
    """Optional RoPE helper for combining Abacus with relative positional embeddings."""

    def __init__(self, dim: int, max_seq_len: int) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"RotaryEmbedding dimension (head_dim) must be even, got {dim}.")
        self.dim = dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        cos, sin = self._compute(max_seq_len, inv_freq.device, torch.float32)
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    def _compute(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos()[None, None, :, :].to(dtype), emb.sin()[None, None, :, :].to(dtype)

    def forward(
        self,
        x: torch.Tensor,
        seq_len: int,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids is not None:
            max_pos = int(position_ids.max().item()) + 1 if position_ids.numel() > 0 else seq_len
            if max_pos > self.max_seq_len:
                cos_table, sin_table = self._compute(max_pos, x.device, x.dtype)
            else:
                cos_table = self.cos_cached.to(x.dtype)
                sin_table = self.sin_cached.to(x.dtype)
            return cos_table[0, 0, position_ids].unsqueeze(1), sin_table[0, 0, position_ids].unsqueeze(1)

        if seq_len > self.max_seq_len:
            return self._compute(seq_len, x.device, x.dtype)
        return self.cos_cached[:, :, :seq_len].to(x.dtype), self.sin_cached[:, :, :seq_len].to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class GELUGLU(nn.Module):
    """Gated GELU activation (Megatron / McLeish et al. FFN)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, gate = x.chunk(2, dim=-1)
        return F.gelu(gate) * a


class Attention(nn.Module):
    """Causal multi-head self-attention (NoPE by default, or optional RoPE)."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        if self.num_heads * self.head_dim != self.embed_dim:
            raise ValueError("embed_dim must be divisible by num_heads.")
        self.qkv_projection = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.out = nn.Linear(embed_dim, embed_dim, bias=False)
        self.dropout = nn.Dropout(p=dropout)
        self.dropout_p = dropout

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, C = x.shape
        q, k, v = self.qkv_projection(x).chunk(3, dim=-1)
        q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)

        if cos is not None and sin is not None:
            q, k = _apply_rope(q, k, cos, sin)

        if padding_mask is not None:
            causal_mask = torch.ones(S, S, dtype=torch.bool, device=x.device).tril()
            mask = causal_mask & padding_mask
            context = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                is_causal=False,
                dropout_p=self.dropout_p if self.training else 0.0,
            )
        else:
            context = F.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=True,
                dropout_p=self.dropout_p if self.training else 0.0,
            )

        context = context.transpose(1, 2).contiguous().view(B, S, C)
        return self.dropout(self.out(context)), context


class TransformerBlock(nn.Module):
    """Decoder block supporting optional input injection, Pre-LN/Post-LN, and GELU/GELU-GLU."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        feedforward_dim: int,
        dropout: float = 0.0,
        norm_scheme: Literal["post", "pre"] = "post",
        use_glu: bool = True,
    ) -> None:
        super().__init__()
        self.norm_scheme = norm_scheme
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = Attention(d_model, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)

        if use_glu:
            if feedforward_dim % 2 != 0:
                raise ValueError(f"feedforward_dim must be even when use_glu=True, got {feedforward_dim}.")
            self.feedforward = nn.Sequential(
                nn.Linear(d_model, feedforward_dim, bias=False),
                GELUGLU(),
                nn.Dropout(dropout),
                nn.Linear(feedforward_dim // 2, d_model, bias=False),
                nn.Dropout(dropout),
            )
        else:
            self.feedforward = nn.Sequential(
                nn.Linear(d_model, feedforward_dim, bias=False),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(feedforward_dim, d_model, bias=False),
                nn.Dropout(dropout),
            )

    def forward(
        self,
        x: torch.Tensor,
        injected_state: torch.Tensor | None = None,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if injected_state is not None:
            x = x + injected_state

        if self.norm_scheme == "pre":
            attn_out, _ = self.attention(self.norm1(x), cos=cos, sin=sin, padding_mask=padding_mask)
            x = x + attn_out
            x = x + self.feedforward(self.norm2(x))
        else:
            attn_out, _ = self.attention(x, cos=cos, sin=sin, padding_mask=padding_mask)
            x = self.norm1(x + attn_out)
            x = self.norm2(x + self.feedforward(x))
        return x


class AbacusTransformerModel(nn.Module):
    """Decoder-only Transformer with Abacus positional embeddings and optional input injection.

    Reference: "Transformers Can Do Arithmetic with the Right Embeddings"
    (McLeish et al., 2024). https://arxiv.org/abs/2405.17399
    """

    def __init__(
        self,
        vocab_size: int = 100,
        hidden_size: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        feedforward_dim: int = 256,
        dropout: float = 0.0,
        max_seq_len: int = 512,
        max_offset: int = 100,
        input_injection: bool = True,
        use_rope: bool = False,
        norm_scheme: Literal["post", "pre"] = "post",
        use_glu: bool = True,
        digit_token_ids: tuple[int, ...] | list[int] | None = None,
        pad_token_id: int | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        super().__init__()
        pad_token_id = pad_token_id if pad_token_id is not None else 0
        resolved_digits = resolve_digit_token_ids(tokenizer=tokenizer, digit_token_ids=digit_token_ids)

        self.input_injection = input_injection
        self.embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_token_id)
        self.abacus_emb = AbacusEmbedding(
            embedding_dim=hidden_size,
            max_seq_len=max_seq_len,
            max_offset=max_offset,
            digit_token_ids=resolved_digits,
        )
        self.emb_norm = nn.LayerNorm(hidden_size)
        self.rotary_emb = RotaryEmbedding(dim=hidden_size // num_heads, max_seq_len=max_seq_len) if use_rope else None

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=hidden_size,
                    num_heads=num_heads,
                    feedforward_dim=feedforward_dim,
                    dropout=dropout,
                    norm_scheme=norm_scheme,
                    use_glu=use_glu,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.proj = nn.Linear(hidden_size, vocab_size, bias=False)
        self._init_weights(num_layers)

    def _init_weights(self, num_layers: int) -> None:
        # DeepNorm-straight initialization (McLeish et al., 2024) for stable Post-LN depth scaling.
        gain = (8 * num_layers) ** -0.25
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight, gain=gain)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=module.weight.shape[1] ** -0.5)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, S = input_ids.shape

        doc_ids: torch.Tensor | None = None
        padding_mask: torch.Tensor | None = None
        if attention_mask is not None and not attention_mask.all().item():
            padding_mask = attention_mask.reshape(B, 1, 1, S).to(torch.bool)
        elif attention_mask is None and (input_ids == self.embedding.padding_idx).any().item():
            padding_mask = (input_ids != self.embedding.padding_idx).reshape(B, 1, 1, S)

        if position_ids is not None:
            doc_ids = (torch.diff(position_ids, prepend=position_ids[:, :1] - 1, dim=-1) != 1).cumsum(-1)
            if (doc_ids[:, -1] > 0).any().item():
                doc_mask = (doc_ids[:, :, None] == doc_ids[:, None, :]).unsqueeze(1)
                padding_mask = doc_mask if padding_mask is None else (doc_mask & padding_mask)
            else:
                doc_ids = None

        injected = self.emb_norm(self.embedding(input_ids) + self.abacus_emb(input_ids, doc_ids=doc_ids))
        cos, sin = self.rotary_emb(injected, seq_len=S, position_ids=position_ids) if self.rotary_emb else (None, None)

        x = torch.zeros_like(injected) if self.input_injection else injected
        for block in self.blocks:
            x = block(
                x,
                injected_state=injected if self.input_injection else None,
                cos=cos,
                sin=sin,
                padding_mask=padding_mask,
            )

        return self.proj(self.norm(x))


class CausalLMCrossEntropyLoss(nn.CrossEntropyLoss):
    """Cross-entropy for logits with vocabulary in the last dimension."""

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return super().forward(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
