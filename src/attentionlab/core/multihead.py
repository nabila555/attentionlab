"""Multi-head self-attention, built on the from-scratch scaled dot-product core.

    MultiHead(X) = Concat(head_1, ..., head_h) W_o
    head_i       = Attention(X W_q, X W_k, X W_v) restricted to slice i

One attention pattern can only express one kind of relationship per token.
Multi-head attention runs h smaller attentions in parallel, each in its own
d_head = d_model / h dimensional subspace, then mixes their results with W_o.

Shape legend
------------
    B        batch size (optional: an unbatched (L, d_model) input also works)
    L        sequence length
    H        number of heads
    d_model  embedding size
    d_head   d_model / H, the per-head query/key/value size
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from attentionlab.core.attention import (
    AttentionInputError,
    AttentionTrace,
    scaled_dot_product_attention,
)


def split_heads(x: Tensor, num_heads: int) -> Tensor:
    """(..., L, d_model) -> (..., H, L, d_head).

    Head i receives features [i * d_head, (i + 1) * d_head) of every token.
    No numbers change; the tensor is only re-indexed.
    """
    d_model = x.shape[-1]
    if d_model % num_heads != 0:
        raise AttentionInputError(
            f"Last dimension ({d_model}) must be divisible by num_heads ({num_heads})."
        )
    # (..., L, d_model) -> (..., L, H, d_head): cut the feature axis into H chunks.
    x = x.unflatten(-1, (num_heads, d_model // num_heads))
    # (..., L, H, d_head) -> (..., H, L, d_head): put H next to the batch axes so
    # each head looks like its own independent batch entry to the attention core.
    return x.transpose(-3, -2)


def merge_heads(x: Tensor) -> Tensor:
    """(..., H, L, d_head) -> (..., L, H * d_head). Exact inverse of split_heads."""
    if x.dim() < 3:
        raise AttentionInputError(
            f"Expected at least 3 dimensions (heads, sequence, features), got shape {tuple(x.shape)}."
        )
    return x.transpose(-3, -2).flatten(-2)


@dataclass(frozen=True)
class MultiHeadAttentionTrace:
    """Every intermediate result of one multi-head self-attention pass."""

    x: Tensor  # (B, L, d_model)  input
    q_proj: Tensor  # (B, L, d_model)  X W_q
    k_proj: Tensor  # (B, L, d_model)  X W_k
    v_proj: Tensor  # (B, L, d_model)  X W_v
    heads: AttentionTrace  # all tensors (B, H, L, ...): one attention per head
    concat: Tensor  # (B, L, d_model)  head outputs side by side
    output: Tensor  # (B, L, d_model)  concat W_o

    @property
    def weights(self) -> Tensor:
        """Attention weights per head, shape (B, H, L, L)."""
        return self.heads.weights

    @property
    def num_heads(self) -> int:
        return self.heads.query.shape[-3]

    @property
    def d_head(self) -> int:
        return self.heads.query.shape[-1]

    def shapes(self) -> dict[str, tuple[int, ...]]:
        """Tensor name -> shape, in the order the calculation happens."""
        return {
            "x": tuple(self.x.shape),
            "q_proj": tuple(self.q_proj.shape),
            "k_proj": tuple(self.k_proj.shape),
            "v_proj": tuple(self.v_proj.shape),
            **{f"heads.{name}": shape for name, shape in self.heads.shapes().items()},
            "concat": tuple(self.concat.shape),
            "output": tuple(self.output.shape),
        }


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with learnable projections W_q, W_k, W_v, W_o."""

    def __init__(self, d_model: int, num_heads: int, bias: bool = True) -> None:
        super().__init__()
        for name, n in (("d_model", d_model), ("num_heads", num_heads)):
            if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
                raise AttentionInputError(f"{name} must be a positive integer, got {n!r}.")
        if d_model % num_heads != 0:
            raise AttentionInputError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads}) "
                "so every head gets the same number of dimensions."
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        # Each projection is one d_model x d_model matrix. Slicing its output
        # into H chunks is the same as giving every head its own smaller
        # (d_model -> d_head) projection, just stored in a single matrix.
        self.w_q = nn.Linear(d_model, d_model, bias=bias)
        self.w_k = nn.Linear(d_model, d_model, bias=bias)
        self.w_v = nn.Linear(d_model, d_model, bias=bias)
        # W_o lets the heads talk to each other: without it, output feature j
        # would only ever depend on the single head that owns slice j.
        self.w_o = nn.Linear(d_model, d_model, bias=bias)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> MultiHeadAttentionTrace:
        """Run self-attention over ``x`` and return every intermediate step.

        Args:
            x:    (B, L, d_model) or unbatched (L, d_model).
            mask: optional boolean tensor, True = may attend. Accepted shapes
                  for a batched input: (L, L) shared by everything,
                  (B, L, L) per batch entry, or anything broadcastable to
                  (B, H, L, L) such as a (B, 1, 1, L) padding mask.
        """
        self._validate_input(x)

        # Step 1 - project. The same tokens play three roles, each with its
        # own learned view: what am I looking for (Q), what do I offer as a
        # match (K), and what do I pass on if matched (V).
        q_proj, k_proj, v_proj = self.w_q(x), self.w_k(x), self.w_v(x)

        # Step 2 - split into heads: (B, L, d_model) -> (B, H, L, d_head).
        q, k, v = (split_heads(t, self.num_heads) for t in (q_proj, k_proj, v_proj))

        # A mask with as many dimensions as x has no head axis yet, e.g.
        # (B, L, L). Insert one so it broadcasts across heads, not across batch.
        if isinstance(mask, Tensor) and mask.dim() == x.dim():
            mask = mask.unsqueeze(-3)

        # Step 3 - attend. H sits among the leading "batch" dimensions, so the
        # single-head core runs all heads at once, each scaled by sqrt(d_head).
        heads = scaled_dot_product_attention(q, k, v, mask=mask)

        # Step 4 - concatenate: (B, H, L, d_head) -> (B, L, d_model).
        concat = merge_heads(heads.output)

        # Step 5 - mix the heads with the output projection.
        output = self.w_o(concat)

        return MultiHeadAttentionTrace(
            x=x, q_proj=q_proj, k_proj=k_proj, v_proj=v_proj,
            heads=heads, concat=concat, output=output,
        )

    def _validate_input(self, x: Tensor) -> None:
        if not isinstance(x, Tensor):
            raise AttentionInputError(f"x must be a torch.Tensor, got {type(x).__name__}.")
        if not x.is_floating_point():
            raise AttentionInputError(f"x must have a floating-point dtype, got {x.dtype}.")
        if x.dim() not in (2, 3):
            raise AttentionInputError(
                f"x must have shape (L, d_model) or (B, L, d_model), got {tuple(x.shape)}."
            )
        if x.shape[-1] != self.d_model:
            raise AttentionInputError(
                f"Last dimension of x must equal d_model ({self.d_model}), got {x.shape[-1]}."
            )
        if 0 in x.shape:
            raise AttentionInputError(f"x has an empty dimension: shape {tuple(x.shape)}.")
        if x.dtype != self.w_q.weight.dtype:
            raise AttentionInputError(
                f"x has dtype {x.dtype} but the layer's weights are {self.w_q.weight.dtype}."
            )
        if not torch.isfinite(x).all():
            raise AttentionInputError("x contains NaN or infinite values.")
