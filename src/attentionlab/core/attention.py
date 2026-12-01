"""Scaled dot-product attention, written out one operation at a time.

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

Nothing here calls a built-in attention routine. Every intermediate tensor is
kept in an :class:`AttentionTrace` so the UI can show the whole calculation,
not only the final answer.

Shape legend
------------
    ...   any number of leading batch dimensions (may be none)
    L_q   number of queries
    L_k   number of keys (and of values: one value per key)
    d_k   query/key dimension
    d_v   value dimension
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


class AttentionInputError(ValueError):
    """Raised when the inputs to an attention computation are invalid."""


@dataclass(frozen=True)
class AttentionTrace:
    """Every intermediate result of one scaled dot-product attention pass."""

    query: Tensor  # (..., L_q, d_k)
    key: Tensor  # (..., L_k, d_k)
    value: Tensor  # (..., L_k, d_v)
    mask: Tensor | None  # broadcastable to (..., L_q, L_k); True = may attend
    raw_scores: Tensor  # (..., L_q, L_k)  Q K^T
    scale: float  # sqrt(d_k)
    scaled_scores: Tensor  # (..., L_q, L_k)  Q K^T / sqrt(d_k)
    masked_scores: Tensor  # (..., L_q, L_k)  scaled scores, -inf where masked
    weights: Tensor  # (..., L_q, L_k)  each row sums to 1
    output: Tensor  # (..., L_q, d_v)

    @property
    def d_k(self) -> int:
        return self.query.shape[-1]

    def select(self, *index: int) -> AttentionTrace:
        """Pick one entry along the leading dimensions of every tensor.

        ``trace.select(0)`` is batch entry 0; on a multi-head trace,
        ``trace.select(0, 3)`` is head 3 of batch entry 0. Handy for plotting,
        which needs plain 2-D matrices.
        """
        lead = self.raw_scores.shape[:-2]
        if len(index) > len(lead):
            raise AttentionInputError(
                f"Got {len(index)} indices but the trace only has {len(lead)} leading dimension(s)."
            )
        for i, size in zip(index, lead):
            if isinstance(i, bool) or not isinstance(i, int) or not -size <= i < size:
                raise AttentionInputError(f"Index {i!r} is out of range for a dimension of size {size}.")

        def pick(t: Tensor, target: torch.Size) -> Tensor:
            # Inputs and masks may be smaller than the scores (broadcasting),
            # so expand them to the full leading shape before indexing.
            return t.expand(*lead, *target)[index]

        mask = None if self.mask is None else pick(self.mask, self.raw_scores.shape[-2:])
        return AttentionTrace(
            query=pick(self.query, self.query.shape[-2:]),
            key=pick(self.key, self.key.shape[-2:]),
            value=pick(self.value, self.value.shape[-2:]),
            mask=mask,
            raw_scores=self.raw_scores[index],
            scale=self.scale,
            scaled_scores=self.scaled_scores[index],
            masked_scores=self.masked_scores[index],
            weights=self.weights[index],
            output=self.output[index],
        )

    def shapes(self) -> dict[str, tuple[int, ...]]:
        """Tensor name -> shape, in the order the calculation happens."""
        names = (
            "query",
            "key",
            "value",
            "raw_scores",
            "scaled_scores",
            "masked_scores",
            "weights",
            "output",
        )
        return {name: tuple(getattr(self, name).shape) for name in names}


def stable_softmax(scores: Tensor, dim: int = -1) -> Tensor:
    """Softmax written by hand: exp(x_i) / sum_j exp(x_j).

    Two details go beyond the textbook formula:

    * The row maximum is subtracted first. This leaves the result unchanged
      (the factor exp(-max) cancels in the ratio) but keeps exp() from
      overflowing on large scores.
    * A row that is entirely -inf (every key masked) returns all zeros instead
      of NaN. "Nothing to attend to" then means "contribute nothing".
    """
    row_max = scores.max(dim=dim, keepdim=True).values
    # A fully masked row has max = -inf, and (-inf) - (-inf) would be NaN.
    row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))

    exp = torch.exp(scores - row_max)  # exp(-inf) = 0, so masked entries drop out
    total = exp.sum(dim=dim, keepdim=True)

    # total == 0 only for fully masked rows; dividing 0 by 1 there gives zeros.
    return exp / torch.where(total > 0, total, torch.ones_like(total))


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None = None,
) -> AttentionTrace:
    """Compute scaled dot-product attention and return every intermediate step.

    Args:
        query: (..., L_q, d_k) floating-point tensor.
        key:   (..., L_k, d_k) floating-point tensor.
        value: (..., L_k, d_v) floating-point tensor.
        mask:  optional boolean tensor broadcastable to (..., L_q, L_k).
               True means "query i may attend to key j"; False blocks it.

    Raises:
        AttentionInputError: on wrong types, shapes, dtypes, or non-finite values.
    """
    _validate_inputs(query, key, value)
    d_k = query.shape[-1]

    # Step 1 - similarity. Entry (i, j) is the dot product of query i with
    # key j: large when the two vectors point the same way.
    raw_scores = query @ key.transpose(-2, -1)  # (..., L_q, L_k)

    # Step 2 - scale. A dot product of d_k terms has variance that grows with
    # d_k; dividing by sqrt(d_k) keeps the scores in a range where softmax
    # is not saturated (saturated softmax => vanishing gradients).
    scale = math.sqrt(d_k)
    scaled_scores = raw_scores / scale

    # Step 3 - mask. A blocked position gets a score of -inf, which softmax
    # turns into a weight of exactly 0.
    if mask is None:
        masked_scores = scaled_scores
    else:
        _validate_mask(mask, scaled_scores.shape)
        masked_scores = scaled_scores.masked_fill(~mask, float("-inf"))

    # Step 4 - normalise each row into a probability distribution over keys.
    weights = stable_softmax(masked_scores, dim=-1)

    # Step 5 - mix. Each output row is a weighted average of the value rows.
    output = weights @ value  # (..., L_q, d_v)

    return AttentionTrace(
        query=query,
        key=key,
        value=value,
        mask=mask,
        raw_scores=raw_scores,
        scale=scale,
        scaled_scores=scaled_scores,
        masked_scores=masked_scores,
        weights=weights,
        output=output,
    )


def _validate_inputs(query: Tensor, key: Tensor, value: Tensor) -> None:
    tensors = {"query": query, "key": key, "value": value}

    for name, t in tensors.items():
        if not isinstance(t, Tensor):
            raise AttentionInputError(f"{name} must be a torch.Tensor, got {type(t).__name__}.")
        if not t.is_floating_point():
            raise AttentionInputError(f"{name} must have a floating-point dtype, got {t.dtype}.")
        if t.dim() < 2:
            raise AttentionInputError(
                f"{name} must have at least 2 dimensions (sequence, features), "
                f"got shape {tuple(t.shape)}."
            )
        if 0 in t.shape:
            raise AttentionInputError(f"{name} has an empty dimension: shape {tuple(t.shape)}.")
        if not torch.isfinite(t).all():
            raise AttentionInputError(f"{name} contains NaN or infinite values.")

    if query.shape[-1] != key.shape[-1]:
        raise AttentionInputError(
            "query and key must share the last dimension d_k to take a dot product: "
            f"got {query.shape[-1]} and {key.shape[-1]}."
        )
    if key.shape[-2] != value.shape[-2]:
        raise AttentionInputError(
            "key and value must have the same sequence length (one value per key): "
            f"got {key.shape[-2]} and {value.shape[-2]}."
        )
    if not (query.dtype == key.dtype == value.dtype):
        raise AttentionInputError(
            f"query, key and value must share a dtype: got {query.dtype}, {key.dtype}, {value.dtype}."
        )
    try:
        torch.broadcast_shapes(query.shape[:-2], key.shape[:-2], value.shape[:-2])
    except RuntimeError as exc:
        raise AttentionInputError(
            "Leading (batch) dimensions are not broadcastable: "
            f"{tuple(query.shape[:-2])}, {tuple(key.shape[:-2])}, {tuple(value.shape[:-2])}."
        ) from exc


def _validate_mask(mask: Tensor, scores_shape: torch.Size) -> None:
    if not isinstance(mask, Tensor):
        raise AttentionInputError(f"mask must be a torch.Tensor, got {type(mask).__name__}.")
    if mask.dtype != torch.bool:
        raise AttentionInputError(f"mask must be a boolean tensor (True = attend), got {mask.dtype}.")
    try:
        broadcast = torch.broadcast_shapes(mask.shape, scores_shape)
    except RuntimeError as exc:
        raise AttentionInputError(
            f"mask shape {tuple(mask.shape)} is not broadcastable to the score shape {tuple(scores_shape)}."
        ) from exc
    # Broadcasting must not enlarge the scores, e.g. a mask with an extra batch dim.
    if broadcast != scores_shape:
        raise AttentionInputError(
            f"mask shape {tuple(mask.shape)} is larger than the score shape {tuple(scores_shape)}."
        )
