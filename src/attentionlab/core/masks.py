"""Builders for attention masks.

Every mask in AttentionLab is a boolean tensor where **True means "may attend"**
and False means "blocked". A mask is laid out like the score matrix:

    mask[..., i, j]  answers  "may query i look at key j?"

so rows are queries and columns are keys.

Two masks cover almost every Transformer:

* Causal mask   - token i may only look at tokens 0..i. Used by decoders
                  (GPT-style models) so a prediction cannot peek at the answer.
* Padding mask  - nobody may look at [PAD] tokens. Sequences in a batch are
                  padded to a common length; the padding carries no meaning.

Shape legend: B = batch size, L = sequence length, H = number of heads.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from attentionlab.core.attention import AttentionInputError


def causal_mask(seq_len: int) -> Tensor:
    """(L, L) lower-triangular mask: query i may attend to keys 0..i.

        seq_len = 4      key ->  0  1  2  3
                  query 0      [ T  .  .  . ]
                  query 1      [ T  T  .  . ]
                  query 2      [ T  T  T  . ]
                  query 3      [ T  T  T  T ]
    """
    _require_positive_int("seq_len", seq_len)
    # tril keeps the diagonal and everything below it: j <= i.
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))


def padding_mask_from_lengths(lengths: Tensor | Sequence[int], seq_len: int | None = None) -> Tensor:
    """(B, L) token mask from sequence lengths: True for real tokens, False for padding.

    Assumes right-padding, i.e. the real tokens come first.

        lengths = [3, 1], seq_len = 4  ->  [[T, T, T, .],
                                            [T, ., ., .]]

    Args:
        lengths: one non-negative integer per sequence.
        seq_len: padded length L. Defaults to the longest sequence.
    """
    if isinstance(lengths, Tensor):
        if lengths.dtype == torch.bool or lengths.is_floating_point() or lengths.is_complex():
            raise AttentionInputError(f"lengths must be integers, got dtype {lengths.dtype}.")
        lengths_t = lengths.to(torch.long)
    else:
        try:
            items = list(lengths)
        except TypeError as exc:
            raise AttentionInputError("lengths must be a sequence of integers or a tensor.") from exc
        if any(isinstance(n, bool) or not isinstance(n, int) for n in items):
            raise AttentionInputError("lengths must contain only integers.")
        lengths_t = torch.tensor(items, dtype=torch.long)

    if lengths_t.dim() != 1 or lengths_t.numel() == 0:
        raise AttentionInputError(
            f"lengths must be a non-empty 1-D collection, got shape {tuple(lengths_t.shape)}."
        )
    if (lengths_t < 0).any():
        raise AttentionInputError("lengths must be non-negative.")

    longest = int(lengths_t.max())
    if seq_len is None:
        seq_len = longest
    _require_positive_int("seq_len", seq_len)
    if longest > seq_len:
        raise AttentionInputError(f"A sequence of length {longest} does not fit in seq_len={seq_len}.")

    # positions (1, L) < lengths (B, 1) broadcasts to (B, L):
    # position p of sequence b is real exactly when p < lengths[b].
    positions = torch.arange(seq_len).unsqueeze(0)
    return positions < lengths_t.unsqueeze(1)


def padding_mask_from_ids(token_ids: Tensor, pad_id: int) -> Tensor:
    """(B, L) token mask from token ids: True wherever the id is not ``pad_id``.

    Unlike :func:`padding_mask_from_lengths` this works for any padding side.
    """
    if not isinstance(token_ids, Tensor):
        raise AttentionInputError(f"token_ids must be a torch.Tensor, got {type(token_ids).__name__}.")
    if token_ids.dtype == torch.bool or token_ids.is_floating_point() or token_ids.is_complex():
        raise AttentionInputError(f"token_ids must be integers, got dtype {token_ids.dtype}.")
    if token_ids.dim() != 2 or 0 in token_ids.shape:
        raise AttentionInputError(
            f"token_ids must have shape (B, L) with no empty dimension, got {tuple(token_ids.shape)}."
        )
    if isinstance(pad_id, bool) or not isinstance(pad_id, int):
        raise AttentionInputError(f"pad_id must be an integer, got {pad_id!r}.")
    return token_ids != pad_id


def attention_mask_from_padding(
    token_mask: Tensor,
    *,
    head_axis: bool = True,
    mask_queries: bool = False,
) -> Tensor:
    """Turn a (B, L) token mask into a mask shaped like the attention scores.

    Padding is a statement about *keys*: no query should read from a [PAD]
    token. So the token mask is placed on the last (key) axis and left to
    broadcast over queries (and heads).

    Args:
        token_mask:   (B, L) boolean, True for real tokens.
        head_axis:    True  -> (B, 1, 1, L), for multi-head scores (B, H, L, L).
                      False -> (B, 1, L),    for single-head scores (B, L, L).
        mask_queries: also block the rows that belong to [PAD] queries, giving
                      (B, 1, L, L) or (B, L, L). Those rows then have nothing
                      to attend to and produce all-zero weights. Off by
                      default, as in most libraries: outputs at padded
                      positions are simply ignored downstream.
    """
    if not isinstance(token_mask, Tensor):
        raise AttentionInputError(f"token_mask must be a torch.Tensor, got {type(token_mask).__name__}.")
    if token_mask.dtype != torch.bool:
        raise AttentionInputError(f"token_mask must be boolean, got dtype {token_mask.dtype}.")
    if token_mask.dim() != 2 or 0 in token_mask.shape:
        raise AttentionInputError(
            f"token_mask must have shape (B, L) with no empty dimension, got {tuple(token_mask.shape)}."
        )

    keys = token_mask.unsqueeze(1)  # (B, 1, L): one row, broadcast to every query
    if mask_queries:
        queries = token_mask.unsqueeze(2)  # (B, L, 1): one column, broadcast to every key
        keys = keys & queries  # (B, L, L): allowed only if query AND key are real
    return keys.unsqueeze(1) if head_axis else keys


def combine_masks(*masks: Tensor) -> Tensor:
    """Logical AND of several masks: a position is allowed only if every mask allows it.

    The masks are broadcast against each other, so a (L, L) causal mask and a
    (B, 1, 1, L) padding mask combine into (B, 1, L, L).
    """
    if not masks:
        raise AttentionInputError("combine_masks needs at least one mask.")
    for i, m in enumerate(masks):
        if not isinstance(m, Tensor):
            raise AttentionInputError(f"Mask {i} must be a torch.Tensor, got {type(m).__name__}.")
        if m.dtype != torch.bool:
            raise AttentionInputError(f"Mask {i} must be boolean, got dtype {m.dtype}.")
    try:
        torch.broadcast_shapes(*(m.shape for m in masks))
    except RuntimeError as exc:
        shapes = ", ".join(str(tuple(m.shape)) for m in masks)
        raise AttentionInputError(f"Mask shapes are not broadcastable: {shapes}.") from exc

    combined = masks[0]
    for m in masks[1:]:
        combined = combined & m
    return combined


def _require_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise AttentionInputError(f"{name} must be a positive integer, got {value!r}.")
