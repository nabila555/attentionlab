"""Turn raw user input into validated tensors and masks.

This is the boundary between the UI and the math: everything a person can type
or click is checked here, and every problem is reported as an
``AttentionInputError`` with a message that can be shown to them as is.
No Streamlit imports, so it is all unit-testable.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from attentionlab.core import (
    AttentionInputError,
    attention_mask_from_padding,
    causal_mask,
    combine_masks,
    padding_mask_from_lengths,
)

MAX_TOKENS = 12
PAD_TOKEN = "[PAD]"


def parse_tokens(text: str, max_tokens: int = MAX_TOKENS) -> list[str]:
    """Split a sentence into whitespace-separated tokens.

    Real models use subword tokenizers; splitting on spaces is enough to give
    each row and column of a heatmap a readable name.
    """
    if not isinstance(text, str):
        raise AttentionInputError("The sentence must be text.")
    tokens = text.split()
    if not tokens:
        raise AttentionInputError("Type at least one word.")
    if len(tokens) > max_tokens:
        raise AttentionInputError(
            f"That is {len(tokens)} tokens; please use at most {max_tokens} so the heatmaps stay readable."
        )
    return tokens


def random_embeddings(num_tokens: int, dim: int, seed: int = 0) -> Tensor:
    """(num_tokens, dim) standard-normal vectors, rounded to 2 decimals.

    Uses its own generator, so the same seed always gives the same numbers and
    the global PyTorch random state is left alone. Rounding keeps the values
    pleasant to read and edit by hand.
    """
    for name, n in (("num_tokens", num_tokens), ("dim", dim)):
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise AttentionInputError(f"{name} must be a positive integer, got {n!r}.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise AttentionInputError(f"seed must be a non-negative integer, got {seed!r}.")

    generator = torch.Generator().manual_seed(seed)
    return torch.round(torch.randn(num_tokens, dim, generator=generator) * 100) / 100


def matrix_from_rows(rows: Sequence[Sequence[Any]], num_rows: int, num_cols: int, name: str = "matrix") -> Tensor:
    """Build a (num_rows, num_cols) float tensor from hand-edited table cells.

    Table widgets can hand back empty cells (None/NaN) or text, so every cell
    is checked before it reaches the math.
    """
    rows = [list(row) for row in rows]
    if len(rows) != num_rows or any(len(row) != num_cols for row in rows):
        raise AttentionInputError(f"{name} must have {num_rows} rows and {num_cols} columns.")

    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            where = f"{name}, row {r}, column {c}"
            if cell is None or (isinstance(cell, float) and math.isnan(cell)):
                raise AttentionInputError(f"{where} is empty. Every cell needs a number.")
            if isinstance(cell, bool) or not isinstance(cell, (int, float)):
                raise AttentionInputError(f"{where} is not a number: {cell!r}.")
            if math.isinf(cell):
                raise AttentionInputError(f"{where} is infinite. Use a finite number.")

    return torch.tensor(rows, dtype=torch.float32)


def build_mask(seq_len: int, *, causal: bool = False, num_real: int | None = None) -> Tensor | None:
    """(L, L) mask for one sequence from the two UI switches, or None if nothing is masked.

    Args:
        causal:   block every query from looking at later tokens.
        num_real: the first ``num_real`` tokens are real, the rest are padding.
                  None means there is no padding.
    """
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len <= 0:
        raise AttentionInputError(f"seq_len must be a positive integer, got {seq_len!r}.")
    if num_real is not None:
        if isinstance(num_real, bool) or not isinstance(num_real, int) or not 1 <= num_real <= seq_len:
            raise AttentionInputError(f"num_real must be between 1 and {seq_len}, got {num_real!r}.")

    masks = []
    if causal:
        masks.append(causal_mask(seq_len))
    if num_real is not None and num_real < seq_len:
        token_mask = padding_mask_from_lengths([num_real], seq_len=seq_len)  # (1, L)
        masks.append(attention_mask_from_padding(token_mask, head_axis=False)[0])  # (1, L)
    if not masks:
        return None
    # expand: a padding-only mask is (1, L); give it one row per query.
    return combine_masks(*masks).expand(seq_len, seq_len)


def display_tokens(tokens: Sequence[str], num_real: int | None = None) -> list[str]:
    """Token labels for plots, with padded positions renamed to [PAD]."""
    tokens = list(tokens)
    if num_real is None:
        return tokens
    return tokens[:num_real] + [PAD_TOKEN] * (len(tokens) - num_real)


def valid_head_counts(d_model: int) -> list[int]:
    """Every number of heads that divides d_model evenly."""
    if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model <= 0:
        raise AttentionInputError(f"d_model must be a positive integer, got {d_model!r}.")
    return [h for h in range(1, d_model + 1) if d_model % h == 0]
