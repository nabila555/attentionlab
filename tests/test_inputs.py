"""Tests for turning raw user input into tensors and masks."""

import pytest
import torch

from attentionlab.core import AttentionInputError, causal_mask
from attentionlab.inputs import (
    PAD_TOKEN,
    build_mask,
    display_tokens,
    matrix_from_rows,
    parse_tokens,
    random_embeddings,
    valid_head_counts,
)

T, F = True, False


# --------------------------------------------------------------------------
# parse_tokens
# --------------------------------------------------------------------------


def test_parse_tokens_splits_on_any_whitespace():
    assert parse_tokens("  the cat\tsat \n down ") == ["the", "cat", "sat", "down"]


def test_parse_tokens_keeps_repeated_words():
    assert parse_tokens("the cat the") == ["the", "cat", "the"]


@pytest.mark.parametrize(
    "text, message",
    [("", "at least one word"), ("   \n", "at least one word"), (None, "must be text"), ("a b c d", "at most 3")],
)
def test_parse_tokens_rejects_bad_input(text, message):
    with pytest.raises(AttentionInputError, match=message):
        parse_tokens(text, max_tokens=3)


# --------------------------------------------------------------------------
# random_embeddings
# --------------------------------------------------------------------------


def test_random_embeddings_are_reproducible_and_seed_dependent():
    assert torch.equal(random_embeddings(4, 8, seed=3), random_embeddings(4, 8, seed=3))
    assert not torch.equal(random_embeddings(4, 8, seed=3), random_embeddings(4, 8, seed=4))


def test_random_embeddings_shape_dtype_and_rounding():
    x = random_embeddings(5, 3, seed=0)

    assert x.shape == (5, 3) and x.dtype == torch.float32
    assert torch.allclose(x * 100, torch.round(x * 100), atol=1e-3)  # two decimals


def test_random_embeddings_leave_the_global_rng_alone():
    torch.manual_seed(123)
    expected = torch.rand(1)
    torch.manual_seed(123)
    random_embeddings(4, 4, seed=0)

    assert torch.equal(torch.rand(1), expected)


@pytest.mark.parametrize("args", [(0, 4, 0), (4, 0, 0), (4, 4, -1), (4.0, 4, 0), (4, 4, True)])
def test_random_embeddings_reject_bad_arguments(args):
    with pytest.raises(AttentionInputError):
        random_embeddings(*args)


# --------------------------------------------------------------------------
# matrix_from_rows
# --------------------------------------------------------------------------


def test_matrix_from_rows_builds_a_float_tensor():
    m = matrix_from_rows([[1, 2.5], [-3, 0]], 2, 2)

    assert m.dtype == torch.float32
    assert m.tolist() == [[1.0, 2.5], [-3.0, 0.0]]


@pytest.mark.parametrize(
    "rows, message",
    [
        ([[1.0, None], [3.0, 4.0]], "Q, row 0, column 1 is empty"),
        ([[1.0, 2.0], [float("nan"), 4.0]], "Q, row 1, column 0 is empty"),
        ([[1.0, "abc"], [3.0, 4.0]], "is not a number"),
        ([[1.0, True], [3.0, 4.0]], "is not a number"),
        ([[1.0, float("inf")], [3.0, 4.0]], "is infinite"),
        ([[1.0, 2.0]], "must have 2 rows and 2 columns"),
        ([[1.0], [2.0]], "must have 2 rows and 2 columns"),
        ([[1.0, 2.0], [3.0]], "must have 2 rows and 2 columns"),
    ],
)
def test_matrix_from_rows_rejects_bad_cells(rows, message):
    with pytest.raises(AttentionInputError, match=message):
        matrix_from_rows(rows, 2, 2, name="Q")


# --------------------------------------------------------------------------
# build_mask and display_tokens
# --------------------------------------------------------------------------


def test_build_mask_returns_none_when_nothing_is_masked():
    assert build_mask(4) is None
    assert build_mask(4, num_real=4) is None  # every token is real


def test_build_mask_causal():
    assert torch.equal(build_mask(3, causal=True), causal_mask(3))


def test_build_mask_padding_hides_the_last_columns_for_every_query():
    mask = build_mask(3, num_real=2)

    assert mask.shape == (3, 3)
    assert torch.equal(mask, torch.tensor([[T, T, F]] * 3))


def test_build_mask_combines_causal_and_padding():
    expected = torch.tensor([[T, F, F], [T, T, F], [T, T, F]])
    assert torch.equal(build_mask(3, causal=True, num_real=2), expected)


@pytest.mark.parametrize(
    "seq_len, num_real, message",
    [(0, None, "seq_len"), (3, 0, "between 1 and 3"), (3, 4, "between 1 and 3"), (3, 1.5, "between 1 and 3")],
)
def test_build_mask_rejects_bad_arguments(seq_len, num_real, message):
    with pytest.raises(AttentionInputError, match=message):
        build_mask(seq_len, num_real=num_real)


def test_display_tokens_renames_padding():
    assert display_tokens(["a", "b", "c"]) == ["a", "b", "c"]
    assert display_tokens(["a", "b", "c"], num_real=1) == ["a", PAD_TOKEN, PAD_TOKEN]
    assert display_tokens(["a", "b", "c"], num_real=3) == ["a", "b", "c"]


# --------------------------------------------------------------------------
# valid_head_counts
# --------------------------------------------------------------------------


def test_valid_head_counts_are_the_divisors():
    assert valid_head_counts(8) == [1, 2, 4, 8]
    assert valid_head_counts(12) == [1, 2, 3, 4, 6, 12]
    assert valid_head_counts(1) == [1]


@pytest.mark.parametrize("bad", [0, -4, 8.0, True])
def test_valid_head_counts_reject_bad_d_model(bad):
    with pytest.raises(AttentionInputError):
        valid_head_counts(bad)
