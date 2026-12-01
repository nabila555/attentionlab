"""Tests for the causal and padding mask builders."""

import pytest
import torch
from torch import nn

from attentionlab.core import (
    AttentionInputError,
    MultiHeadSelfAttention,
    attention_mask_from_padding,
    causal_mask,
    combine_masks,
    padding_mask_from_ids,
    padding_mask_from_lengths,
    scaled_dot_product_attention,
)

T, F = True, False


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def rand(*shape):
    return torch.randn(*shape, dtype=torch.float64)


# --------------------------------------------------------------------------
# Causal mask
# --------------------------------------------------------------------------


def test_causal_mask_values():
    expected = torch.tensor([[T, F, F], [T, T, F], [T, T, T]])
    mask = causal_mask(3)

    assert mask.dtype == torch.bool
    assert torch.equal(mask, expected)


@pytest.mark.parametrize("n", [1, 2, 7])
def test_causal_mask_allows_exactly_j_le_i(n):
    mask = causal_mask(n)
    for i in range(n):
        for j in range(n):
            assert mask[i, j].item() == (j <= i)


def test_causal_mask_matches_pytorch_reference():
    # PyTorch's helper is additive: 0 where allowed, -inf where blocked.
    reference = nn.Transformer.generate_square_subsequent_mask(6)
    assert torch.equal(causal_mask(6), reference == 0)


@pytest.mark.parametrize("bad", [0, -1, 2.0, "3", True, None])
def test_causal_mask_rejects_bad_length(bad):
    with pytest.raises(AttentionInputError, match="seq_len must be a positive integer"):
        causal_mask(bad)


# --------------------------------------------------------------------------
# Padding masks
# --------------------------------------------------------------------------


def test_padding_mask_from_lengths_values():
    expected = torch.tensor([[T, T, T, F], [T, F, F, F], [T, T, T, T]])

    assert torch.equal(padding_mask_from_lengths([3, 1, 4]), expected)
    assert torch.equal(padding_mask_from_lengths(torch.tensor([3, 1, 4])), expected)


def test_padding_mask_from_lengths_with_explicit_seq_len():
    mask = padding_mask_from_lengths([2, 1], seq_len=5)

    assert mask.shape == (2, 5)
    assert mask.sum(dim=1).tolist() == [2, 1]


def test_padding_mask_zero_length_sequence_is_all_padding():
    mask = padding_mask_from_lengths([0, 2])
    assert torch.equal(mask, torch.tensor([[F, F], [T, T]]))


@pytest.mark.parametrize(
    "lengths, seq_len, message",
    [
        ([], None, "non-empty 1-D"),
        ([[1, 2]], None, "only integers"),
        (torch.tensor([[1, 2]]), None, "non-empty 1-D"),
        ([1, -1], None, "non-negative"),
        ([1.5, 2], None, "only integers"),
        ([True, 2], None, "only integers"),
        (torch.tensor([1.0, 2.0]), None, "must be integers"),
        ([3, 5], 4, "does not fit"),
        ([0, 0], None, "seq_len must be a positive integer"),
        ([1, 2], 0, "seq_len must be a positive integer"),
        (3, None, "sequence of integers or a tensor"),
    ],
)
def test_padding_mask_from_lengths_rejects_bad_input(lengths, seq_len, message):
    with pytest.raises(AttentionInputError, match=message):
        padding_mask_from_lengths(lengths, seq_len)


def test_padding_mask_from_ids_handles_any_padding_side():
    ids = torch.tensor([[0, 0, 7, 9], [5, 6, 0, 0]])  # left-padded and right-padded
    expected = torch.tensor([[F, F, T, T], [T, T, F, F]])

    assert torch.equal(padding_mask_from_ids(ids, pad_id=0), expected)


def test_padding_masks_agree_for_right_padding():
    ids = torch.tensor([[4, 5, 6, 0], [4, 0, 0, 0]])
    assert torch.equal(padding_mask_from_ids(ids, pad_id=0), padding_mask_from_lengths([3, 1], seq_len=4))


@pytest.mark.parametrize(
    "ids, pad_id, message",
    [
        ([[1, 0]], 0, "torch.Tensor"),
        (torch.tensor([[1.0, 0.0]]), 0, "must be integers"),
        (torch.tensor([1, 0]), 0, r"\(B, L\)"),
        (torch.empty(2, 0, dtype=torch.long), 0, r"\(B, L\)"),
        (torch.tensor([[1, 0]]), 0.0, "pad_id must be an integer"),
    ],
)
def test_padding_mask_from_ids_rejects_bad_input(ids, pad_id, message):
    with pytest.raises(AttentionInputError, match=message):
        padding_mask_from_ids(ids, pad_id)


# --------------------------------------------------------------------------
# Token mask -> attention mask
# --------------------------------------------------------------------------


def test_attention_mask_from_padding_shapes():
    token_mask = padding_mask_from_lengths([3, 1], seq_len=4)

    assert attention_mask_from_padding(token_mask).shape == (2, 1, 1, 4)
    assert attention_mask_from_padding(token_mask, head_axis=False).shape == (2, 1, 4)
    assert attention_mask_from_padding(token_mask, mask_queries=True).shape == (2, 1, 4, 4)
    assert attention_mask_from_padding(token_mask, head_axis=False, mask_queries=True).shape == (2, 4, 4)


def test_attention_mask_from_padding_hides_padded_keys_from_every_query():
    token_mask = torch.tensor([[T, T, F]])
    mask = attention_mask_from_padding(token_mask, head_axis=False).expand(1, 3, 3)

    assert torch.equal(mask[0], torch.tensor([[T, T, F]] * 3))


def test_attention_mask_from_padding_can_also_block_padded_queries():
    token_mask = torch.tensor([[T, T, F]])
    mask = attention_mask_from_padding(token_mask, head_axis=False, mask_queries=True)

    assert torch.equal(mask[0], torch.tensor([[T, T, F], [T, T, F], [F, F, F]]))


@pytest.mark.parametrize(
    "token_mask, message",
    [
        ([[True, False]], "torch.Tensor"),
        (torch.ones(2, 3), "must be boolean"),
        (torch.ones(3, dtype=torch.bool), r"\(B, L\)"),
        (torch.ones(2, 3, 3, dtype=torch.bool), r"\(B, L\)"),
    ],
)
def test_attention_mask_from_padding_rejects_bad_input(token_mask, message):
    with pytest.raises(AttentionInputError, match=message):
        attention_mask_from_padding(token_mask)


# --------------------------------------------------------------------------
# Combining masks
# --------------------------------------------------------------------------


def test_combine_causal_and_padding():
    token_mask = torch.tensor([[T, T, F]])
    combined = combine_masks(causal_mask(3), attention_mask_from_padding(token_mask))

    assert combined.shape == (1, 1, 3, 3)
    # Lower triangle, with the padded key's column removed.
    assert torch.equal(combined[0, 0], torch.tensor([[T, F, F], [T, T, F], [T, T, F]]))


def test_combine_masks_is_logical_and():
    a, b = torch.rand(4, 4) > 0.5, torch.rand(4, 4) > 0.5

    assert torch.equal(combine_masks(a, b), a & b)
    assert torch.equal(combine_masks(a, b), combine_masks(b, a))
    assert torch.equal(combine_masks(a), a)
    assert torch.equal(combine_masks(a, torch.ones(4, 4, dtype=torch.bool)), a)


@pytest.mark.parametrize(
    "masks, message",
    [
        ((), "at least one mask"),
        ((torch.ones(3, 3),), "must be boolean"),
        ((torch.ones(3, 3, dtype=torch.bool), [[True]]), "torch.Tensor"),
        ((torch.ones(3, 3, dtype=torch.bool), torch.ones(4, 4, dtype=torch.bool)), "not broadcastable"),
    ],
)
def test_combine_masks_rejects_bad_input(masks, message):
    with pytest.raises(AttentionInputError, match=message):
        combine_masks(*masks)


# --------------------------------------------------------------------------
# Effect on attention
# --------------------------------------------------------------------------


def test_padded_keys_get_zero_weight_and_do_not_influence_real_tokens():
    x = rand(2, 4, 8)
    token_mask = padding_mask_from_lengths([3, 2], seq_len=4)
    mask = attention_mask_from_padding(token_mask, head_axis=False)
    before = scaled_dot_product_attention(x, x, x, mask=mask)

    # Weight on every padded key is exactly zero.
    assert (before.weights[0, :, 3] == 0).all()
    assert (before.weights[1, :, 2:] == 0).all()

    # Overwrite the padding with different junk: real tokens must not notice.
    # (Keys/values only; the queries are kept, so the rows stay comparable.)
    junk = x.clone()
    junk[~token_mask] = 99.0
    after = scaled_dot_product_attention(x, junk, junk, mask=mask)

    assert torch.equal(before.output, after.output)


def test_without_padding_mask_the_padding_leaks():
    x = rand(1, 4, 8)
    junk = x.clone()
    junk[0, 3] = 99.0

    clean = scaled_dot_product_attention(x, x, x).output
    leaked = scaled_dot_product_attention(x, junk, junk).output

    assert not torch.allclose(clean[0, :3], leaked[0, :3])


def test_mask_queries_zeroes_the_padded_rows():
    x = rand(1, 3, 4)
    token_mask = torch.tensor([[T, T, F]])
    mask = attention_mask_from_padding(token_mask, head_axis=False, mask_queries=True)

    trace = scaled_dot_product_attention(x, x, x, mask=mask)

    assert (trace.weights[0, 2] == 0).all() and (trace.output[0, 2] == 0).all()
    assert torch.allclose(trace.weights[0, :2].sum(dim=-1), torch.ones(2, dtype=torch.float64))


def test_all_padding_sequence_produces_zeros_not_nan():
    x = rand(2, 2, 4)
    mask = attention_mask_from_padding(padding_mask_from_lengths([0, 2]), head_axis=False)

    trace = scaled_dot_product_attention(x, x, x, mask=mask)

    assert torch.isfinite(trace.output).all()
    assert (trace.weights[0] == 0).all()


def test_combined_mask_matches_pytorch_multihead_reference():
    ours = MultiHeadSelfAttention(8, 2).double()
    ref = nn.MultiheadAttention(8, 2, batch_first=True).double()
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([ours.w_q.weight, ours.w_k.weight, ours.w_v.weight]))
        ref.in_proj_bias.copy_(torch.cat([ours.w_q.bias, ours.w_k.bias, ours.w_v.bias]))
        ref.out_proj.weight.copy_(ours.w_o.weight)
        ref.out_proj.bias.copy_(ours.w_o.bias)

    x = rand(2, 5, 8)
    token_mask = padding_mask_from_lengths([5, 3], seq_len=5)
    causal = causal_mask(5)

    trace = ours(x, mask=combine_masks(causal, attention_mask_from_padding(token_mask)))
    # PyTorch takes the two masks separately, with True = blocked.
    ref_out, ref_weights = ref(
        x, x, x, attn_mask=~causal, key_padding_mask=~token_mask, average_attn_weights=False
    )

    assert trace.weights.shape == (2, 2, 5, 5)
    assert torch.allclose(trace.output, ref_out, atol=1e-10)
    assert torch.allclose(trace.weights, ref_weights, atol=1e-10)
