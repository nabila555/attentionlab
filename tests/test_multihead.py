"""Tests for the from-scratch multi-head self-attention."""

import math

import pytest
import torch
from torch import nn

from attentionlab.core import (
    AttentionInputError,
    MultiHeadSelfAttention,
    merge_heads,
    scaled_dot_product_attention,
    split_heads,
)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def make(d_model=8, num_heads=2, bias=True):
    # float64 so comparisons against the reference can use tight tolerances.
    return MultiHeadSelfAttention(d_model, num_heads, bias=bias).double()


def rand(*shape):
    return torch.randn(*shape, dtype=torch.float64)


def reference_from(ours: MultiHeadSelfAttention) -> nn.MultiheadAttention:
    """An nn.MultiheadAttention carrying exactly the same weights as ``ours``."""
    has_bias = ours.w_q.bias is not None
    ref = nn.MultiheadAttention(ours.d_model, ours.num_heads, bias=has_bias, batch_first=True).double()
    with torch.no_grad():
        # PyTorch stores W_q, W_k, W_v stacked in one (3 * d_model, d_model) matrix.
        ref.in_proj_weight.copy_(torch.cat([ours.w_q.weight, ours.w_k.weight, ours.w_v.weight]))
        ref.out_proj.weight.copy_(ours.w_o.weight)
        if has_bias:
            ref.in_proj_bias.copy_(torch.cat([ours.w_q.bias, ours.w_k.bias, ours.w_v.bias]))
            ref.out_proj.bias.copy_(ours.w_o.bias)
    return ref


# --------------------------------------------------------------------------
# Head splitting
# --------------------------------------------------------------------------


def test_split_heads_gives_each_head_a_contiguous_feature_slice():
    x = rand(2, 5, 12)
    heads = split_heads(x, num_heads=3)

    assert heads.shape == (2, 3, 5, 4)
    for h in range(3):
        assert torch.equal(heads[:, h], x[:, :, h * 4 : (h + 1) * 4])


@pytest.mark.parametrize("shape, num_heads", [((5, 12), 3), ((2, 5, 12), 4), ((2, 5, 12), 1), ((2, 5, 12), 12)])
def test_merge_heads_inverts_split_heads(shape, num_heads):
    x = rand(*shape)
    assert torch.equal(merge_heads(split_heads(x, num_heads)), x)


def test_split_heads_rejects_indivisible_dimension():
    with pytest.raises(AttentionInputError, match="divisible"):
        split_heads(rand(2, 5, 10), num_heads=3)


def test_merge_heads_rejects_too_few_dimensions():
    with pytest.raises(AttentionInputError, match="at least 3"):
        merge_heads(rand(5, 4))


# --------------------------------------------------------------------------
# Numerical correctness against nn.MultiheadAttention
# --------------------------------------------------------------------------


@pytest.mark.parametrize("num_heads", [1, 2, 4, 8])
@pytest.mark.parametrize("bias", [True, False])
def test_matches_pytorch_reference(num_heads, bias):
    ours = make(8, num_heads, bias=bias)
    x = rand(3, 6, 8)

    trace = ours(x)
    ref_out, ref_weights = reference_from(ours)(x, x, x, average_attn_weights=False)

    assert torch.allclose(trace.output, ref_out, atol=1e-10)
    assert torch.allclose(trace.weights, ref_weights, atol=1e-10)  # per head: (B, H, L, L)


def test_matches_pytorch_reference_with_causal_mask():
    ours = make(8, 2)
    x = rand(3, 6, 8)
    mask = torch.tril(torch.ones(6, 6, dtype=torch.bool))

    trace = ours(x, mask=mask)
    # nn.MultiheadAttention uses the opposite convention: True = NOT allowed.
    ref_out, ref_weights = reference_from(ours)(x, x, x, attn_mask=~mask, average_attn_weights=False)

    assert torch.allclose(trace.output, ref_out, atol=1e-10)
    assert torch.allclose(trace.weights, ref_weights, atol=1e-10)


def test_matches_pytorch_reference_with_padding_mask():
    ours = make(8, 2)
    x = rand(2, 5, 8)
    is_real_token = torch.tensor([[True, True, True, True, False], [True, True, False, False, False]])

    trace = ours(x, mask=is_real_token[:, None, None, :])  # (B, 1, 1, L)
    ref_out, ref_weights = reference_from(ours)(
        x, x, x, key_padding_mask=~is_real_token, average_attn_weights=False
    )

    assert torch.allclose(trace.output, ref_out, atol=1e-10)
    assert torch.allclose(trace.weights, ref_weights, atol=1e-10)


# --------------------------------------------------------------------------
# Structure of the computation
# --------------------------------------------------------------------------


def test_trace_shapes():
    trace = make(8, 2)(rand(3, 6, 8))

    assert trace.shapes() == {
        "x": (3, 6, 8),
        "q_proj": (3, 6, 8),
        "k_proj": (3, 6, 8),
        "v_proj": (3, 6, 8),
        "heads.query": (3, 2, 6, 4),
        "heads.key": (3, 2, 6, 4),
        "heads.value": (3, 2, 6, 4),
        "heads.raw_scores": (3, 2, 6, 6),
        "heads.scaled_scores": (3, 2, 6, 6),
        "heads.masked_scores": (3, 2, 6, 6),
        "heads.weights": (3, 2, 6, 6),
        "heads.output": (3, 2, 6, 4),
        "concat": (3, 6, 8),
        "output": (3, 6, 8),
    }
    assert trace.num_heads == 2 and trace.d_head == 4


def test_unbatched_input():
    ours = make(8, 2)
    x = rand(6, 8)

    trace = ours(x)

    assert trace.weights.shape == (2, 6, 6)
    assert trace.output.shape == (6, 8)
    assert torch.allclose(trace.output, ours(x.unsqueeze(0)).output[0], atol=1e-12)


def test_each_head_is_scaled_by_sqrt_d_head_not_d_model():
    trace = make(8, 2)(rand(3, 6, 8))
    assert trace.heads.scale == pytest.approx(math.sqrt(4))


def test_heads_are_independent_attentions_over_their_own_slice():
    ours = make(12, 3)
    x = rand(2, 5, 12)
    trace = ours(x)

    for h in range(3):
        cols = slice(h * 4, (h + 1) * 4)
        single = scaled_dot_product_attention(
            trace.q_proj[..., cols], trace.k_proj[..., cols], trace.v_proj[..., cols]
        )
        assert torch.allclose(trace.weights[:, h], single.weights, atol=1e-12)
        assert torch.allclose(trace.concat[..., cols], single.output, atol=1e-12)


def test_every_head_produces_a_probability_distribution():
    weights = make(8, 4)(rand(3, 6, 8)).weights

    assert (weights >= 0).all()
    assert torch.allclose(weights.sum(dim=-1), torch.ones(3, 4, 6, dtype=torch.float64))


def test_different_heads_learn_different_patterns_at_init():
    weights = make(8, 2)(rand(1, 6, 8)).weights
    assert not torch.allclose(weights[:, 0], weights[:, 1])


def test_output_is_concat_through_output_projection():
    ours = make(8, 2)
    trace = ours(rand(3, 6, 8))
    assert torch.allclose(trace.output, trace.concat @ ours.w_o.weight.T + ours.w_o.bias, atol=1e-12)


def test_permuting_tokens_permutes_outputs():
    # Self-attention has no built-in notion of order: shuffling the input
    # tokens shuffles the outputs the same way. This is why Transformers
    # need positional encodings.
    ours = make(8, 2)
    x = rand(1, 6, 8)
    perm = torch.randperm(6)

    assert torch.allclose(ours(x[:, perm]).output, ours(x).output[:, perm], atol=1e-10)


def test_parameter_count():
    # Four d_model x d_model matrices, each with a d_model bias.
    assert sum(p.numel() for p in make(8, 2).parameters()) == 4 * (8 * 8 + 8)
    assert sum(p.numel() for p in make(8, 2, bias=False).parameters()) == 4 * 8 * 8


def test_gradients_reach_every_parameter():
    ours = make(8, 2)
    ours(rand(3, 6, 8)).output.sum().backward()

    for name, p in ours.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        # w_q/w_k biases can legitimately get ~0 gradient, weights should not.
        if name.endswith("weight"):
            assert p.grad.abs().sum() > 0, name


# --------------------------------------------------------------------------
# Masking
# --------------------------------------------------------------------------


def test_causal_mask_blocks_the_future_in_every_head():
    ours = make(8, 2)
    x = rand(2, 6, 8)
    mask = torch.tril(torch.ones(6, 6, dtype=torch.bool))
    before = ours(x, mask=mask)

    assert (before.weights[..., ~mask] == 0).all()

    changed = x.clone()
    changed[:, 5] += 5.0  # edit the last token only
    after = ours(changed, mask=mask)

    assert torch.allclose(before.output[:, :5], after.output[:, :5], atol=1e-12)
    assert not torch.allclose(before.output[:, 5], after.output[:, 5])


def test_per_batch_mask_gets_a_head_axis():
    ours = make(8, 2)
    x = rand(2, 4, 8)
    mask = torch.ones(2, 4, 4, dtype=torch.bool)
    mask[0, :, 3] = False  # only batch entry 0 hides its last token

    weights = ours(x, mask=mask).weights  # (B, H, L, L)

    assert (weights[0, :, :, 3] == 0).all()
    assert (weights[1, :, :, 3] > 0).all()


def test_per_head_mask():
    ours = make(8, 2)
    mask = torch.ones(1, 2, 4, 4, dtype=torch.bool)
    mask[0, 1] = torch.eye(4, dtype=torch.bool)  # head 1 may only look at itself

    weights = ours(rand(1, 4, 8), mask=mask).weights

    assert torch.equal(weights[0, 1], torch.eye(4, dtype=torch.float64))
    assert not torch.equal(weights[0, 0], torch.eye(4, dtype=torch.float64))


# --------------------------------------------------------------------------
# Invalid inputs
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "d_model, num_heads, message",
    [
        (8, 3, "divisible"),
        (0, 1, "d_model must be a positive integer"),
        (8, 0, "num_heads must be a positive integer"),
        (8, -2, "num_heads must be a positive integer"),
        (8.0, 2, "d_model must be a positive integer"),
        (8, True, "num_heads must be a positive integer"),
    ],
)
def test_invalid_configuration_is_rejected(d_model, num_heads, message):
    with pytest.raises(AttentionInputError, match=message):
        MultiHeadSelfAttention(d_model, num_heads)


@pytest.mark.parametrize(
    "x, message",
    [
        ([[1.0] * 8], "torch.Tensor"),
        (torch.ones(2, 6, 8, dtype=torch.long), "floating-point"),
        (rand(8), r"\(L, d_model\) or \(B, L, d_model\)"),
        (rand(2, 2, 6, 8), r"\(L, d_model\) or \(B, L, d_model\)"),
        (rand(2, 6, 7), "must equal d_model"),
        (rand(2, 0, 8), "empty dimension"),
        (torch.randn(2, 6, 8), "dtype"),  # float32 input, float64 layer
        (torch.full((2, 6, 8), float("nan"), dtype=torch.float64), "NaN or infinite"),
    ],
)
def test_invalid_inputs_are_rejected(x, message):
    with pytest.raises(AttentionInputError, match=message):
        make(8, 2)(x)


@pytest.mark.parametrize(
    "mask, message",
    [
        (torch.ones(6, 6), "boolean"),
        (torch.ones(5, 5, dtype=torch.bool), "not broadcastable"),
        (torch.ones(3, 6, 6, dtype=torch.bool), "not broadcastable"),  # batch of 3 vs 2
        (torch.ones(2, 3, 6, 6, dtype=torch.bool), "not broadcastable"),  # 3 heads vs 2
    ],
)
def test_invalid_masks_are_rejected(mask, message):
    with pytest.raises(AttentionInputError, match=message):
        make(8, 2)(rand(2, 6, 8), mask=mask)
