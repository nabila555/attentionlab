"""Tests for the from-scratch scaled dot-product attention."""

import math

import pytest
import torch
import torch.nn.functional as F

from attentionlab.core import (
    AttentionInputError,
    scaled_dot_product_attention,
    stable_softmax,
)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def rand(*shape, dtype=torch.float64):
    # float64 by default so comparisons can use tight tolerances.
    return torch.randn(*shape, dtype=dtype)


# --------------------------------------------------------------------------
# Numerical correctness
# --------------------------------------------------------------------------


def test_hand_computed_example():
    # Q = K = I (2x2), so Q K^T = I and the scaled scores are I / sqrt(2).
    q = k = torch.eye(2, dtype=torch.float64)
    v = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)

    trace = scaled_dot_product_attention(q, k, v)

    a = math.exp(1 / math.sqrt(2)) / (math.exp(1 / math.sqrt(2)) + 1)  # weight on the matching key
    expected_weights = torch.tensor([[a, 1 - a], [1 - a, a]], dtype=torch.float64)
    expected_output = torch.tensor(
        [[a * 1 + (1 - a) * 3, a * 2 + (1 - a) * 4], [(1 - a) * 1 + a * 3, (1 - a) * 2 + a * 4]],
        dtype=torch.float64,
    )

    assert torch.equal(trace.raw_scores, torch.eye(2, dtype=torch.float64))
    assert trace.scale == pytest.approx(math.sqrt(2))
    assert torch.allclose(trace.weights, expected_weights, atol=1e-12)
    assert torch.allclose(trace.output, expected_output, atol=1e-12)


def test_intermediate_steps_are_consistent():
    q, k, v = rand(5, 8), rand(7, 8), rand(7, 3)
    trace = scaled_dot_product_attention(q, k, v)

    assert torch.allclose(trace.raw_scores, q @ k.T)
    assert trace.scale == pytest.approx(math.sqrt(8))
    assert torch.allclose(trace.scaled_scores, trace.raw_scores / math.sqrt(8))
    assert torch.equal(trace.masked_scores, trace.scaled_scores)  # no mask given
    assert torch.allclose(trace.output, trace.weights @ v)


def test_weights_are_a_probability_distribution():
    trace = scaled_dot_product_attention(rand(4, 6, 8), rand(4, 9, 8), rand(4, 9, 5))

    assert (trace.weights >= 0).all()
    assert torch.allclose(trace.weights.sum(dim=-1), torch.ones(4, 6, dtype=torch.float64))


def test_identical_keys_give_uniform_attention():
    # Every key scores the same, so the output is the plain mean of the values.
    q, v = rand(3, 4), rand(5, 2)
    k = rand(1, 4).expand(5, 4)

    trace = scaled_dot_product_attention(q, k, v)

    assert torch.allclose(trace.weights, torch.full((3, 5), 0.2, dtype=torch.float64))
    assert torch.allclose(trace.output, v.mean(dim=0).expand(3, 2))


@pytest.mark.parametrize("shape", [(6, 8), (2, 6, 8), (2, 3, 6, 8)])
def test_matches_pytorch_reference(shape):
    q, k, v = rand(*shape), rand(*shape), rand(*shape)

    ours = scaled_dot_product_attention(q, k, v).output
    reference = F.scaled_dot_product_attention(q, k, v)

    assert torch.allclose(ours, reference, atol=1e-10)


def test_matches_pytorch_reference_with_mask():
    q, k, v = rand(2, 6, 8), rand(2, 6, 8), rand(2, 6, 8)
    mask = torch.tril(torch.ones(6, 6, dtype=torch.bool))  # causal

    ours = scaled_dot_product_attention(q, k, v, mask=mask).output
    reference = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    assert torch.allclose(ours, reference, atol=1e-10)


def test_stable_softmax_matches_torch():
    x = rand(4, 7) * 10
    assert torch.allclose(stable_softmax(x), torch.softmax(x, dim=-1), atol=1e-12)
    assert torch.allclose(stable_softmax(x, dim=0), torch.softmax(x, dim=0), atol=1e-12)


def test_stable_softmax_does_not_overflow():
    # A naive exp(1000) is inf; the max-subtraction trick avoids that.
    x = torch.tensor([[1000.0, 1000.0, -1000.0]])
    out = stable_softmax(x)

    assert torch.isfinite(out).all()
    assert torch.allclose(out, torch.tensor([[0.5, 0.5, 0.0]]))


# --------------------------------------------------------------------------
# Shapes and dtypes
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "q_shape, k_shape, v_shape, scores_shape, out_shape",
    [
        ((5, 8), (7, 8), (7, 3), (5, 7), (5, 3)),  # unbatched, L_q != L_k, d_v != d_k
        ((2, 5, 8), (2, 7, 8), (2, 7, 3), (2, 5, 7), (2, 5, 3)),  # batched
        ((2, 4, 5, 8), (2, 4, 7, 8), (2, 4, 7, 3), (2, 4, 5, 7), (2, 4, 5, 3)),  # batch + heads
        ((2, 5, 8), (7, 8), (7, 3), (2, 5, 7), (2, 5, 3)),  # keys/values broadcast over batch
        ((1, 1), (1, 1), (1, 1), (1, 1), (1, 1)),  # smallest possible input
    ],
)
def test_shapes(q_shape, k_shape, v_shape, scores_shape, out_shape):
    trace = scaled_dot_product_attention(rand(*q_shape), rand(*k_shape), rand(*v_shape))

    assert trace.raw_scores.shape == scores_shape
    assert trace.scaled_scores.shape == scores_shape
    assert trace.weights.shape == scores_shape
    assert trace.output.shape == out_shape
    assert trace.shapes()["output"] == out_shape


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dtype_is_preserved(dtype):
    trace = scaled_dot_product_attention(rand(3, 4, dtype=dtype), rand(3, 4, dtype=dtype), rand(3, 4, dtype=dtype))
    assert trace.weights.dtype == dtype
    assert trace.output.dtype == dtype


def test_gradients_flow_to_all_inputs():
    q, k, v = (rand(3, 4).requires_grad_() for _ in range(3))
    scaled_dot_product_attention(q, k, v).output.sum().backward()

    for t in (q, k, v):
        assert t.grad is not None and torch.isfinite(t.grad).all()


# --------------------------------------------------------------------------
# Masking
# --------------------------------------------------------------------------


def test_masked_positions_get_exactly_zero_weight():
    mask = torch.tensor(
        [[True, False, True, True], [True, True, False, False], [False, False, False, True]]
    )
    trace = scaled_dot_product_attention(rand(3, 8), rand(4, 8), rand(4, 2), mask=mask)

    assert (trace.weights[~mask] == 0).all()
    assert (trace.masked_scores[~mask] == float("-inf")).all()
    assert torch.equal(trace.masked_scores[mask], trace.scaled_scores[mask])
    assert torch.allclose(trace.weights.sum(dim=-1), torch.ones(3, dtype=torch.float64))


def test_causal_mask_blocks_information_from_the_future():
    x = rand(5, 8)
    mask = torch.tril(torch.ones(5, 5, dtype=torch.bool))
    before = scaled_dot_product_attention(x, x, x, mask=mask).output

    # Change only the last token's key and value; the queries stay the same.
    k, v = x.clone(), x.clone()
    k[4] += 10.0
    v[4] -= 10.0
    after = scaled_dot_product_attention(x, k, v, mask=mask).output

    assert torch.equal(before[:4], after[:4])  # earlier positions cannot see token 4
    assert not torch.allclose(before[4], after[4])


def test_mask_broadcasts_over_batch_and_queries():
    # Padding-style mask: one True/False per key, shared by every query.
    q, k, v = rand(2, 3, 8), rand(2, 4, 8), rand(2, 4, 2)
    mask = torch.tensor([[True, True, True, False], [True, True, False, False]]).unsqueeze(1)  # (2, 1, 4)

    trace = scaled_dot_product_attention(q, k, v, mask=mask)

    assert (trace.weights[0, :, 3] == 0).all()
    assert (trace.weights[1, :, 2:] == 0).all()


def test_fully_masked_row_gives_zeros_not_nan():
    mask = torch.tensor([[True, True, True], [False, False, False]])
    trace = scaled_dot_product_attention(rand(2, 4), rand(3, 4), rand(3, 4), mask=mask)

    assert torch.isfinite(trace.weights).all() and torch.isfinite(trace.output).all()
    assert (trace.weights[1] == 0).all()
    assert (trace.output[1] == 0).all()
    assert trace.weights[0].sum() == pytest.approx(1.0)


def test_all_true_mask_equals_no_mask():
    q, k, v = rand(3, 4), rand(5, 4), rand(5, 2)
    masked = scaled_dot_product_attention(q, k, v, mask=torch.ones(3, 5, dtype=torch.bool))
    assert torch.equal(masked.output, scaled_dot_product_attention(q, k, v).output)


# --------------------------------------------------------------------------
# Invalid inputs
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "q, k, v, message",
    [
        ([[1.0]], rand(1, 1), rand(1, 1), "torch.Tensor"),
        (torch.ones(2, 4, dtype=torch.long), rand(2, 4), rand(2, 4), "floating-point"),
        (rand(4), rand(2, 4), rand(2, 4), "at least 2 dimensions"),
        (rand(0, 4), rand(2, 4), rand(2, 4), "empty dimension"),
        (rand(2, 4), rand(2, 5), rand(2, 4), "d_k"),
        (rand(2, 4), rand(3, 4), rand(2, 4), "one value per key"),
        (rand(2, 4, dtype=torch.float32), rand(2, 4), rand(2, 4), "share a dtype"),
        (rand(2, 3, 4), rand(5, 3, 4), rand(5, 3, 4), "not broadcastable"),
        (torch.full((2, 4), float("nan"), dtype=torch.float64), rand(2, 4), rand(2, 4), "NaN or infinite"),
        (rand(2, 4), rand(2, 4), torch.full((2, 4), float("inf"), dtype=torch.float64), "NaN or infinite"),
    ],
)
def test_invalid_inputs_are_rejected(q, k, v, message):
    with pytest.raises(AttentionInputError, match=message):
        scaled_dot_product_attention(q, k, v)


@pytest.mark.parametrize(
    "mask, message",
    [
        (torch.ones(3, 5), "boolean"),
        ([[True] * 5] * 3, "torch.Tensor"),
        (torch.ones(3, 4, dtype=torch.bool), "not broadcastable"),
        (torch.ones(2, 3, 5, dtype=torch.bool), "larger than"),
    ],
)
def test_invalid_masks_are_rejected(mask, message):
    with pytest.raises(AttentionInputError, match=message):
        scaled_dot_product_attention(rand(3, 4), rand(5, 4), rand(5, 2), mask=mask)


def test_input_error_is_a_value_error():
    assert issubclass(AttentionInputError, ValueError)
