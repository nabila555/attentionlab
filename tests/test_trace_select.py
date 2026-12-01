"""Tests for AttentionTrace.select, which slices a trace down for plotting."""

import pytest
import torch

from attentionlab.core import (
    AttentionInputError,
    MultiHeadSelfAttention,
    causal_mask,
    scaled_dot_product_attention,
)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def test_select_batch_entry_matches_running_it_alone():
    q, k, v = torch.randn(3, 5, 8), torch.randn(3, 6, 8), torch.randn(3, 6, 2)
    batched = scaled_dot_product_attention(q, k, v)
    alone = scaled_dot_product_attention(q[1], k[1], v[1])

    picked = batched.select(1)

    assert picked.shapes() == alone.shapes()
    assert torch.allclose(picked.weights, alone.weights, atol=1e-6)
    assert torch.allclose(picked.output, alone.output, atol=1e-6)
    assert picked.scale == batched.scale


def test_select_head_from_multihead_trace():
    trace = MultiHeadSelfAttention(8, 2)(torch.randn(3, 5, 8), mask=causal_mask(5))
    head = trace.heads.select(2, 1)  # batch entry 2, head 1

    assert head.query.shape == (5, 4)
    assert head.weights.shape == (5, 5)
    assert torch.equal(head.weights, trace.weights[2, 1])
    # The (L, L) mask was broadcast over batch and heads; select returns it 2-D.
    assert torch.equal(head.mask, causal_mask(5))


def test_select_expands_broadcast_inputs():
    # Keys and values have no batch dimension here.
    trace = scaled_dot_product_attention(torch.randn(2, 3, 4), torch.randn(5, 4), torch.randn(5, 4))
    picked = trace.select(1)

    assert picked.key.shape == (5, 4) and picked.value.shape == (5, 4)
    assert torch.equal(picked.key, trace.key)


def test_select_with_no_index_keeps_everything():
    trace = scaled_dot_product_attention(torch.randn(2, 3, 4), torch.randn(2, 3, 4), torch.randn(2, 3, 4))
    assert trace.select().shapes() == trace.shapes()


def test_select_partial_index_keeps_remaining_dimensions():
    trace = MultiHeadSelfAttention(8, 2)(torch.randn(3, 5, 8))
    assert trace.heads.select(0).weights.shape == (2, 5, 5)


@pytest.mark.parametrize(
    "index, message",
    [((0, 0), "only has 1 leading"), ((2,), "out of range"), ((-3,), "out of range"), ((1.0,), "out of range")],
)
def test_select_rejects_bad_indices(index, message):
    trace = scaled_dot_product_attention(torch.randn(2, 3, 4), torch.randn(2, 3, 4), torch.randn(2, 3, 4))
    with pytest.raises(AttentionInputError, match=message):
        trace.select(*index)
