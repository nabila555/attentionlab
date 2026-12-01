"""Tests for the step-by-step explanations."""

import pytest
import torch

from attentionlab.core import (
    AttentionInputError,
    MultiHeadSelfAttention,
    causal_mask,
    scaled_dot_product_attention,
)
from attentionlab.explain import dot_product_latex, explain_attention, explain_multihead


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def make_trace(mask=None):
    return scaled_dot_product_attention(torch.randn(3, 4), torch.randn(5, 4), torch.randn(5, 2), mask=mask)


def test_steps_come_in_calculation_order_and_are_complete():
    steps = explain_attention(make_trace())

    assert [s.key for s in steps] == [
        "inputs", "raw_scores", "scaled_scores", "masked_scores", "weights", "output",
    ]
    for number, step in enumerate(steps, start=1):
        assert step.title.startswith(f"{number}. ")
        assert step.formula and step.text and step.shape


def test_shapes_use_the_real_dimensions():
    steps = {s.key: s for s in explain_attention(make_trace())}  # L_q=3, L_k=5, d_k=4, d_v=2

    assert steps["inputs"].shape == "Q (3 × 4)   K (5 × 4)   V (5 × 2)"
    assert steps["raw_scores"].shape == "(3 × 4) · (4 × 5) → (3 × 5)"
    assert steps["output"].shape == "(3 × 5) · (5 × 2) → (3 × 2)"


def test_scaling_step_states_the_actual_square_root():
    step = explain_attention(make_trace())[2]

    assert r"\sqrt{4}" in step.formula and "2.000" in step.formula
    assert "d_k = 4" in step.text


def test_mask_step_reports_how_many_pairs_are_blocked():
    x = torch.randn(4, 4)
    no_mask = explain_attention(scaled_dot_product_attention(x, x, x))[3]
    causal = explain_attention(scaled_dot_product_attention(x, x, x, mask=causal_mask(4)))[3]

    assert "No mask is active" in no_mask.text
    assert "**6** of the 16" in causal.text  # the strict upper triangle of a 4 x 4


def test_mask_step_counts_a_broadcast_mask_correctly():
    x = torch.randn(3, 4)
    padding = torch.tensor([[True, True, False]])  # (1, 3): one column blocked for all 3 queries
    step = explain_attention(scaled_dot_product_attention(x, x, x, mask=padding))[3]

    assert "**3** of the 9" in step.text


def test_explain_attention_rejects_batched_traces():
    x = torch.randn(2, 3, 4)
    with pytest.raises(AttentionInputError, match=r"select\(0\)"):
        explain_attention(scaled_dot_product_attention(x, x, x))


def test_dot_product_latex_writes_out_every_term_and_the_right_total():
    q = torch.tensor([[1.0, 2.0], [0.5, -1.0]])
    k = torch.tensor([[3.0, 4.0], [1.0, 1.0]])
    trace = scaled_dot_product_attention(q, k, k)

    assert dot_product_latex(trace, 1, 0) == r"q_{1} \cdot k_{0} = (0.50)(3.00) + (-1.00)(4.00) = -2.50"


def test_dot_product_latex_abbreviates_long_vectors():
    x = torch.randn(2, 16)
    latex = dot_product_latex(scaled_dot_product_attention(x, x, x), 0, 1, max_terms=4)

    assert latex.count(")(") == 4 and r"\cdots" in latex


@pytest.mark.parametrize("i, j", [(3, 0), (0, 5), (-1, 0), (0.0, 0)])
def test_dot_product_latex_rejects_bad_indices(i, j):
    with pytest.raises(AttentionInputError, match="outside"):
        dot_product_latex(make_trace(), i, j)


def test_explain_multihead_lists_every_stage_with_its_shape():
    trace = MultiHeadSelfAttention(8, 2)(torch.randn(5, 8))
    rows = explain_multihead(trace)

    assert [r["Shape"] for r in rows] == [
        "(5, 8)", "(5, 8)", "(2, 5, 4)", "(2, 5, 5)", "(2, 5, 5)", "(2, 5, 4)", "(5, 8)", "(5, 8)",
    ]
    assert all(set(r) == {"Step", "Shape", "What happens"} for r in rows)
    assert "√4" in rows[3]["What happens"]  # scaled by sqrt(d_head)
