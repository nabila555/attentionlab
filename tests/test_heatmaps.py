"""Tests for the Plotly heatmap builders.

These check the figures' data and layout (what gets drawn where), not pixels.
"""

import json

import pytest
import torch

pytest.importorskip("plotly")

import plotly.graph_objects as go  # noqa: E402

from attentionlab.core import (  # noqa: E402
    MultiHeadSelfAttention,
    causal_mask,
    scaled_dot_product_attention,
)
from attentionlab.viz import (  # noqa: E402
    VisualizationInputError,
    attention_heads_grid,
    attention_heatmap,
    mask_heatmap,
    matrix_heatmap,
    trace_figures,
)
from attentionlab.viz.heatmaps import MINUS_INF  # noqa: E402

TOKENS = ["the", "cat", "sat"]


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def uniform_weights(n=3):
    return torch.full((n, n), 1.0 / n)


# --------------------------------------------------------------------------
# matrix_heatmap
# --------------------------------------------------------------------------


def test_matrix_heatmap_draws_the_values_it_was_given():
    m = torch.tensor([[1.0, -2.0], [0.5, 0.0], [3.0, -1.0]])
    fig = matrix_heatmap(m, title="Q", row_labels=TOKENS, col_labels=["d0", "d1"])

    assert len(fig.data) == 1 and isinstance(fig.data[0], go.Heatmap)
    assert [list(row) for row in fig.data[0].z] == m.tolist()
    assert fig.layout.title.text == "Q"
    assert list(fig.layout.yaxis.ticktext) == TOKENS
    assert list(fig.layout.xaxis.ticktext) == ["d0", "d1"]


def test_matrix_heatmap_puts_row_zero_at_the_top():
    fig = matrix_heatmap(torch.randn(3, 3))
    assert fig.layout.yaxis.autorange == "reversed"


def test_matrix_heatmap_colour_scale_is_symmetric_around_zero():
    fig = matrix_heatmap(torch.tensor([[1.0, -4.0], [2.0, 0.5]]))

    assert fig.data[0].zmin == -4.0 and fig.data[0].zmax == 4.0
    assert len(fig.data[0].colorscale) == 3  # negative pole, neutral midpoint, positive pole


def test_matrix_heatmap_sequential_scale_starts_at_zero():
    heatmap = matrix_heatmap(torch.tensor([[0.5, 2.0], [1.0, 0.0]]), scale="sequential").data[0]

    assert heatmap.zmin == 0.0 and heatmap.zmax == 2.0
    assert len(heatmap.colorscale) == 5  # one hue, light to dark


def test_matrix_heatmap_rejects_bad_scale_choices():
    with pytest.raises(VisualizationInputError, match="non-negative"):
        matrix_heatmap(torch.tensor([[-1.0, 2.0]]), scale="sequential")
    with pytest.raises(VisualizationInputError, match="'diverging' or 'sequential'"):
        matrix_heatmap(torch.tensor([[1.0, 2.0]]), scale="rainbow")


def test_matrix_heatmap_all_zero_matrix_still_has_a_valid_scale():
    fig = matrix_heatmap(torch.zeros(2, 2))
    assert fig.data[0].zmin < 0 < fig.data[0].zmax


def test_matrix_heatmap_shows_minus_infinity_as_an_empty_labelled_cell():
    m = torch.tensor([[1.0, float("-inf")], [2.0, 3.0]])
    heatmap = matrix_heatmap(m, value_name="score").data[0]

    assert heatmap.z[0][1] is None
    assert heatmap.text[0][1] == MINUS_INF
    assert "blocked by mask" in heatmap.hovertext[0][1]
    assert heatmap.zmax == 3.0  # the limit ignores the blocked cell


def test_matrix_heatmap_keeps_repeated_labels_apart():
    # "the" appears twice; category axes would merge the two rows.
    fig = matrix_heatmap(torch.randn(3, 3), row_labels=["the", "cat", "the"], col_labels=["the", "cat", "the"])

    assert list(fig.data[0].y) == [0, 1, 2]
    assert list(fig.layout.yaxis.ticktext) == ["the", "cat", "the"]
    assert len(fig.data[0].z) == 3


def test_matrix_heatmap_hover_names_row_column_and_value():
    m = torch.tensor([[0.25, 0.75]])
    heatmap = matrix_heatmap(
        m, row_labels=["cat"], col_labels=["d0", "d1"], row_title="token", col_title="dim", value_name="Q"
    ).data[0]

    assert heatmap.hovertext[0][1] == "token <b>cat</b> → dim <b>d1</b><br>Q: 0.7500"


def test_cell_text_is_shown_only_for_small_matrices():
    assert matrix_heatmap(torch.randn(4, 4)).data[0].texttemplate == "%{text}"
    assert matrix_heatmap(torch.randn(20, 20)).data[0].texttemplate is None
    assert matrix_heatmap(torch.randn(20, 20), show_values=True).data[0].texttemplate == "%{text}"
    assert matrix_heatmap(torch.randn(4, 4), show_values=False).data[0].texttemplate is None


def test_matrix_heatmap_accepts_nested_lists_and_tensors_with_grad():
    assert matrix_heatmap([[1, 2], [3, 4]]).data[0].z[1][0] == 3.0
    assert matrix_heatmap(torch.randn(2, 2, requires_grad=True)).data[0].z is not None


def test_dark_theme_changes_surface_and_ink():
    light, dark = matrix_heatmap(torch.randn(2, 2)), matrix_heatmap(torch.randn(2, 2), dark=True)

    assert light.layout.paper_bgcolor != dark.layout.paper_bgcolor
    assert light.layout.font.color != dark.layout.font.color


@pytest.mark.parametrize(
    "matrix, kwargs, message",
    [
        (torch.randn(3), {}, "2-D matrix"),
        (torch.randn(2, 3, 3), {}, "2-D matrix"),
        (torch.empty(0, 3), {}, "2-D matrix"),
        (torch.tensor([[float("nan"), 1.0]]), {}, "NaN or infinite"),
        (torch.tensor([[float("inf"), 1.0]]), {}, "NaN or infinite"),
        (torch.ones(2, 2, dtype=torch.bool), {}, "real-valued"),
        ([[1, 2], [3]], {}, "could not be converted"),
        (torch.randn(3, 2), {"row_labels": ["a", "b"]}, "row_labels has 2 entries but the axis has 3"),
        (torch.randn(3, 2), {"col_labels": ["a"]}, "col_labels has 1 entries but the axis has 2"),
        (torch.randn(3, 3), {"row_labels": "abc"}, "not a single string"),
    ],
)
def test_matrix_heatmap_rejects_bad_input(matrix, kwargs, message):
    with pytest.raises(VisualizationInputError, match=message):
        matrix_heatmap(matrix, **kwargs)


# --------------------------------------------------------------------------
# attention_heatmap
# --------------------------------------------------------------------------


def test_attention_heatmap_uses_a_fixed_zero_to_one_scale():
    heatmap = attention_heatmap(uniform_weights(), TOKENS).data[0]

    # Fixed, not fitted: 1/3 must not be stretched to the darkest colour.
    assert heatmap.zmin == 0.0 and heatmap.zmax == 1.0


def test_attention_heatmap_labels_queries_and_keys():
    fig = attention_heatmap(torch.tensor([[0.2, 0.8], [1.0, 0.0], [0.5, 0.5]]), TOKENS, key_tokens=["a", "b"])

    assert list(fig.layout.yaxis.ticktext) == TOKENS
    assert list(fig.layout.xaxis.ticktext) == ["a", "b"]
    assert "Query" in fig.layout.yaxis.title.text and "Key" in fig.layout.xaxis.title.text
    assert fig.data[0].hovertext[0][1] == "query <b>the</b> → key <b>b</b><br>weight: 0.8000"


def test_attention_heatmap_accepts_fully_masked_rows():
    weights = torch.tensor([[1.0, 0.0], [0.0, 0.0]])  # second query had nothing to attend to
    assert list(attention_heatmap(weights).data[0].z[1]) == [0.0, 0.0]


@pytest.mark.parametrize("bad", [[[0.5, 1.5]], [[-0.2, 1.2]], [[float("-inf"), 1.0]]])
def test_attention_heatmap_rejects_values_that_are_not_weights(bad):
    with pytest.raises(VisualizationInputError):
        attention_heatmap(torch.tensor(bad))


def test_attention_heatmap_rejects_wrong_token_count():
    with pytest.raises(VisualizationInputError, match="tokens has 2 entries"):
        attention_heatmap(uniform_weights(), ["a", "b"])


# --------------------------------------------------------------------------
# attention_heads_grid
# --------------------------------------------------------------------------


def test_heads_grid_has_one_heatmap_per_head_on_a_shared_scale():
    weights = MultiHeadSelfAttention(8, 4)(torch.randn(1, 3, 8)).weights[0]  # (4, 3, 3)
    fig = attention_heads_grid(weights, TOKENS, cols=2)

    assert len(fig.data) == 4
    assert all(trace.coloraxis == "coloraxis" for trace in fig.data)
    assert fig.layout.coloraxis.cmin == 0.0 and fig.layout.coloraxis.cmax == 1.0
    assert [a.text for a in fig.layout.annotations] == ["Head 0", "Head 1", "Head 2", "Head 3"]
    for h, trace in enumerate(fig.data):
        assert torch.allclose(torch.tensor(trace.z, dtype=torch.float64), weights[h].detach().double())
        assert trace.hovertext[0][0].startswith(f"Head {h}<br>")


def test_heads_grid_lays_heads_out_in_rows_and_reverses_every_y_axis():
    fig = attention_heads_grid(torch.full((5, 3, 3), 1 / 3), cols=2)

    # 5 heads at 2 per row -> 3 rows; the 5th sits on subplot axes x5/y5.
    assert fig.data[4].xaxis == "x5"
    assert all(getattr(fig.layout, name).autorange == "reversed" for name in ["yaxis", "yaxis3", "yaxis5"])


def test_heads_grid_hides_column_labels_only_when_crowded():
    roomy = attention_heads_grid(torch.full((2, 6, 6), 1 / 6), cols=2)  # 2 panels x 6 labels
    crowded = attention_heads_grid(torch.full((12, 16, 16), 1 / 16), cols=4)  # 4 panels x 16 labels

    assert roomy.layout.xaxis.showticklabels is not False
    assert crowded.layout.xaxis.showticklabels is False
    assert crowded.layout.yaxis.showticklabels is not False  # rows keep their token names
    assert "key <b>3</b>" in crowded.data[0].hovertext[0][3]  # hover still identifies the key


def test_heads_grid_custom_names_and_single_head():
    fig = attention_heads_grid(torch.full((1, 2, 2), 0.5), head_names=["Layer 3, head 7"])

    assert len(fig.data) == 1
    assert fig.layout.annotations[0].text == "Layer 3, head 7"


@pytest.mark.parametrize(
    "weights, kwargs, message",
    [
        (torch.full((3, 3), 1 / 3), {}, r"\(heads, queries, keys\)"),
        (torch.full((1, 2, 3, 3), 1 / 3), {}, r"\(heads, queries, keys\)"),
        (torch.full((2, 3, 3), 1 / 3), {"cols": 0}, "cols must be a positive integer"),
        (torch.full((2, 3, 3), 1 / 3), {"head_names": ["only one"]}, "head_names has 1 entries"),
        (torch.full((2, 3, 3), 2.0), {}, r"must lie in \[0, 1\]"),
    ],
)
def test_heads_grid_rejects_bad_input(weights, kwargs, message):
    with pytest.raises(VisualizationInputError, match=message):
        attention_heads_grid(weights, **kwargs)


# --------------------------------------------------------------------------
# mask_heatmap
# --------------------------------------------------------------------------


def test_mask_heatmap_marks_allowed_and_blocked_with_symbols_not_only_colour():
    heatmap = mask_heatmap(causal_mask(3), TOKENS).data[0]

    assert [list(r) for r in heatmap.z] == [[1, 0, 0], [1, 1, 0], [1, 1, 1]]
    assert heatmap.text[0][0] == "✓" and heatmap.text[0][1] == "✕"
    assert heatmap.hovertext[0][1].endswith("blocked")
    assert heatmap.hovertext[1][0].endswith("allowed")
    assert heatmap.showscale is False


@pytest.mark.parametrize(
    "mask, message",
    [
        (torch.ones(3, 3), "must be boolean"),
        (torch.ones(3, dtype=torch.bool), "2-D"),
        (torch.ones(1, 1, 3, 3, dtype=torch.bool), "2-D"),
    ],
)
def test_mask_heatmap_rejects_bad_input(mask, message):
    with pytest.raises(VisualizationInputError, match=message):
        mask_heatmap(mask)


# --------------------------------------------------------------------------
# trace_figures
# --------------------------------------------------------------------------


def test_trace_figures_cover_every_step_in_order():
    x = torch.randn(3, 4)
    trace = scaled_dot_product_attention(x, x, x, mask=causal_mask(3))
    figures = trace_figures(trace, TOKENS)

    assert list(figures) == [
        "query", "key", "value", "raw_scores", "scaled_scores", "masked_scores", "weights", "output",
    ]
    assert all(isinstance(fig, go.Figure) for fig in figures.values())
    # Features: tokens x dimensions. Scores: tokens x tokens.
    assert list(figures["query"].layout.xaxis.ticktext) == ["d0", "d1", "d2", "d3"]
    assert list(figures["raw_scores"].layout.xaxis.ticktext) == TOKENS
    # The masked step shows the blocked upper triangle; the weights are on 0..1.
    assert figures["masked_scores"].data[0].text[0][2] == MINUS_INF
    assert figures["weights"].data[0].zmax == 1.0
    assert "2.000" in figures["scaled_scores"].layout.title.text  # sqrt(4)


def test_trace_figures_work_on_a_selected_head():
    trace = MultiHeadSelfAttention(8, 2)(torch.randn(1, 3, 8))
    figures = trace_figures(trace.heads.select(0, 1), TOKENS)

    assert len(figures["query"].data[0].z[0]) == 4  # d_head


def test_trace_figures_reject_batched_traces_and_wrong_types():
    x = torch.randn(2, 3, 4)
    with pytest.raises(VisualizationInputError, match=r"select\(0\)"):
        trace_figures(scaled_dot_product_attention(x, x, x))
    with pytest.raises(VisualizationInputError, match="AttentionTrace"):
        trace_figures(torch.randn(3, 3))


# --------------------------------------------------------------------------
# Serialisation
# --------------------------------------------------------------------------


def test_figures_serialise_to_valid_json():
    # Browsers reject NaN/Infinity in JSON, so blocked cells must travel as null.
    x = torch.randn(3, 4)
    trace = scaled_dot_product_attention(x, x, x, mask=causal_mask(3))

    for fig in trace_figures(trace, TOKENS).values():
        payload = fig.to_json()
        assert "Infinity" not in payload and "NaN" not in payload
        json.loads(payload)
