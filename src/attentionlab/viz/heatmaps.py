"""Interactive heatmaps for matrices, attention weights and masks.

Colour is chosen by the job the numbers do:

* sequential (one hue, light -> dark) for attention weights, which are
  magnitudes in [0, 1];
* diverging (blue <-> red around a neutral grey zero) for signed values such
  as Q, K, V and the raw scores, so the sign is visible at a glance;
* two flat colours plus a tick/cross for masks, so allowed/blocked is never
  carried by colour alone.

Matrices are drawn the way they are written: row 0 at the top, column 0 on the
left. For attention, rows are queries and columns are keys.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots

from attentionlab.core.attention import AttentionTrace

MINUS_INF = "−∞"  # "−∞", shown in cells that a mask has blocked
_FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
# Above this many cells the numbers inside them become unreadable clutter.
_MAX_CELLS_WITH_TEXT = 144
# A row of small multiples can show about this many column labels before they collide.
_MAX_GRID_COLUMN_LABELS = 32


class VisualizationInputError(ValueError):
    """Raised when data handed to a plotting function cannot be drawn."""


@dataclass(frozen=True)
class _Theme:
    surface: str
    ink: str
    muted: str
    sequential: list[list[Any]]  # near zero recedes toward the surface
    diverging: list[list[Any]]  # negative pole, neutral midpoint, positive pole
    allowed: str
    blocked: str


_LIGHT = _Theme(
    surface="#fcfcfb",
    ink="#0b0b0b",
    muted="#52514e",
    sequential=[[0.0, "#cde2fb"], [0.25, "#86b6ef"], [0.5, "#3987e5"], [0.75, "#1c5cab"], [1.0, "#0d366b"]],
    diverging=[[0.0, "#1c5cab"], [0.5, "#f0efec"], [1.0, "#b3302f"]],
    allowed="#3987e5",
    blocked="#e1e0d9",
)
_DARK = _Theme(
    surface="#1a1a19",
    ink="#f0efec",
    muted="#c3c2b7",
    sequential=[[0.0, "#0d366b"], [0.25, "#1c5cab"], [0.5, "#3987e5"], [0.75, "#86b6ef"], [1.0, "#cde2fb"]],
    diverging=[[0.0, "#6da7ec"], [0.5, "#383835"], [1.0, "#e66767"]],
    allowed="#3987e5",
    blocked="#383835",
)


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def matrix_heatmap(
    matrix: Any,
    *,
    title: str = "",
    row_labels: Sequence[str] | None = None,
    col_labels: Sequence[str] | None = None,
    row_title: str = "",
    col_title: str = "",
    value_name: str = "value",
    show_values: bool | None = None,
    scale: str = "diverging",
    dark: bool = False,
) -> go.Figure:
    """Heatmap of any real-valued 2-D matrix.

    Entries equal to -inf (positions removed by a mask) are drawn as empty
    cells labelled "−∞".

    Args:
        matrix:      2-D tensor or nested sequence.
        scale:       "diverging" (default) centres the colours on zero, for
                     signed values. "sequential" runs from 0 to the maximum,
                     for non-negative magnitudes.
        row_labels:  one label per row (defaults to 0, 1, 2, ...).
        col_labels:  one label per column (defaults to 0, 1, 2, ...).
        value_name:  what a cell holds, used in the hover text.
        show_values: print the number in each cell. Default: only when the
                     matrix is small enough to stay readable.
    """
    theme = _DARK if dark else _LIGHT
    z = _to_matrix(matrix, "matrix", allow_neg_inf=True)
    rows, cols = _labels(row_labels, len(z), "row_labels"), _labels(col_labels, len(z[0]), "col_labels")

    finite = [v for row in z for v in row if v is not None]
    limit = max((abs(v) for v in finite), default=0.0) or 1.0
    if scale == "diverging":
        # Symmetric limits put zero exactly on the neutral midpoint colour.
        colours = dict(colorscale=theme.diverging, zmin=-limit, zmax=limit)
    elif scale == "sequential":
        if any(v < 0 for v in finite):
            raise VisualizationInputError("A sequential scale needs non-negative values.")
        colours = dict(colorscale=theme.sequential, zmin=0.0, zmax=limit)
    else:
        raise VisualizationInputError(f"scale must be 'diverging' or 'sequential', got {scale!r}.")

    fig = go.Figure(
        _heatmap(
            z, rows, cols,
            value_name=value_name, row_title=row_title, col_title=col_title,
            show_values=show_values, colorbar=_colorbar(theme), **colours,
        )
    )
    _style(fig, theme, title)
    _style_axes(fig, theme, rows, cols, row_title, col_title)
    return fig


def attention_heatmap(
    weights: Any,
    tokens: Sequence[str] | None = None,
    *,
    key_tokens: Sequence[str] | None = None,
    title: str = "Attention weights",
    show_values: bool | None = None,
    dark: bool = False,
) -> go.Figure:
    """Heatmap of one (L_q, L_k) attention-weight matrix on a fixed 0..1 scale.

    Row i shows how query token i spreads its attention over the key tokens.
    The scale is fixed, not fitted to the data, so two heatmaps can be
    compared directly.

    Args:
        tokens:     labels for the query rows (and the key columns, unless
                    ``key_tokens`` is given).
        key_tokens: labels for the key columns when they differ from the queries.
    """
    theme = _DARK if dark else _LIGHT
    z = _to_weights(weights, "weights")
    rows = _labels(tokens, len(z), "tokens")
    cols = _labels(key_tokens if key_tokens is not None else tokens, len(z[0]), "key_tokens")

    fig = go.Figure(
        _heatmap(
            z, rows, cols,
            value_name="weight", row_title="query", col_title="key",
            show_values=show_values,
            colorscale=theme.sequential, zmin=0.0, zmax=1.0,
            colorbar=_colorbar(theme),
        )
    )
    _style(fig, theme, title)
    _style_axes(fig, theme, rows, cols, "Query (the token that is looking)", "Key (the token being looked at)")
    return fig


def attention_heads_grid(
    weights: Any,
    tokens: Sequence[str] | None = None,
    *,
    cols: int = 4,
    title: str = "Attention weights per head",
    head_names: Sequence[str] | None = None,
    dark: bool = False,
) -> go.Figure:
    """Small multiples: one attention heatmap per head, all on the same 0..1 scale.

    Args:
        weights:    (H, L_q, L_k) tensor of attention weights.
        cols:       maximum number of heatmaps per row.
        head_names: one title per head (defaults to "Head 0", "Head 1", ...).
    """
    theme = _DARK if dark else _LIGHT
    if isinstance(cols, bool) or not isinstance(cols, int) or cols <= 0:
        raise VisualizationInputError(f"cols must be a positive integer, got {cols!r}.")
    if not isinstance(weights, torch.Tensor):
        weights = _as_tensor(weights, "weights")
    if weights.dim() != 3 or 0 in weights.shape:
        raise VisualizationInputError(
            f"weights must have shape (heads, queries, keys), got {tuple(weights.shape)}."
        )

    num_heads = weights.shape[0]
    names = _labels(head_names, num_heads, "head_names") if head_names is not None else [
        f"Head {h}" for h in range(num_heads)
    ]
    n_cols = min(cols, num_heads)
    n_rows = math.ceil(num_heads / n_cols)

    fig = make_subplots(
        rows=n_rows, cols=n_cols, subplot_titles=names,
        horizontal_spacing=0.08 / max(n_cols - 1, 1) + 0.04,
        vertical_spacing=0.25 / n_rows,
    )
    row_lab = _labels(tokens, weights.shape[1], "tokens")
    col_lab = _labels(tokens, weights.shape[2], "tokens")
    # Numbers only fit when there are few heads and few tokens.
    show = num_heads * weights.shape[1] * weights.shape[2] <= _MAX_CELLS_WITH_TEXT

    for h in range(num_heads):
        z = _to_weights(weights[h], f"weights[{h}]")
        r, c = divmod(h, n_cols)
        fig.add_trace(
            _heatmap(
                z, row_lab, col_lab,
                value_name="weight", row_title="query", col_title="key",
                show_values=show, hover_prefix=f"{names[h]}<br>",
                coloraxis="coloraxis",  # one shared colour scale for every head
            ),
            row=r + 1, col=c + 1,
        )

    fig.update_layout(
        coloraxis=dict(colorscale=theme.sequential, cmin=0.0, cmax=1.0, colorbar=_colorbar(theme)),
        height=110 + 300 * n_rows,
    )
    _style(fig, theme, title)
    _style_axes(fig, theme, row_lab, col_lab, "", "")
    if n_cols * len(col_lab) > _MAX_GRID_COLUMN_LABELS:
        # Too many labels to fit under narrow panels. For self-attention the
        # columns follow the same token order as the rows, and hover names the key.
        fig.update_xaxes(showticklabels=False)
    fig.update_annotations(font=dict(size=13, color=theme.ink))
    return fig


def mask_heatmap(
    mask: Any,
    tokens: Sequence[str] | None = None,
    *,
    key_tokens: Sequence[str] | None = None,
    title: str = "Attention mask",
    dark: bool = False,
) -> go.Figure:
    """Draw a boolean (L_q, L_k) mask: a tick where attention is allowed, a cross where blocked."""
    theme = _DARK if dark else _LIGHT
    if not isinstance(mask, torch.Tensor):
        mask = _as_tensor(mask, "mask")
    if mask.dtype != torch.bool:
        raise VisualizationInputError(f"mask must be boolean, got dtype {mask.dtype}.")
    if mask.dim() != 2 or 0 in mask.shape:
        raise VisualizationInputError(
            f"mask must be a non-empty 2-D (queries, keys) tensor, got shape {tuple(mask.shape)}."
        )

    allowed = mask.tolist()
    rows = _labels(tokens, len(allowed), "tokens")
    cols = _labels(key_tokens if key_tokens is not None else tokens, len(allowed[0]), "key_tokens")

    fig = go.Figure(
        go.Heatmap(
            z=[[int(v) for v in row] for row in allowed],
            x=list(range(len(cols))), y=list(range(len(rows))),
            text=[["✓" if v else "✕" for v in row] for row in allowed],
            texttemplate="%{text}",
            hovertext=[
                [
                    f"query <b>{rows[i]}</b> → key <b>{cols[j]}</b><br>"
                    + ("allowed" if v else "blocked")
                    for j, v in enumerate(row)
                ]
                for i, row in enumerate(allowed)
            ],
            hoverinfo="text",
            colorscale=[[0.0, theme.blocked], [1.0, theme.allowed]],
            zmin=0, zmax=1, showscale=False, xgap=2, ygap=2,
        )
    )
    _style(fig, theme, title)
    _style_axes(fig, theme, rows, cols, "Query", "Key")
    return fig


def trace_figures(
    trace: AttentionTrace,
    tokens: Sequence[str] | None = None,
    *,
    dark: bool = False,
) -> dict[str, go.Figure]:
    """One figure per step of a scaled dot-product attention pass, in order.

    The trace must describe a single sequence (2-D tensors). Use
    ``trace.select(...)`` first to pick one batch entry or one head.

    Returns a dict with the keys ``query, key, value, raw_scores,
    scaled_scores, masked_scores, weights, output``.
    """
    if not isinstance(trace, AttentionTrace):
        raise VisualizationInputError(f"trace must be an AttentionTrace, got {type(trace).__name__}.")
    if trace.query.dim() != 2:
        raise VisualizationInputError(
            f"trace_figures needs an unbatched trace, but query has shape {tuple(trace.query.shape)}. "
            "Pick one sequence first, e.g. trace.select(0)."
        )

    d_k, d_v = trace.query.shape[-1], trace.value.shape[-1]
    k_dims = [f"d{j}" for j in range(d_k)]
    v_dims = [f"d{j}" for j in range(d_v)]

    def features(matrix, name, title, dims):
        return matrix_heatmap(
            matrix, title=title, row_labels=tokens, col_labels=dims,
            row_title="token", col_title="dim", value_name=name, dark=dark,
        )

    def scores(matrix, title):
        return matrix_heatmap(
            matrix, title=title, row_labels=tokens, col_labels=tokens,
            row_title="query", col_title="key", value_name="score", dark=dark,
        )

    return {
        "query": features(trace.query, "Q", "Q: queries", k_dims),
        "key": features(trace.key, "K", "K: keys", k_dims),
        "value": features(trace.value, "V", "V: values", v_dims),
        "raw_scores": scores(trace.raw_scores, "Q Kᵀ: raw scores"),
        "scaled_scores": scores(trace.scaled_scores, f"Q Kᵀ / √d_k  (√{d_k} = {trace.scale:.3f})"),
        "masked_scores": scores(trace.masked_scores, "Scores after masking"),
        "weights": attention_heatmap(trace.weights, tokens, title="softmax: attention weights", dark=dark),
        "output": features(trace.output, "output", "Output = weights · V", v_dims),
    }


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _as_tensor(data: Any, name: str) -> torch.Tensor:
    try:
        return torch.as_tensor(data)
    except Exception as exc:  # ragged lists, strings, unsupported objects
        raise VisualizationInputError(f"{name} could not be converted to a tensor: {exc}") from exc


def _to_matrix(data: Any, name: str, *, allow_neg_inf: bool) -> list[list[float | None]]:
    """Validate a 2-D real matrix and return nested lists, with -inf as None."""
    t = data if isinstance(data, torch.Tensor) else _as_tensor(data, name)
    if t.is_complex() or t.dtype == torch.bool:
        raise VisualizationInputError(f"{name} must be real-valued numbers, got dtype {t.dtype}.")
    if t.dim() != 2 or 0 in t.shape:
        raise VisualizationInputError(f"{name} must be a non-empty 2-D matrix, got shape {tuple(t.shape)}.")

    t = t.detach().to("cpu", torch.float64)
    blocked = torch.isneginf(t)
    if torch.isnan(t).any() or torch.isposinf(t).any() or (blocked.any() and not allow_neg_inf):
        raise VisualizationInputError(f"{name} contains NaN or infinite values that cannot be drawn.")

    # Plotly leaves a cell empty for None; -inf itself is not valid JSON.
    return [[None if b else v for v, b in zip(row, mask)] for row, mask in zip(t.tolist(), blocked.tolist())]


def _to_weights(data: Any, name: str) -> list[list[float | None]]:
    z = _to_matrix(data, name, allow_neg_inf=False)
    if any(v < -1e-6 or v > 1 + 1e-6 for row in z for v in row):
        raise VisualizationInputError(f"{name} must lie in [0, 1]; these are not attention weights.")
    return z


def _labels(labels: Sequence[str] | None, n: int, name: str) -> list[str]:
    if labels is None:
        return [str(i) for i in range(n)]
    if isinstance(labels, str):
        raise VisualizationInputError(f"{name} must be a sequence of labels, not a single string.")
    labels = [str(label) for label in labels]
    if len(labels) != n:
        raise VisualizationInputError(f"{name} has {len(labels)} entries but the axis has {n}.")
    return labels


def _heatmap(
    z: list[list[float | None]],
    rows: list[str],
    cols: list[str],
    *,
    value_name: str,
    row_title: str,
    col_title: str,
    show_values: bool | None,
    hover_prefix: str = "",
    **style: Any,
) -> go.Heatmap:
    if show_values is None:
        show_values = len(z) * len(z[0]) <= _MAX_CELLS_WITH_TEXT

    def fmt(v: float | None) -> str:
        return MINUS_INF if v is None else f"{v:.2f}"

    def hover(i: int, j: int, v: float | None) -> str:
        where = f"{row_title or 'row'} <b>{rows[i]}</b> → {col_title or 'col'} <b>{cols[j]}</b>"
        value = f"blocked by mask ({MINUS_INF})" if v is None else f"{v:.4f}"
        return f"{hover_prefix}{where}<br>{value_name}: {value}"

    return go.Heatmap(
        z=z,
        # Positions, not label strings: repeated tokens ("the ... the") would
        # otherwise be merged into a single row/column by Plotly.
        x=list(range(len(cols))), y=list(range(len(rows))),
        text=[[fmt(v) for v in row] for row in z],
        texttemplate="%{text}" if show_values else None,
        hovertext=[[hover(i, j, v) for j, v in enumerate(row)] for i, row in enumerate(z)],
        hoverinfo="text",
        xgap=2, ygap=2,  # thin surface-coloured gap so neighbouring cells stay distinct
        **style,
    )


def _colorbar(theme: _Theme) -> dict[str, Any]:
    return dict(thickness=12, outlinewidth=0, tickfont=dict(color=theme.muted, size=11))


def _style(fig: go.Figure, theme: _Theme, title: str) -> None:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=theme.ink), x=0, xanchor="left", pad=dict(l=4)),
        font=dict(family=_FONT, color=theme.ink, size=12),
        paper_bgcolor=theme.surface,
        plot_bgcolor=theme.surface,
        margin=dict(l=70, r=30, t=70 if title else 30, b=60),
        hoverlabel=dict(font=dict(family=_FONT)),
    )


def _style_axes(
    fig: go.Figure, theme: _Theme, rows: list[str], cols: list[str], row_title: str, col_title: str
) -> None:
    tick = dict(color=theme.muted, size=11)
    common = dict(showgrid=False, zeroline=False, showline=False, ticks="", tickfont=tick, title_font=tick)
    fig.update_xaxes(
        tickmode="array", tickvals=list(range(len(cols))), ticktext=cols,
        title_text=col_title, constrain="domain", **common,
    )
    fig.update_yaxes(
        tickmode="array", tickvals=list(range(len(rows))), ticktext=rows,
        title_text=row_title, autorange="reversed",  # row 0 at the top, like a written matrix
        constrain="domain", **common,
    )
