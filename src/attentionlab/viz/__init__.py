"""Visualization layer: Plotly figures built from the core's results.

Nothing in here computes attention. Every function takes finished tensors (or
a trace object from ``attentionlab.core``) and returns a ``plotly`` figure.
"""

from attentionlab.viz.heatmaps import (
    VisualizationInputError,
    attention_heads_grid,
    attention_heatmap,
    mask_heatmap,
    matrix_heatmap,
    trace_figures,
)

__all__ = [
    "VisualizationInputError",
    "attention_heads_grid",
    "attention_heatmap",
    "mask_heatmap",
    "matrix_heatmap",
    "trace_figures",
]
