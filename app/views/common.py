"""Widgets and helpers shared by every page."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from torch import Tensor

from attentionlab.core import AttentionInputError
from attentionlab.inputs import (
    MAX_TOKENS,
    build_mask,
    display_tokens,
    matrix_from_rows,
    parse_tokens,
    random_embeddings,
)

DEFAULT_SENTENCE = "the cat sat on the mat"


def is_dark() -> bool:
    """True when the viewer's Streamlit theme is dark, so figures can match it."""
    try:
        return st.context.theme.type == "dark"
    except Exception:  # older Streamlit, or no browser session (tests)
        return False


def show(fig: go.Figure, rows: int | None = None) -> None:
    """Draw a figure at a height that suits its number of rows, on the page's own background."""
    if rows is not None:
        fig.update_layout(height=max(260, 130 + 40 * rows))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    # theme=None keeps the colour scales chosen in attentionlab.viz.
    st.plotly_chart(fig, theme=None, width="stretch")


def stop_with(error: AttentionInputError) -> None:
    """Show an input problem to the user and stop rendering this run."""
    st.error(str(error), icon=":material/error:")
    st.stop()


def sentence_input() -> list[str]:
    """Sidebar text box for the sentence. Returns its tokens."""
    text = st.sidebar.text_input(
        "Sentence",
        value=DEFAULT_SENTENCE,
        key="sentence",
        help=f"Split on spaces into at most {MAX_TOKENS} tokens. The words only label the rows and "
        "columns; the vectors come from the seed or from your own numbers.",
    )
    try:
        return parse_tokens(text)
    except AttentionInputError as error:
        stop_with(error)


def seed_input() -> int:
    return int(
        st.sidebar.number_input(
            "Random seed", min_value=0, max_value=9999, value=0, step=1, key="seed",
            help="The same seed always produces the same numbers.",
        )
    )


def mask_inputs(tokens: list[str]) -> tuple[Tensor | None, list[str]]:
    """Sidebar mask switches. Returns the (L, L) mask (or None) and the token labels to plot."""
    st.sidebar.subheader("Mask")
    causal = st.sidebar.checkbox(
        "Causal mask", key="causal", help="A token may only attend to itself and to earlier tokens."
    )
    num_real = None
    if len(tokens) > 1:
        padded = st.sidebar.checkbox(
            "Padding mask", key="padded", help="Treat the last tokens as [PAD] and hide them from every query."
        )
        if padded:
            num_real = st.sidebar.slider(
                "Real tokens (the rest are padding)", 1, len(tokens), max(1, len(tokens) - 2),
                # Keyed by length so a shorter sentence cannot inherit an out-of-range value.
                key=f"num_real_{len(tokens)}",
            )
    try:
        mask = build_mask(len(tokens), causal=causal, num_real=num_real)
    except AttentionInputError as error:
        stop_with(error)
    return mask, display_tokens(tokens, num_real)


def matrix_editor(name: str, tokens: list[str], dim: int, seed: int, editable: bool) -> Tensor:
    """A token-by-dimension matrix: seeded random values, optionally editable by hand."""
    start = random_embeddings(len(tokens), dim, seed)
    if not editable:
        return start

    table = pd.DataFrame(
        start.tolist(),
        # Prefix the position so repeated words still give unique row names.
        index=[f"{i}: {token}" for i, token in enumerate(tokens)],
        columns=[f"d{j}" for j in range(dim)],
    )
    edited = st.data_editor(
        table,
        # A new key whenever the shape or seed changes resets the table to fresh values.
        key=f"edit_{name}_{len(tokens)}_{dim}_{seed}",
        width="stretch",
    )
    try:
        return matrix_from_rows(edited.to_numpy().tolist(), len(tokens), dim, name)
    except AttentionInputError as error:
        stop_with(error)
