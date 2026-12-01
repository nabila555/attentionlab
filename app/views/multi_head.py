"""Page 2: multi-head self-attention and its individual heads."""

from __future__ import annotations

import streamlit as st
import torch

from attentionlab.core import AttentionInputError, MultiHeadSelfAttention
from attentionlab.explain import explain_multihead
from attentionlab.inputs import random_embeddings, valid_head_counts
from attentionlab.viz import attention_heads_grid, attention_heatmap, matrix_heatmap

from views import common


def render() -> None:
    # ---- Controls -------------------------------------------------------
    tokens = common.sentence_input()
    d_model = st.sidebar.select_slider(
        "Embedding size (d_model)", [4, 6, 8, 12, 16, 24, 32], value=8, key="d_model"
    )
    head_options = valid_head_counts(d_model)
    num_heads = st.sidebar.select_slider(
        "Number of heads",
        head_options,
        value=2 if 2 in head_options else head_options[0],
        # Tie the key to d_model: a head count valid for 8 may not divide 12.
        key=f"num_heads_{d_model}",
        help="Must divide d_model, so that every head gets the same number of features.",
    )
    seed = common.seed_input()
    mask, labels = common.mask_inputs(tokens)
    dark = common.is_dark()

    # ---- Math -----------------------------------------------------------
    x = random_embeddings(len(tokens), d_model, seed)
    try:
        torch.manual_seed(seed)  # fixes the random projection matrices W_q, W_k, W_v, W_o
        layer = MultiHeadSelfAttention(d_model, num_heads)
        with torch.no_grad():
            trace = layer(x, mask=mask)
    except AttentionInputError as error:
        common.stop_with(error)

    # ---- Page -----------------------------------------------------------
    st.title("Multi-head attention")
    st.markdown(
        "One attention pattern gives each token a single way of looking at the sentence. Multi-head "
        "attention runs several smaller attentions side by side, each in its own slice of the features, "
        "then combines their results."
    )
    st.latex(
        r"\text{MultiHead}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\, W_o, \qquad "
        r"\text{head}_i = \text{Attention}(X W_q^{(i)},\; X W_k^{(i)},\; X W_v^{(i)})"
    )

    a, b, c = st.columns(3)
    a.metric("d_model", d_model)
    b.metric("Heads", num_heads)
    c.metric("Features per head (d_head)", trace.d_head)

    st.info(
        "The projection matrices here are random, not trained, so the patterns below are arbitrary. "
        "They show the mechanics. Trained heads look far more structured.",
        icon=":material/info:",
    )

    st.subheader("What happens to the tensor")
    st.table(explain_multihead(trace))

    st.subheader("Every head at a glance")
    st.markdown("Each panel is one head's attention weights. Rows are queries, columns are keys.")
    common.show(attention_heads_grid(trace.weights, labels, cols=min(num_heads, 4), dark=dark))

    st.subheader("Inspect one head")
    head = st.selectbox("Head", range(num_heads), format_func=lambda h: f"Head {h}", key=f"head_{num_heads}")
    one = trace.heads.select(head)
    n = len(tokens)
    left, right = st.columns(2)
    with left:
        common.show(
            matrix_heatmap(
                one.masked_scores, title=f"Head {head}: scores / √{trace.d_head}",
                row_labels=labels, col_labels=labels, row_title="query", col_title="key",
                value_name="score", dark=dark,
            ),
            rows=n,
        )
    with right:
        common.show(attention_heatmap(one.weights, labels, title=f"Head {head}: attention weights", dark=dark), rows=n)

    st.subheader("Combining the heads")
    st.markdown(
        f"The {num_heads} head outputs, each {trace.d_head} wide, are placed side by side to form a "
        f"{d_model}-wide vector per token. The output projection W_o then mixes them."
    )
    dims = [f"d{j}" for j in range(d_model)]
    left, right = st.columns(2)
    with left:
        common.show(
            matrix_heatmap(
                trace.concat, title="Concatenated head outputs", row_labels=labels, col_labels=dims,
                row_title="token", col_title="dim", value_name="value", show_values=d_model <= 8, dark=dark,
            ),
            rows=n,
        )
    with right:
        common.show(
            matrix_heatmap(
                trace.output, title="Final output (after W_o)", row_labels=labels, col_labels=dims,
                row_title="token", col_title="dim", value_name="value", show_values=d_model <= 8, dark=dark,
            ),
            rows=n,
        )
