"""Page 1: scaled dot-product attention, one step at a time."""

from __future__ import annotations

import streamlit as st

from attentionlab.core import AttentionInputError, scaled_dot_product_attention
from attentionlab.explain import Step, dot_product_latex, explain_attention
from attentionlab.viz import mask_heatmap, trace_figures

from views import common


def _header(step: Step) -> None:
    st.subheader(step.title)
    st.latex(step.formula)
    st.markdown(step.text)
    st.caption(f"Dimensions: {step.shape}")


def render() -> None:
    # ---- Controls -------------------------------------------------------
    tokens = common.sentence_input()
    d_k = st.sidebar.slider(
        "Vector size (d_k)", 1, 16, 4, key="d_k", help="Number of features in each query, key and value."
    )
    seed = common.seed_input()
    mode = st.sidebar.radio(
        "Inputs",
        ["Self-attention (Q = K = V)", "Separate Q, K and V"],
        key="qkv_mode",
        help="In self-attention the same token vectors are used as queries, keys and values.",
    )
    editable = st.sidebar.toggle("Edit the numbers by hand", key="editable")
    mask, labels = common.mask_inputs(tokens)
    dark = common.is_dark()

    # ---- Intro ----------------------------------------------------------
    st.title("Scaled dot-product attention")
    st.markdown(
        "Attention lets every token rebuild itself as a weighted average of all the tokens in the "
        "sentence. The whole operation is one line of maths. This page computes it in six small steps "
        "and shows the tensor after each one."
    )
    st.latex(r"\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d_k}}\right) V")

    # ---- Inputs ---------------------------------------------------------
    if editable:
        st.info("Change any cell below and every later step updates.", icon=":material/edit:")
    if mode.startswith("Self"):
        if editable:
            st.markdown("**X** (used as Q, K and V)")
        q = k = v = common.matrix_editor("X", tokens, d_k, seed, editable)
    else:
        # Different seeds so the three matrices are not accidentally identical.
        if editable:
            matrices = []
            for offset, (name, column) in enumerate(zip("QKV", st.columns(3))):
                with column:
                    st.markdown(f"**{name}**")
                    matrices.append(common.matrix_editor(name, tokens, d_k, seed + offset, True))
            q, k, v = matrices
        else:
            q, k, v = (common.matrix_editor(name, tokens, d_k, seed + i, False) for i, name in enumerate("QKV"))

    # ---- Math -----------------------------------------------------------
    try:
        trace = scaled_dot_product_attention(q, k, v, mask=mask)
    except AttentionInputError as error:
        common.stop_with(error)

    figures = trace_figures(trace, labels, dark=dark)
    steps = {step.key: step for step in explain_attention(trace)}
    n = len(tokens)

    # ---- Step 1: inputs -------------------------------------------------
    _header(steps["inputs"])
    for tab, key in zip(st.tabs(["Q: queries", "K: keys", "V: values"]), ["query", "key", "value"]):
        with tab:
            common.show(figures[key], rows=n)

    # ---- Steps 2 and 3: scores -----------------------------------------
    _header(steps["raw_scores"])
    common.show(figures["raw_scores"], rows=n)
    with st.expander("Check one score by hand"):
        left, right = st.columns(2)
        i = left.selectbox("Query (row)", range(n), format_func=lambda idx: f"{idx}: {labels[idx]}", key=f"check_i_{n}")
        j = right.selectbox("Key (column)", range(n), format_func=lambda idx: f"{idx}: {labels[idx]}", key=f"check_j_{n}")
        st.latex(dot_product_latex(trace, i, j))
        st.caption("Multiply the two vectors feature by feature, then add the products.")

    _header(steps["scaled_scores"])
    common.show(figures["scaled_scores"], rows=n)

    # ---- Step 4: mask ---------------------------------------------------
    _header(steps["masked_scores"])
    if trace.mask is None:
        common.show(figures["masked_scores"], rows=n)
    else:
        left, right = st.columns(2)
        with left:
            common.show(mask_heatmap(trace.mask, labels, title="The mask", dark=dark), rows=n)
        with right:
            common.show(figures["masked_scores"], rows=n)

    # ---- Steps 5 and 6: weights and output -----------------------------
    _header(steps["weights"])
    common.show(figures["weights"], rows=n)

    _header(steps["output"])
    common.show(figures["output"], rows=n)

    with st.expander("All tensor shapes"):
        st.table({"Tensor": list(trace.shapes()), "Shape": [str(s) for s in trace.shapes().values()]})
