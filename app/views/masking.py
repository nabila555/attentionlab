"""Page 3: what causal and padding masks do to attention."""

from __future__ import annotations

import streamlit as st

from attentionlab.core import scaled_dot_product_attention
from attentionlab.inputs import random_embeddings
from attentionlab.viz import attention_heatmap, mask_heatmap

from views import common


def render() -> None:
    tokens = common.sentence_input()
    seed = common.seed_input()
    mask, labels = common.mask_inputs(tokens)
    dark = common.is_dark()
    n = len(tokens)

    x = random_embeddings(n, 8, seed)
    unmasked = scaled_dot_product_attention(x, x, x)
    masked = scaled_dot_product_attention(x, x, x, mask=mask)

    st.title("Masking")
    st.markdown(
        "A mask decides which keys each query is allowed to look at. It is applied to the scores "
        "just before softmax: a blocked score becomes −∞, which softmax turns into a weight of "
        "exactly zero."
    )
    left, right = st.columns(2)
    left.markdown(
        "**Causal mask.** Token *i* may only see tokens 0 to *i*. Text generators such as GPT need "
        "this: while learning to predict the next word, the model must not be able to read it."
    )
    right.markdown(
        "**Padding mask.** Sentences in a batch are padded with `[PAD]` to the same length. The "
        "padding means nothing, so no token is allowed to read from it."
    )

    if mask is None:
        st.info("Switch on a mask in the sidebar to see its effect.", icon=":material/arrow_back:")
        common.show(attention_heatmap(unmasked.weights, labels, title="Attention weights, no mask", dark=dark), rows=n)
        return

    blocked = int((~mask).sum())
    st.metric("Blocked query–key pairs", f"{blocked} of {n * n}")

    st.subheader("The mask")
    st.markdown("A tick means the query in that row may attend to the key in that column.")
    common.show(mask_heatmap(mask, labels, title="", dark=dark), rows=n)

    st.subheader("Before and after")
    st.markdown(
        "Blocked cells drop to zero, and the weights that remain in each row grow so the row still "
        "sums to 1."
    )
    left, right = st.columns(2)
    with left:
        common.show(attention_heatmap(unmasked.weights, labels, title="Without the mask", dark=dark), rows=n)
    with right:
        common.show(attention_heatmap(masked.weights, labels, title="With the mask", dark=dark), rows=n)
