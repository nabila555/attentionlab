"""Page 4: attention weights from a real pretrained BERT model (optional)."""

from __future__ import annotations

import math
import os
from pathlib import Path

import streamlit as st

from attentionlab import pretrained
from attentionlab.core import AttentionInputError
from attentionlab.viz import attention_heads_grid, attention_heatmap, matrix_heatmap

from views import common

DEFAULT_SENTENCE = "The animal didn't cross the street because it was too tired."
# Optional: point this at a directory saved with save_pretrained() to use a local model.
LOCAL_MODEL_ENV = "ATTENTIONLAB_LOCAL_MODEL"


@st.cache_resource(show_spinner="Loading the model...")
def _load(name: str, allow_download: bool):
    return pretrained.load_model(name, allow_download=allow_download)


@st.cache_data(show_spinner="Running the model...")
def _run(name: str, text: str, allow_download: bool) -> pretrained.PretrainedAttention:
    tokenizer, model = _load(name, allow_download)
    return pretrained.extract_attention(tokenizer, model, text)


def _model_choices() -> dict[str, str]:
    """Model id or path -> label shown in the selector."""
    choices = {}
    local = os.environ.get(LOCAL_MODEL_ENV, "")
    if local and Path(local).is_dir():
        choices[local] = f"Local model ({Path(local).name})"
    choices.update({name: f"{label}, {size}" for name, (label, size) in pretrained.MODELS.items()})
    return choices


def render() -> None:
    st.title("Inside a pretrained BERT")
    st.markdown(
        "The earlier lessons used random numbers. This one loads a real, trained Transformer and "
        "shows the attention weights it actually produces: the same softmax(QKᵀ/√d_k), "
        "now with learned projection matrices."
    )

    # ---- Optional dependency -------------------------------------------
    if not pretrained.transformers_available():
        st.info(
            "This lesson is optional and needs the `transformers` package, which is not installed. "
            "Everything else in AttentionLab works without it.",
            icon=":material/extension:",
        )
        st.code("pip install transformers", language="bash")
        return

    # ---- Model choice and download consent -----------------------------
    choices = _model_choices()
    names = list(choices)
    # Start on a model that is already on disk, so the lesson opens without a
    # prompt: a local directory if one was given, otherwise the largest cached
    # model. If nothing is on disk, start on the first (smallest) one.
    on_disk = [n for n in names if pretrained.is_model_cached(n)]
    builtin_on_disk = [n for n in on_disk if n in pretrained.MODELS]
    if on_disk and on_disk[0] not in pretrained.MODELS:
        default = 0  # the local model is listed first
    else:
        default = names.index(builtin_on_disk[-1]) if builtin_on_disk else 0
    name = st.sidebar.selectbox("Model", names, index=default, format_func=choices.get, key="bert_model")
    cached = name in on_disk
    consent_key = f"download_ok_{name}"

    if not cached and not st.session_state.get(consent_key):
        size = pretrained.MODELS.get(name, ("", "an unknown size"))[1]
        st.warning(
            f"**{name}** is not on this computer yet. Loading it downloads {size} from the Hugging Face "
            "Hub, once. Nothing is downloaded until you press the button.",
            icon=":material/download:",
        )
        if st.button("Download and load the model", type="primary", key="bert_download"):
            st.session_state[consent_key] = True
            st.rerun()
        return

    # ---- Sentence -------------------------------------------------------
    text = st.sidebar.text_area(
        "Sentence", value=DEFAULT_SENTENCE, key="bert_sentence",
        help=f"BERT splits words into word pieces. At most {pretrained.MAX_TOKENS} tokens.",
    )
    try:
        result = _run(name, text, allow_download=not cached)
    except AttentionInputError as error:
        common.stop_with(error)
    except pretrained.PretrainedModelError as error:
        st.session_state.pop(consent_key, None)
        st.error(str(error), icon=":material/error:")
        return

    tokens, n = result.tokens, len(result.tokens)
    dark = common.is_dark()
    a, b, c = st.columns(3)
    a.metric("Layers", result.num_layers)
    b.metric("Heads per layer", result.num_heads)
    c.metric("Tokens", n)
    st.caption(
        "Tokens: " + " · ".join(tokens) + ". BERT adds [CLS] at the start and [SEP] at the end, and "
        "splits rare words into pieces marked with ##."
    )

    # ---- Overview -------------------------------------------------------
    st.subheader("How focused is each head?")
    st.markdown(
        "Each cell is one head. The number is the average entropy of its attention rows: near 0 means "
        f"every token looks at a single other token, and {math.log(n):.2f} (= ln {n}) would mean attention "
        "spread evenly over all tokens. Pale cells are sharp, specialised heads."
    )
    common.show(
        matrix_heatmap(
            pretrained.attention_entropy(result.attentions),
            row_labels=[f"layer {i}" for i in range(result.num_layers)],
            col_labels=[f"head {h}" for h in range(result.num_heads)],
            row_title="layer", col_title="head", value_name="entropy", scale="sequential", dark=dark,
        ),
        rows=result.num_layers,
    )

    # ---- One layer ------------------------------------------------------
    st.subheader("All heads of one layer")
    layer = 0
    if result.num_layers > 1:
        layer = st.slider("Layer", 0, result.num_layers - 1, 0, key=f"bert_layer_{name}")
    st.markdown(
        "Rows are the token doing the looking, columns the token being looked at. Common patterns: a "
        "diagonal (attend to yourself), an off-diagonal (the previous or next token), and vertical "
        "stripes on [CLS] or [SEP], which heads often use as a resting place."
    )
    common.show(
        attention_heads_grid(result.attentions[layer], tokens, cols=min(result.num_heads, 4), dark=dark)
    )

    # ---- One head -------------------------------------------------------
    st.subheader("One head up close")
    head = st.selectbox(
        "Head", range(result.num_heads), format_func=lambda h: f"Head {h}", key=f"bert_head_{name}"
    )
    common.show(
        attention_heatmap(
            result.attentions[layer, head], tokens, title=f"Layer {layer}, head {head}", dark=dark
        ),
        rows=n,
    )

    # ---- Verification ---------------------------------------------------
    with st.expander("Check: does the from-scratch code reproduce BERT?"):
        st.markdown(
            "This takes BERT's learned W_q and W_k for the selected layer and the vectors that entered "
            "it, then recomputes the attention weights with AttentionLab's own "
            "`scaled_dot_product_attention` from the first lesson."
        )
        try:
            _, model = _load(name, not cached)
            ours = pretrained.recompute_attention(model, result, layer)
            gap = float((ours - result.attentions[layer]).abs().max())
            st.metric("Largest difference in any weight", f"{gap:.1e}")
            if gap < 1e-4:
                st.success("They match, up to floating-point rounding.", icon=":material/check_circle:")
            else:
                st.warning("The two results differ more than rounding would explain.")
        except pretrained.PretrainedModelError as error:
            st.info(str(error))
