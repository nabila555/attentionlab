"""AttentionLab: interactive self-attention, step by step.

Run from the project root:

    streamlit run app/streamlit_app.py

This file only handles navigation. Each page lives in ``app/views`` and is a
thin layer of widgets over ``attentionlab.core`` (math), ``attentionlab.viz``
(figures) and ``attentionlab.explain`` (text).
"""

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
# Make `views` and the `attentionlab` package importable without installing.
for path in (APP_DIR, APP_DIR.parent / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from views import bert, masking, multi_head, scaled_dot_product  # noqa: E402

PAGES = {
    "Scaled dot-product attention": scaled_dot_product.render,
    "Multi-head attention": multi_head.render,
    "Masking": masking.render,
    "Pretrained BERT (optional)": bert.render,
}

st.set_page_config(page_title="AttentionLab", page_icon=":material/grid_on:", layout="wide")

with st.sidebar:
    st.title("AttentionLab")
    st.caption("Transformer self-attention, one operation at a time.")
    page = st.radio("Lesson", list(PAGES), key="page")
    st.divider()

PAGES[page]()
