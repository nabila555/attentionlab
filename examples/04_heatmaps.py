"""Render the interactive heatmaps to a standalone HTML page.

Run from the project root (needs plotly):

    python examples/04_heatmaps.py

Then open examples/output/heatmaps.html in a browser.
"""

import sys
from pathlib import Path

import torch

# Allow running without installing the package.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from attentionlab.core import MultiHeadSelfAttention, causal_mask, scaled_dot_product_attention  # noqa: E402
from attentionlab.viz import attention_heads_grid, mask_heatmap, trace_figures  # noqa: E402

torch.manual_seed(0)
tokens = ["the", "cat", "sat", "on", "the", "mat"]
x = torch.randn(len(tokens), 8)
mask = causal_mask(len(tokens))

# Every step of single-head attention, with a causal mask.
figures = {"mask": mask_heatmap(mask, tokens, title="Causal mask")}
figures.update(trace_figures(scaled_dot_product_attention(x, x, x, mask=mask), tokens))

# Four heads side by side (randomly initialised, so the patterns are arbitrary).
with torch.no_grad():
    weights = MultiHeadSelfAttention(d_model=8, num_heads=4)(x).weights
figures["heads"] = attention_heads_grid(weights, tokens, cols=2)

out = ROOT / "examples" / "output" / "heatmaps.html"
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", encoding="utf-8") as f:
    f.write("<!doctype html><meta charset='utf-8'><title>AttentionLab heatmaps</title>")
    f.write("<body style='margin:24px auto;max-width:760px;background:#f9f9f7'>")
    for i, fig in enumerate(figures.values()):
        # Embed plotly.js once, with the first figure, so the page works offline.
        f.write(fig.to_html(full_html=False, include_plotlyjs=(i == 0)))
    f.write("</body>")

print(f"Wrote {len(figures)} figures to {out}")
