"""See how causal and padding masks change attention weights.

Run from the project root:

    python examples/03_masks.py
"""

import sys
from pathlib import Path

import torch

# Allow running without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from attentionlab.core import (  # noqa: E402
    attention_mask_from_padding,
    causal_mask,
    combine_masks,
    padding_mask_from_ids,
    scaled_dot_product_attention,
)

torch.set_printoptions(precision=2, sci_mode=False)
torch.manual_seed(0)

PAD = 0
tokens = ["the", "cat", "sat", "[PAD]"]
token_ids = torch.tensor([[11, 12, 13, PAD]])  # (B=1, L=4)
x = torch.randn(1, 4, 8)  # stand-in embeddings

causal = causal_mask(4)  # (4, 4)
padding = attention_mask_from_padding(padding_mask_from_ids(token_ids, PAD), head_axis=False)  # (1, 1, 4)


def show(mask: torch.Tensor) -> str:
    grid = mask.expand(1, 4, 4)[0]
    return "\n".join("    " + " ".join("T" if v else "." for v in row) for row in grid.tolist())


print(f"Tokens: {tokens}   (rows = queries, columns = keys)\n")
for title, mask in [
    ("No mask", None),
    ("Causal mask", causal),
    ("Padding mask", padding),
    ("Causal AND padding", combine_masks(causal, padding)),
]:
    print(f"=== {title} ===")
    if mask is not None:
        print(f"  mask {tuple(mask.shape)}:\n{show(mask)}")
    weights = scaled_dot_product_attention(x, x, x, mask=mask).weights[0]
    print(f"  attention weights:\n{weights}\n")
