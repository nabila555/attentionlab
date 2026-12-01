"""Walk through scaled dot-product attention on a tiny example.

Run from the project root:

    python examples/01_scaled_dot_product.py
"""

import sys
from pathlib import Path

import torch

# Allow running without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from attentionlab.core import scaled_dot_product_attention  # noqa: E402

torch.set_printoptions(precision=3, sci_mode=False)

# Three tokens, d_k = 4. In self-attention Q, K and V all come from the same tokens.
x = torch.tensor(
    [
        [1.0, 0.0, 1.0, 0.0],
        [0.0, 2.0, 0.0, 2.0],
        [1.0, 1.0, 1.0, 1.0],
    ]
)
causal_mask = torch.tril(torch.ones(3, 3, dtype=torch.bool))

for title, mask in [("No mask", None), ("Causal mask", causal_mask)]:
    trace = scaled_dot_product_attention(x, x, x, mask=mask)
    print(f"=== {title} ===")
    print(f"1. Q K^T                      {tuple(trace.raw_scores.shape)}\n{trace.raw_scores}")
    print(f"2. / sqrt(d_k) = / {trace.scale:.3f}\n{trace.scaled_scores}")
    print(f"3. after mask\n{trace.masked_scores}")
    print(f"4. softmax -> weights (rows sum to 1)\n{trace.weights}")
    print(f"5. weights @ V -> output      {tuple(trace.output.shape)}\n{trace.output}\n")
