"""Walk through multi-head self-attention on a tiny example.

Run from the project root:

    python examples/02_multihead.py
"""

import sys
from pathlib import Path

import torch

# Allow running without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from attentionlab.core import MultiHeadSelfAttention  # noqa: E402

torch.set_printoptions(precision=3, sci_mode=False)
torch.manual_seed(0)  # the projection matrices are random; fix them for reproducibility

tokens = ["the", "cat", "sat", "down"]
x = torch.randn(1, len(tokens), 8)  # (B=1, L=4, d_model=8)

attention = MultiHeadSelfAttention(d_model=8, num_heads=2)
with torch.no_grad():
    trace = attention(x)

print("Tensor shapes, in order of computation:")
for name, shape in trace.shapes().items():
    print(f"  {name:<22} {shape}")

print(f"\nEach head works in d_head = {trace.d_head} dimensions and is scaled by sqrt({trace.d_head}).")
for h in range(trace.num_heads):
    print(f"\nHead {h} attention weights (row = query token, column = key token):")
    print(trace.weights[0, h])

print(f"\nOutput {tuple(trace.output.shape)}:\n{trace.output[0]}")
