"""Inspect attention in a real pretrained BERT, and check it against the from-scratch code.

Needs the optional `transformers` package. Run from the project root:

    python examples/05_bert_attention.py              # uses a model already on disk
    python examples/05_bert_attention.py --download   # allows a one-time download

Options: --model NAME, --layer N, --head N, and a sentence as the last argument.
"""

import argparse
import sys
from pathlib import Path

# Allow running without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from attentionlab.pretrained import (  # noqa: E402
    PretrainedModelError,
    attention_entropy,
    extract_attention,
    load_model,
    recompute_attention,
)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("sentence", nargs="?", default="The animal didn't cross the street because it was too tired.")
parser.add_argument("--model", default="bert-base-uncased")
parser.add_argument("--layer", type=int, default=0)
parser.add_argument("--head", type=int, default=0)
parser.add_argument("--download", action="store_true", help="allow downloading the model if it is not on disk")
args = parser.parse_args()

try:
    tokenizer, model = load_model(args.model, allow_download=args.download)
except PretrainedModelError as error:
    sys.exit(f"{error}\nRe-run with --download to fetch it.")

result = extract_attention(tokenizer, model, args.sentence)
print(f"Model: {args.model}   layers: {result.num_layers}   heads per layer: {result.num_heads}")
print(f"Tokens ({len(result.tokens)}): {' '.join(result.tokens)}\n")

# 1. The textbook formula, implemented by hand, against the real model.
print("From-scratch attention vs. the model's own attention (largest difference per layer):")
for layer in range(result.num_layers):
    gap = (recompute_attention(model, result, layer) - result.attentions[layer]).abs().max()
    print(f"  layer {layer:>2}: {gap:.2e}")

# 2. Which heads are the most focused?
entropy = attention_entropy(result.attentions)  # (layers, heads)
flat = entropy.flatten().argsort()[:5]
print("\nFive most focused heads (lowest average entropy):")
for index in flat.tolist():
    layer, head = divmod(index, result.num_heads)
    print(f"  layer {layer:>2}, head {head:>2}: entropy {entropy[layer, head]:.3f}")

# 3. Where does each token look in one chosen head?
weights = result.attentions[args.layer, args.head]
print(f"\nLayer {args.layer}, head {args.head}: the token each query attends to most")
for i, token in enumerate(result.tokens):
    j = int(weights[i].argmax())
    print(f"  {token:>10} -> {result.tokens[j]:<10} ({weights[i, j]:.2f})")
