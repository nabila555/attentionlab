# AttentionLab

An interactive web app that teaches Transformer self-attention from the maths up. Every operation is implemented by hand in PyTorch, shown step by step with its formula, tensor shapes and a heatmap, and tested against PyTorch's reference implementations.

**[Try the live demo](https://attentionlab-af6wgaax4vt6mqvcjt6e3g.streamlit.app/)** (hosted on Streamlit Community Cloud; if it has been idle, press the wake-up button and allow about a minute)

![The scaled dot-product attention lesson](docs/screenshots/01-overview.jpg)

## What it does

AttentionLab has four lessons:

| Lesson | What you see |
|---|---|
| **Scaled dot-product attention** | The six steps of `softmax(QKᵀ/√d_k)·V`, one tensor at a time. Change the sentence, the vector size and the seed, or type your own numbers into Q, K and V. |
| **Multi-head attention** | How the features are split into heads, every head's attention pattern side by side, and how the output projection recombines them. |
| **Masking** | Causal and padding masks, with attention weights before and after. |
| **Pretrained BERT** (optional) | Real attention weights from every layer and head of a trained model, plus a check that the from-scratch code reproduces them. |

Design goals:

- **Nothing hidden.** The educational code never calls a built-in attention function. Softmax is written out by hand too.
- **Maths separate from pictures.** `attentionlab.core` contains only PyTorch. Plotting and the UI live in their own layers.
- **Tested against a reference.** The manual implementation is compared with `torch.nn.functional.scaled_dot_product_attention`, `torch.nn.MultiheadAttention` and a BERT model's own attention.
- **Runs on a laptop.** CPU only. The pretrained model is optional and is never downloaded without asking.

## Screenshots

**Masking the scores.** A causal mask replaces the blocked scores with −∞ before softmax.

![The mask and the masked scores](docs/screenshots/02-mask-step.jpg)

**Attention weights.** After softmax, every row is a probability distribution over the keys.

![Attention weights heatmap](docs/screenshots/03-attention-weights.jpg)

**Multi-head attention.** Each head has its own attention pattern over the same sentence.

![Attention weights per head](docs/screenshots/04-multi-head.jpg)

**Before and after a mask.**

![Attention weights without and with a causal mask](docs/screenshots/05-masking.jpg)

**A pretrained BERT.** How focused each of the 144 heads of `bert-base-uncased` is, and one layer's heads in detail.

![Entropy of every BERT head](docs/screenshots/06-bert-overview.jpg)

![The heads of one BERT layer](docs/screenshots/07-bert-heads.jpg)

In layer 2, head 0 attends almost entirely to the next token: the diagonal line one step to the right.
**From scratch equals the real thing.** Recomputing a BERT layer's attention with AttentionLab's own code gives the same weights, to within floating-point rounding (largest difference about 1e-7 across all 12 layers).

![The from-scratch check against BERT](docs/screenshots/08-bert-check.jpg)

## Installation

Requires Python 3.10 or newer. Python 3.12 is the tested version.

```bash
git clone https://github.com/nabila555/attentionlab.git
cd attentionlab

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

`requirements.txt` installs everything the app needs, including the optional `transformers` package, and selects PyTorch's CPU-only build. To run the tests as well, install `requirements-dev.txt` instead:

```bash
pip install -r requirements-dev.txt
```

For a smaller install, pick what you need:

| You want | Install |
|---|---|
| Only the maths (`attentionlab.core`) | `pip install torch` |
| The app without BERT | `pip install torch streamlit plotly` |
| The BERT lesson | add `transformers` |

On Linux, a bare `pip install torch` pulls a large CUDA build. For the CPU-only build use `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Usage

Start the app from the project root:

```bash
streamlit run app/streamlit_app.py
```

It opens at `http://localhost:8501`. Pick a lesson in the sidebar.

### The BERT lesson and downloads

The first time you select a model in the BERT lesson, the app shows its size and a **Download and load the model** button. Nothing is fetched until you press it. After that the model is read from the local Hugging Face cache and works offline.

| Model | Size | Layers × heads |
|---|---|---|
| `google/bert_uncased_L-2_H-128_A-2` (BERT tiny) | about 18 MB | 2 × 2 |
| `bert-base-uncased` | about 440 MB | 12 × 12 |

The lesson opens on a model that is already on disk if there is one, and on BERT tiny otherwise.

To use a model you already have on disk, set `ATTENTIONLAB_LOCAL_MODEL` to its directory before starting the app.

## Deploying online

AttentionLab is a Streamlit app, so it needs a host that keeps a Python process running. [Streamlit Community Cloud](https://share.streamlit.io) is free and deploys straight from GitHub:

1. Sign in at `share.streamlit.io` with your GitHub account.
2. Choose **Create app** and select this repository and the `main` branch.
3. Set **Main file path** to `app/streamlit_app.py`.
4. Under **Advanced settings**, choose Python 3.12.
5. Press **Deploy**. The first build takes a few minutes while PyTorch installs.

Notes:

- The host installs `requirements.txt`, which already selects the CPU-only PyTorch build.
- Free instances have about 1 GB of memory. The first three lessons and BERT tiny fit; BERT base may not, so prefer BERT tiny on a hosted copy.
- Serverless platforms such as Vercel and Netlify cannot run it. They have no long-running process for Streamlit's WebSocket connection, and PyTorch exceeds their function size limits.
- [Hugging Face Spaces](https://huggingface.co/spaces) is an alternative with more memory.

### Using the library directly

```python
import torch
from attentionlab.core import scaled_dot_product_attention, causal_mask

x = torch.randn(4, 8)                      # 4 tokens, d_k = 8
trace = scaled_dot_product_attention(x, x, x, mask=causal_mask(4))

trace.raw_scores      # Q Kᵀ                  (4, 4)
trace.scaled_scores   # Q Kᵀ / √d_k           (4, 4)
trace.masked_scores   # −∞ where blocked      (4, 4)
trace.weights         # softmax, rows sum to 1 (4, 4)
trace.output          # weights · V           (4, 8)
```

The function returns a trace holding every intermediate tensor, not only the result. The heatmaps and explanations are built from it.

## Example demonstrations

Each script in `examples/` runs on its own from the project root.

| Script | Shows |
|---|---|
| `python examples/01_scaled_dot_product.py` | All five tensors for a 3-token example, with and without a causal mask |
| `python examples/02_multihead.py` | Every tensor shape in a multi-head pass and each head's weights |
| `python examples/03_masks.py` | Causal, padding and combined masks and their effect on the weights |
| `python examples/04_heatmaps.py` | Writes all the interactive heatmaps to `examples/output/heatmaps.html` |
| `python examples/05_bert_attention.py` | Checks the from-scratch code against BERT and lists its most focused heads (add `--download` the first time) |

Part of the output of the first example, where a causal mask is applied to three tokens:

```text
3. after mask
tensor([[1., -inf, -inf],
        [0., 4., -inf],
        [1., 2., 2.]])
4. softmax -> weights (rows sum to 1)
tensor([[1.000, 0.000, 0.000],
        [0.018, 0.982, 0.000],
        [0.155, 0.422, 0.422]])
```

The first token can only attend to itself, so its weight is exactly 1.

## The mathematics in brief

The full walkthrough, with the reasoning behind each step, is in [docs/math.md](docs/math.md).

**Scaled dot-product attention**

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^{\top}}{\sqrt{d_k}}\right) V$$

| Step | Operation | Shape | Purpose |
|---|---|---|---|
| 1 | $Q K^{\top}$ | $L_q \times L_k$ | Dot product of every query with every key: a similarity score |
| 2 | $\div \sqrt{d_k}$ | $L_q \times L_k$ | A dot product of $d_k$ terms has variance $d_k$; scaling keeps softmax out of its flat region |
| 3 | mask $\to -\infty$ | $L_q \times L_k$ | Blocked pairs can never receive weight, since $e^{-\infty} = 0$ |
| 4 | softmax per row | $L_q \times L_k$ | Each row becomes a probability distribution over the keys |
| 5 | $\cdot\, V$ | $L_q \times d_v$ | Each output is a weighted average of the value vectors |

**Multi-head attention** runs $h$ attentions in parallel, each on a slice of width $d_{head} = d_{model}/h$, then mixes the results:

$$\text{MultiHead}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\, W_o$$

**Masks** are boolean matrices where true means "query $i$ may attend to key $j$". The causal mask is $M_{ij} = [j \le i]$. A padding mask blocks the columns of padded keys. Masks combine with a logical AND.

## Project structure

```text
attentionlab/
├── src/attentionlab/
│   ├── core/
│   │   ├── attention.py     scaled dot-product attention, hand-written softmax, AttentionTrace
│   │   ├── multihead.py     MultiHeadSelfAttention, split_heads, merge_heads
│   │   └── masks.py         causal and padding mask builders
│   ├── viz/heatmaps.py      Plotly figures built from traces
│   ├── explain.py           step explanations filled in with real shapes
│   ├── inputs.py            validation of everything a user can type
│   └── pretrained.py        optional BERT loading and attention extraction
├── app/
│   ├── streamlit_app.py     entry point and navigation
│   └── views/               one module per lesson
├── examples/                runnable demonstrations
├── tests/                   pytest suite
└── docs/                    maths guide and screenshots
```

Dependencies point one way: `app` uses `viz`, `explain`, `inputs` and `core`; `core` uses only PyTorch. Only `app/` imports Streamlit.

## Testing

```bash
pytest
```

The suite has 287 tests and runs in under a minute on a CPU, with no network access.

| Area | What is checked |
|---|---|
| Numerical correctness | A hand-computed example; agreement with `F.scaled_dot_product_attention` and `nn.MultiheadAttention` to 1e-10 in float64, for several head counts, with and without masks |
| Shapes | Unbatched, batched and broadcast inputs; every tensor in the trace |
| Masking | Blocked weights are exactly zero; a causal mask stops later tokens from affecting earlier outputs; padding content cannot leak; fully masked rows give zeros, not NaN |
| Invalid input | Wrong types, dtypes, shapes, NaN and infinity, empty table cells, bad masks: each raises a clear error |
| Visualization | Figure data, axis labels, colour scales, repeated tokens, valid JSON for masked cells |
| App | Streamlit's headless `AppTest` loads every lesson, changes the controls, and confirms bad input shows a message instead of crashing |
| Pretrained | A tiny BERT built locally at test time: extraction, the from-scratch comparison, and that nothing downloads without permission |

## Roadmap

- [x] Scaled dot-product attention from scratch, with a full calculation trace
- [x] Multi-head self-attention from scratch
- [x] Causal and padding masks
- [x] Interactive heatmaps
- [x] Streamlit app with editable inputs and dimensions
- [x] Optional pretrained BERT mode
- [ ] Positional encodings (sinusoidal and learned), and how they break permutation symmetry
- [ ] Cross-attention between two different sequences
- [ ] A complete Transformer encoder block: residual connections, layer normalisation, feed-forward
- [ ] A training demo: watch attention patterns form while a small model learns a toy task
- [ ] Attention rollout across layers for the pretrained mode
- [ ] Decoder-only models (GPT-2) in the pretrained mode
- [x] Hosted demo
- [ ] Continuous integration

## Limitations

- The first three lessons use random vectors and random projection matrices. Their attention patterns show the mechanics; they carry no linguistic meaning.
- Those lessons split sentences on spaces. Only the BERT lesson uses a real tokenizer.
- Attention weights show where a head reads from. They are not, by themselves, an explanation of a model's prediction.
- Sentences are capped (12 tokens in the first three lessons, 40 in the BERT lesson) to keep the heatmaps readable.

## Reference

Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser and Polosukhin. "Attention Is All You Need." 2017.

## License

MIT. See [LICENSE](LICENSE).
