"""Plain-language explanations of each attention step, filled in with real shapes.

The functions here read a finished trace and describe what happened: which
formula was applied, what the tensor dimensions were, and why the step exists.
They return data (strings), not UI, so they can be tested and reused.
"""

from __future__ import annotations

from dataclasses import dataclass

from attentionlab.core import AttentionInputError, AttentionTrace, MultiHeadAttentionTrace


@dataclass(frozen=True)
class Step:
    key: str  # which tensor(s) of the trace this step produced
    title: str
    formula: str  # LaTeX
    shape: str  # the dimensions involved, with the actual numbers
    text: str  # Markdown explanation


def _dims(*sizes: int) -> str:
    return "(" + " × ".join(str(s) for s in sizes) + ")"


def explain_attention(trace: AttentionTrace) -> list[Step]:
    """The six steps of scaled dot-product attention for one sequence, in order."""
    if trace.query.dim() != 2:
        raise AttentionInputError(
            f"explain_attention needs an unbatched trace, but query has shape {tuple(trace.query.shape)}. "
            "Pick one sequence first, e.g. trace.select(0)."
        )
    l_q, d_k = trace.query.shape
    l_k, d_v = trace.value.shape
    blocked = 0 if trace.mask is None else int((~trace.mask.expand(l_q, l_k)).sum())

    if trace.mask is None:
        mask_text = (
            "No mask is active, so the scores pass through unchanged. Turn on a causal or padding "
            "mask in the sidebar to see positions being removed here."
        )
    else:
        mask_text = (
            f"The mask blocks **{blocked}** of the {l_q * l_k} query–key pairs. Each blocked score is "
            "replaced by −∞. This is done *before* softmax on purpose: e^(−∞) = 0, so a "
            "blocked key gets a weight of exactly zero and the remaining weights still sum to 1."
        )

    return [
        Step(
            key="inputs",
            title="1. The inputs: queries, keys and values",
            formula=r"Q \in \mathbb{R}^{L_q \times d_k},\quad K \in \mathbb{R}^{L_k \times d_k},\quad "
            r"V \in \mathbb{R}^{L_k \times d_v}",
            shape=f"Q {_dims(l_q, d_k)}   K {_dims(l_k, d_k)}   V {_dims(l_k, d_v)}",
            text=(
                "Every token plays three roles, one row per token in each matrix. Its **query** says what "
                "it is looking for. Its **key** says what it can be matched on. Its **value** is the "
                "information it hands over when it is matched. Q and K must share the width d_k, because "
                "they are about to be compared with a dot product."
            ),
        ),
        Step(
            key="raw_scores",
            title="2. Compare every query with every key",
            formula=r"S = Q K^{\top}, \qquad S_{ij} = q_i \cdot k_j = \sum_{m=1}^{d_k} Q_{im} K_{jm}",
            shape=f"{_dims(l_q, d_k)} · {_dims(d_k, l_k)} → {_dims(l_q, l_k)}",
            text=(
                "Entry (i, j) is the dot product of query i with key j. It is large and positive when the "
                "two vectors point the same way, near zero when they are unrelated, and negative when they "
                "point in opposite directions. Transposing K lines its rows up as columns, so a single "
                "matrix product computes all pairs at once."
            ),
        ),
        Step(
            key="scaled_scores",
            title="3. Scale by the square root of d_k",
            formula=rf"\frac{{Q K^{{\top}}}}{{\sqrt{{d_k}}}} = \frac{{Q K^{{\top}}}}{{\sqrt{{{d_k}}}}} "
            rf"= \frac{{Q K^{{\top}}}}{{{trace.scale:.3f}}}",
            shape=f"{_dims(l_q, l_k)} → {_dims(l_q, l_k)}",
            text=(
                f"A dot product adds up d_k = {d_k} terms, so its typical size grows like √d_k. Large "
                "scores push softmax into a regime where one weight is almost 1 and the rest are almost 0, "
                "and there the gradients nearly vanish. Dividing by √d_k keeps the scores at a similar "
                "size whatever the dimension. The ranking of the scores does not change, only their spread."
            ),
        ),
        Step(
            key="masked_scores",
            title="4. Apply the mask",
            formula=r"\tilde{S}_{ij} = \begin{cases} S_{ij} / \sqrt{d_k} & \text{if query } i "
            r"\text{ may attend to key } j \\ -\infty & \text{otherwise} \end{cases}",
            shape=f"{_dims(l_q, l_k)} → {_dims(l_q, l_k)}",
            text=mask_text,
        ),
        Step(
            key="weights",
            title="5. Softmax turns scores into attention weights",
            formula=r"A_{ij} = \frac{e^{\tilde{S}_{ij}}}{\sum_{m=1}^{L_k} e^{\tilde{S}_{im}}}",
            shape=f"{_dims(l_q, l_k)} → {_dims(l_q, l_k)}, each row sums to 1",
            text=(
                "Softmax is applied to each row separately. It makes every entry positive and makes the row "
                "sum to 1, so row i becomes a probability distribution: how query i divides its attention "
                "among the keys. The exponential exaggerates differences, so the best-matching key takes "
                "most of the weight."
            ),
        ),
        Step(
            key="output",
            title="6. Mix the values",
            formula=r"\text{Output} = A V, \qquad \text{output}_i = \sum_{j=1}^{L_k} A_{ij}\, v_j",
            shape=f"{_dims(l_q, l_k)} · {_dims(l_k, d_v)} → {_dims(l_q, d_v)}",
            text=(
                "Each output row is a weighted average of the value rows, using that query's attention "
                "weights. A token that put 90% of its attention on one key ends up with an output that is "
                "90% that key's value. This is how information moves between positions."
            ),
        ),
    ]


def dot_product_latex(trace: AttentionTrace, i: int, j: int, max_terms: int = 6) -> str:
    """LaTeX that writes out the dot product behind raw score (i, j), term by term."""
    if trace.query.dim() != 2:
        raise AttentionInputError("dot_product_latex needs an unbatched trace.")
    l_q, d_k = trace.query.shape
    l_k = trace.key.shape[0]
    if not (isinstance(i, int) and 0 <= i < l_q and isinstance(j, int) and 0 <= j < l_k):
        raise AttentionInputError(f"Indices ({i}, {j}) are outside the {l_q} × {l_k} score matrix.")

    q, k = trace.query[i].tolist(), trace.key[j].tolist()
    terms = [f"({a:.2f})({b:.2f})" for a, b in zip(q, k)]
    if len(terms) > max_terms:
        terms = terms[: max_terms - 1] + [r"\cdots"] + terms[-1:]
    total = float(trace.raw_scores[i, j])
    return rf"q_{{{i}}} \cdot k_{{{j}}} = " + " + ".join(terms) + f" = {total:.2f}"


def explain_multihead(trace: MultiHeadAttentionTrace) -> list[dict[str, str]]:
    """One table row per tensor of a multi-head pass: name, shape, and what it is."""
    h, d_head = trace.num_heads, trace.d_head
    d_model = trace.x.shape[-1]

    def shape(t) -> str:
        return str(tuple(t.shape))

    rows = [
        ("x", trace.x, "Input token vectors."),
        ("X·W_q, X·W_k, X·W_v", trace.q_proj, "Three learned linear projections of the same input."),
        (
            "split into heads",
            trace.heads.query,
            f"The {d_model} features are cut into {h} slices of {d_head}. Nothing is computed; "
            "the tensor is only re-indexed.",
        ),
        (
            "scores per head",
            trace.heads.scaled_scores,
            f"Q·Kᵀ / √{d_head} inside each head. Note the scale uses d_head, not d_model.",
        ),
        ("weights per head", trace.heads.weights, "Softmax per head: every head has its own attention pattern."),
        ("output per head", trace.heads.output, "Each head mixes its own slice of the values."),
        ("concatenate", trace.concat, "The head outputs are placed side by side again."),
        ("output = concat·W_o", trace.output, "A final projection lets the heads' results combine."),
    ]
    return [{"Step": name, "Shape": shape(t), "What happens": what} for name, t, what in rows]
