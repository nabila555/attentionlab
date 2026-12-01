# The mathematics of self-attention

This guide walks through everything AttentionLab computes, in the order the code computes it. Each section names the function that implements it.

Notation used throughout:

| Symbol | Meaning |
|---|---|
| $L$ | sequence length (number of tokens); $L_q$ queries, $L_k$ keys |
| $d_k$ | size of each query and key vector |
| $d_v$ | size of each value vector |
| $d_{model}$ | size of a token's embedding |
| $h$ | number of attention heads |
| $d_{head}$ | $d_{model} / h$ |

## 1. Scaled dot-product attention

Implemented in `attentionlab.core.scaled_dot_product_attention`.

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^{\top}}{\sqrt{d_k}}\right) V$$

with $Q \in \mathbb{R}^{L_q \times d_k}$, $K \in \mathbb{R}^{L_k \times d_k}$ and $V \in \mathbb{R}^{L_k \times d_v}$.

### Step 1: similarity scores

$$S = Q K^{\top}, \qquad S_{ij} = q_i \cdot k_j = \sum_{m=1}^{d_k} Q_{im} K_{jm}$$

$S$ has shape $L_q \times L_k$. Entry $(i, j)$ is the dot product of query $i$ with key $j$. Since $q \cdot k = \lVert q \rVert \lVert k \rVert \cos\theta$, the score is large when the two vectors are long and point the same way.

### Step 2: scaling

$$\hat{S} = \frac{S}{\sqrt{d_k}}$$

Why $\sqrt{d_k}$ and not something else? Suppose the components of $q$ and $k$ are independent with mean 0 and variance 1. Each product $q_m k_m$ then has mean 0 and variance 1, and the dot product is a sum of $d_k$ of them:

$$\text{Var}(q \cdot k) = d_k, \qquad \text{so the typical size of a score is } \sqrt{d_k}.$$

Dividing by $\sqrt{d_k}$ brings the variance back to 1 for any dimension. This matters because of what comes next: softmax applied to large-magnitude scores puts almost all its weight on one entry, and in that regime its gradient is close to zero, which stalls training.

### Step 3: masking

$$\tilde{S}_{ij} = \begin{cases} \hat{S}_{ij} & \text{if } M_{ij} = \text{true} \\ -\infty & \text{otherwise} \end{cases}$$

$M$ is a boolean matrix where true means "query $i$ may attend to key $j$". The mask is applied to the scores, before softmax, because $e^{-\infty} = 0$: a blocked key receives exactly zero weight and the remaining weights still sum to 1. Zeroing the weights after softmax would leave rows that no longer sum to 1.

### Step 4: softmax

$$A_{ij} = \frac{e^{\tilde{S}_{ij}}}{\sum_{m=1}^{L_k} e^{\tilde{S}_{im}}}$$

Softmax is applied to each row. Every $A_{ij} \ge 0$ and every row sums to 1, so row $i$ is a probability distribution over the keys.

`attentionlab.core.stable_softmax` implements this by hand with two refinements:

- **Overflow.** $e^{1000}$ is infinite in floating point. Subtracting the row maximum $c$ first changes nothing mathematically, because $\frac{e^{x_i - c}}{\sum_m e^{x_m - c}} = \frac{e^{x_i}}{\sum_m e^{x_m}}$, but keeps every exponent at or below 0.
- **Fully masked rows.** If every key is blocked, the formula gives $0/0$. AttentionLab defines the result as a row of zeros: nothing to attend to means nothing is contributed. PyTorch's built-in returns NaN in this case.

### Step 5: weighted average of the values

$$O = A V, \qquad o_i = \sum_{j=1}^{L_k} A_{ij} v_j$$

$O$ has shape $L_q \times d_v$. Because the weights in a row are non-negative and sum to 1, each output is a convex combination of the value vectors: it always lies "between" them.

### Shape summary

| Tensor | Shape |
|---|---|
| $Q$ | $L_q \times d_k$ |
| $K$ | $L_k \times d_k$ |
| $V$ | $L_k \times d_v$ |
| $QK^{\top}$, scaled scores, masked scores, $A$ | $L_q \times L_k$ |
| Output | $L_q \times d_v$ |

In **self-attention**, $Q$, $K$ and $V$ all come from the same sequence, so $L_q = L_k = L$.

## 2. Multi-head self-attention

Implemented in `attentionlab.core.MultiHeadSelfAttention`.

A single attention matrix gives each token one distribution over the others. Multi-head attention computes $h$ of them in parallel, each in a $d_{head}$-dimensional subspace.

**Project.** Three learned matrices map the input $X \in \mathbb{R}^{L \times d_{model}}$ to queries, keys and values:

$$Q = X W_q + b_q, \qquad K = X W_k + b_k, \qquad V = X W_v + b_v$$

**Split.** Each result is cut along the feature axis into $h$ slices of width $d_{head}$. Head $i$ owns features $[\,i \cdot d_{head},\ (i+1) \cdot d_{head})$. This is a reshape from $(L, d_{model})$ to $(h, L, d_{head})$; no arithmetic is involved (`split_heads`).

**Attend.** Each head runs scaled dot-product attention on its own slice. The scale is $\sqrt{d_{head}}$, because that is the length of the vectors being compared:

$$\text{head}_i = \text{softmax}\left(\frac{Q^{(i)} {K^{(i)}}^{\top}}{\sqrt{d_{head}}}\right) V^{(i)}$$

**Concatenate and mix.** The head outputs are joined back to width $d_{model}$ and passed through an output projection (`merge_heads`):

$$\text{MultiHead}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\, W_o + b_o$$

Without $W_o$, output feature $j$ would depend only on the one head that owns slice $j$. $W_o$ is what lets information from different heads combine.

**Parameter count.** Four $d_{model} \times d_{model}$ matrices and four biases: $4(d_{model}^2 + d_{model})$, independent of $h$. More heads do not add parameters; they divide the same parameters into more, narrower attentions.

**Permutation equivariance.** Nothing in these formulas refers to a token's position. If the input rows are shuffled, the output rows are shuffled the same way. This is why Transformers add positional encodings to their inputs. AttentionLab's tests check this property directly.

## 3. Masks

Implemented in `attentionlab.core.masks`. All masks are boolean with true meaning "may attend", shaped like the score matrix: rows are queries, columns are keys.

**Causal mask** (`causal_mask`):

$$M_{ij} = [\, j \le i \,]$$

a lower-triangular matrix. Token $i$ sees itself and earlier tokens only. A language model trained to predict token $i+1$ from tokens $0..i$ needs this so that it cannot read the answer.

**Padding mask** (`padding_mask_from_lengths`, `attention_mask_from_padding`): if a sequence has $n$ real tokens followed by padding,

$$M_{ij} = [\, j < n \,]$$

which depends only on the key index $j$. Padding is a restriction on what may be read from, so the mask blocks whole columns.

**Combining** (`combine_masks`): a pair is allowed only if every mask allows it,

$$M = M^{causal} \wedge M^{padding}$$

## 4. Reading a pretrained model

Implemented in `attentionlab.pretrained`.

BERT's layers compute exactly section 2, with trained $W_q$, $W_k$, $W_v$. `recompute_attention` demonstrates this: it takes the hidden states $X^{(\ell)}$ entering layer $\ell$ and that layer's own $W_q$ and $W_k$, and evaluates

$$A^{(\ell)} = \text{softmax}\left(\frac{\text{split}(X^{(\ell)} W_q)\ \text{split}(X^{(\ell)} W_k)^{\top}}{\sqrt{d_{head}}}\right)$$

with AttentionLab's from-scratch code. The result agrees with the weights the model reports, up to floating-point rounding.

**Attention entropy** (`attention_entropy`) summarises how focused a head is. For one query's row $a$:

$$H(a) = -\sum_{j} a_j \ln a_j$$

$H = 0$ when all weight is on one token, and $H = \ln L$ when weight is spread evenly. The app averages $H$ over a head's rows to give one number per head.

A caution on interpretation: attention weights show where a head reads from, not why the model made a prediction. A high weight does not by itself mean a token was important to the output.

## Reference

Vaswani et al., "Attention Is All You Need", 2017. Section 3.2 defines scaled dot-product and multi-head attention as implemented here.
