"""Mathematical core: attention implemented step by step in plain PyTorch."""

from attentionlab.core.attention import (
    AttentionInputError,
    AttentionTrace,
    scaled_dot_product_attention,
    stable_softmax,
)
from attentionlab.core.masks import (
    attention_mask_from_padding,
    causal_mask,
    combine_masks,
    padding_mask_from_ids,
    padding_mask_from_lengths,
)
from attentionlab.core.multihead import (
    MultiHeadAttentionTrace,
    MultiHeadSelfAttention,
    merge_heads,
    split_heads,
)

__all__ = [
    "AttentionInputError",
    "AttentionTrace",
    "MultiHeadAttentionTrace",
    "MultiHeadSelfAttention",
    "attention_mask_from_padding",
    "causal_mask",
    "combine_masks",
    "merge_heads",
    "padding_mask_from_ids",
    "padding_mask_from_lengths",
    "scaled_dot_product_attention",
    "split_heads",
    "stable_softmax",
]
