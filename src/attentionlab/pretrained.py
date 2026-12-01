"""Attention weights from a real pretrained BERT model.

This module is optional. Importing it never requires the ``transformers``
package and never touches the network: the package is imported only when a
model is actually requested, and a model is downloaded only when the caller
passes ``allow_download=True``.

Shape legend: N = number of layers, H = heads per layer, L = tokens.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from attentionlab.core import AttentionInputError, scaled_dot_product_attention, split_heads

# name -> (label, approximate download size). The smallest model comes first:
# it is the fallback default, and the only one that fits small free hosts.
MODELS: dict[str, tuple[str, str]] = {
    "google/bert_uncased_L-2_H-128_A-2": ("BERT tiny (2 layers, 2 heads)", "about 18 MB"),
    "bert-base-uncased": ("BERT base (12 layers, 12 heads)", "about 440 MB"),
}
MAX_TOKENS = 40  # including [CLS] and [SEP]; keeps the heatmaps readable


class PretrainedModelError(RuntimeError):
    """Raised when a pretrained model cannot be loaded or used."""


@dataclass(frozen=True)
class PretrainedAttention:
    """What one forward pass of a pretrained model produced for one sentence."""

    model_name: str
    tokens: list[str]  # L word pieces, including special tokens
    attentions: Tensor  # (N, H, L, L): attention weights of every head in every layer
    hidden_states: Tensor  # (N + 1, L, d_model): the input of each layer, then the final output

    @property
    def num_layers(self) -> int:
        return self.attentions.shape[0]

    @property
    def num_heads(self) -> int:
        return self.attentions.shape[1]


def transformers_available() -> bool:
    """True if the optional ``transformers`` package is installed."""
    return importlib.util.find_spec("transformers") is not None


def is_model_cached(name: str) -> bool:
    """True if the model can be loaded from disk without downloading anything."""
    if Path(name).is_dir():
        return True
    if not transformers_available():
        return False
    from huggingface_hub import try_to_load_from_cache

    try:
        # Returns a file path when cached; None or a sentinel object otherwise.
        return isinstance(try_to_load_from_cache(name, "config.json"), str)
    except Exception:
        return False


def load_model(name: str, *, allow_download: bool = False) -> tuple[Any, Any]:
    """Load ``(tokenizer, model)`` for a BERT-style encoder.

    Args:
        name:           a Hugging Face model id or a local directory.
        allow_download: if False (the default), only files already on disk are
                        used and nothing is fetched from the internet.
    """
    if not transformers_available():
        raise PretrainedModelError(
            "The pretrained mode needs the optional 'transformers' package. "
            "Install it with:  pip install transformers"
        )
    from transformers import AutoModel, AutoTokenizer

    offline = not allow_download
    try:
        tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=offline)
        # "eager" selects the plain attention implementation. The default fused
        # kernel is faster but never materialises the weights we want to look at.
        model = AutoModel.from_pretrained(name, local_files_only=offline, attn_implementation="eager")
    except (OSError, ValueError) as exc:
        hint = "It is not on this computer yet; allow the download to fetch it." if offline else str(exc)
        raise PretrainedModelError(f"Could not load '{name}'. {hint}") from exc

    model.eval()  # switch off dropout so the weights are deterministic
    return tokenizer, model


def extract_attention(tokenizer: Any, model: Any, text: str, *, max_tokens: int = MAX_TOKENS) -> PretrainedAttention:
    """Run ``text`` through the model on CPU and collect every attention matrix."""
    if not isinstance(text, str) or not text.strip():
        raise AttentionInputError("Type a sentence for the model to read.")

    encoded = tokenizer(text, return_tensors="pt")
    ids = encoded["input_ids"][0]
    if len(ids) > max_tokens:
        raise AttentionInputError(
            f"That sentence becomes {len(ids)} tokens (including [CLS] and [SEP]); "
            f"please shorten it to at most {max_tokens}."
        )

    with torch.no_grad():
        out = model(**encoded, output_attentions=True, output_hidden_states=True)
    if not out.attentions:
        raise PretrainedModelError(
            "The model did not return attention weights. Load it with attn_implementation='eager'."
        )

    return PretrainedAttention(
        model_name=getattr(model.config, "name_or_path", "") or type(model).__name__,
        tokens=tokenizer.convert_ids_to_tokens(ids.tolist()),
        # Each layer returns (batch=1, H, L, L); drop the batch axis and stack the layers.
        attentions=torch.stack([a[0] for a in out.attentions]),
        hidden_states=torch.stack([h[0] for h in out.hidden_states]),
    )


def recompute_attention(model: Any, result: PretrainedAttention, layer: int) -> Tensor:
    """Recompute one BERT layer's attention weights with AttentionLab's own code.

    Takes the model's learned W_q and W_k for ``layer`` and the hidden states
    that entered it, then runs the from-scratch scaled dot-product attention.
    The result, shape (H, L, L), should equal ``result.attentions[layer]``:
    the proof that the textbook formula is what the real model computes.
    """
    if isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer < result.num_layers:
        raise AttentionInputError(f"layer must be between 0 and {result.num_layers - 1}, got {layer!r}.")
    try:
        self_attention = model.encoder.layer[layer].attention.self
        w_q, w_k, w_v = self_attention.query, self_attention.key, self_attention.value
    except AttributeError as exc:
        raise PretrainedModelError("This check only supports BERT-style encoder models.") from exc

    x = result.hidden_states[layer]  # (L, d_model): the input to this layer
    with torch.no_grad():
        q, k, v = (split_heads(w(x), result.num_heads) for w in (w_q, w_k, w_v))  # (H, L, d_head)
        return scaled_dot_product_attention(q, k, v).weights


def attention_entropy(attentions: Tensor) -> Tensor:
    """Average entropy (in nats) of each head's attention rows.

    Accepts (..., L_q, L_k) and returns (...): one number per head. Entropy is
    0 when every query looks at a single token and log(L_k) when attention is
    spread evenly, so it summarises how focused a head is.
    """
    if not isinstance(attentions, Tensor) or attentions.dim() < 2 or 0 in attentions.shape:
        raise AttentionInputError("attentions must be a non-empty tensor of shape (..., queries, keys).")
    # 0 * log(0) is defined as 0; clamp avoids log(0) = -inf turning it into NaN.
    row_entropy = -(attentions * torch.log(attentions.clamp_min(1e-12))).sum(dim=-1)
    return row_entropy.mean(dim=-1)
