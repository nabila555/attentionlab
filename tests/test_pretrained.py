"""Tests for the optional pretrained-BERT mode. All of them run offline."""

import math

import pytest
import torch

from attentionlab import pretrained
from attentionlab.core import AttentionInputError
from attentionlab.pretrained import (
    PretrainedModelError,
    attention_entropy,
    extract_attention,
    is_model_cached,
    load_model,
    recompute_attention,
)

SENTENCE = "The cats sat on the mat."


# --------------------------------------------------------------------------
# attention_entropy (pure math, no transformers needed)
# --------------------------------------------------------------------------


def test_entropy_of_uniform_attention_is_log_n():
    uniform = torch.full((2, 3, 5, 5), 1 / 5)
    assert torch.allclose(attention_entropy(uniform), torch.full((2, 3), math.log(5)))


def test_entropy_of_one_hot_attention_is_zero():
    one_hot = torch.eye(4).expand(2, 4, 4)
    out = attention_entropy(one_hot)

    assert torch.isfinite(out).all()  # 0 * log(0) must not become NaN
    assert torch.allclose(out, torch.zeros(2), atol=1e-6)


def test_entropy_ranks_focused_below_diffuse():
    focused = torch.tensor([[0.97, 0.01, 0.02]] * 3)
    diffuse = torch.tensor([[0.4, 0.3, 0.3]] * 3)
    assert attention_entropy(focused) < attention_entropy(diffuse)


@pytest.mark.parametrize("bad", [torch.ones(3), torch.empty(2, 0, 3), [[0.5, 0.5]]])
def test_entropy_rejects_bad_input(bad):
    with pytest.raises(AttentionInputError):
        attention_entropy(bad)


# --------------------------------------------------------------------------
# Optional dependency and offline behaviour
# --------------------------------------------------------------------------


def test_missing_transformers_gives_a_clear_error(monkeypatch):
    monkeypatch.setattr(pretrained, "transformers_available", lambda: False)

    with pytest.raises(PretrainedModelError, match="pip install transformers"):
        load_model("bert-base-uncased")
    assert is_model_cached("bert-base-uncased") is False


def test_loading_an_uncached_model_fails_instead_of_downloading():
    pytest.importorskip("transformers")
    name = "attentionlab/this-model-does-not-exist"

    assert is_model_cached(name) is False
    with pytest.raises(PretrainedModelError, match="not on this computer"):
        load_model(name)  # allow_download defaults to False


def test_downloads_are_off_by_default(monkeypatch, tiny_bert_dir):
    transformers = pytest.importorskip("transformers")
    seen = []
    real = transformers.AutoModel.from_pretrained

    def spy(name, **kwargs):
        seen.append(kwargs["local_files_only"])
        return real(name, **kwargs)

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", spy)
    load_model(tiny_bert_dir)
    load_model(tiny_bert_dir, allow_download=True)

    assert seen == [True, False]


# --------------------------------------------------------------------------
# Extraction from a (tiny, local) BERT
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def loaded(tiny_bert_dir):
    return load_model(tiny_bert_dir)


@pytest.fixture(scope="module")
def result(loaded):
    return extract_attention(*loaded, SENTENCE)


def test_local_directory_counts_as_cached(tiny_bert_dir):
    assert is_model_cached(tiny_bert_dir) is True


def test_model_is_in_eval_mode(loaded):
    assert loaded[1].training is False


def test_tokens_include_special_tokens_and_word_pieces(result):
    assert result.tokens == ["[CLS]", "the", "cat", "##s", "sat", "on", "the", "mat", ".", "[SEP]"]


def test_attention_shapes(result):
    n = len(result.tokens)

    assert result.num_layers == 3 and result.num_heads == 4
    assert result.attentions.shape == (3, 4, n, n)
    assert result.hidden_states.shape == (4, n, 32)  # embeddings + one output per layer


def test_every_attention_row_is_a_probability_distribution(result):
    assert (result.attentions >= 0).all()
    assert torch.allclose(result.attentions.sum(dim=-1), torch.ones(3, 4, len(result.tokens)), atol=1e-5)


def test_extraction_is_deterministic(loaded, result):
    again = extract_attention(*loaded, SENTENCE)
    assert torch.equal(again.attentions, result.attentions)


def test_extraction_does_not_track_gradients(result):
    assert not result.attentions.requires_grad


@pytest.mark.parametrize("layer", [0, 1, 2])
def test_from_scratch_attention_reproduces_bert(loaded, result, layer):
    # The central claim of the project: the textbook formula, implemented by
    # hand, gives the same weights as the real model's own attention code.
    ours = recompute_attention(loaded[1], result, layer)

    assert ours.shape == result.attentions[layer].shape
    assert torch.allclose(ours, result.attentions[layer], atol=1e-5)


@pytest.mark.parametrize("layer", [-1, 3, 1.0, True])
def test_recompute_rejects_bad_layer(loaded, result, layer):
    with pytest.raises(AttentionInputError, match="layer must be between 0 and 2"):
        recompute_attention(loaded[1], result, layer)


def test_recompute_rejects_non_bert_models(result):
    with pytest.raises(PretrainedModelError, match="BERT-style"):
        recompute_attention(object(), result, 0)


@pytest.mark.parametrize("text", ["", "   ", None])
def test_empty_text_is_rejected(loaded, text):
    with pytest.raises(AttentionInputError, match="Type a sentence"):
        extract_attention(*loaded, text)


def test_long_text_is_rejected(loaded):
    with pytest.raises(AttentionInputError, match="at most 8"):
        extract_attention(*loaded, "the cat sat on the mat because it was tired", max_tokens=8)
