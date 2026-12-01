"""Shared fixtures."""

import pytest
import torch


@pytest.fixture(scope="session")
def tiny_bert_dir(tmp_path_factory):
    """A directory holding a very small, randomly initialised BERT and its tokenizer.

    It has the real BERT architecture, so it exercises exactly the same code
    paths as bert-base-uncased, but it is built locally in milliseconds:
    the tests never touch the network.
    """
    transformers = pytest.importorskip("transformers")
    path = tmp_path_factory.mktemp("tiny-bert")

    words = "the cat sat on mat animal street because it was too tired a dog ran . , ##s ##ing".split()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words
    (path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")

    torch.manual_seed(0)
    config = transformers.BertConfig(
        vocab_size=len(vocab), hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
        intermediate_size=64, max_position_embeddings=64,
    )
    transformers.BertModel(config).save_pretrained(path)
    transformers.BertTokenizer(str(path / "vocab.txt")).save_pretrained(path)
    return str(path)
