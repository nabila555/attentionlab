"""Smoke tests for the Streamlit app, run headlessly with Streamlit's AppTest.

They drive the real script: load each page, flip the controls, and check that
nothing raises and that bad input produces a friendly error instead of a crash.
"""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
PAGES = ["Scaled dot-product attention", "Multi-head attention", "Masking"]


def start(page: str = PAGES[0]) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    if page != PAGES[0]:
        at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception, at.exception
    return at


def charts(at: AppTest) -> int:
    return len(at.get("plotly_chart"))


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(page):
    at = start(page)

    assert at.main.title[0].value in {page, "Masking"}
    assert charts(at) >= 1
    assert not at.error


def test_scaled_dot_product_page_shows_all_six_steps():
    at = start()

    assert [h.value[:2] for h in at.subheader if h.value[0].isdigit()] == ["1.", "2.", "3.", "4.", "5.", "6."]
    assert charts(at) == 8  # Q, K, V, raw, scaled, masked, weights, output


def test_changing_dimension_and_sentence_reruns_cleanly():
    at = start()
    at.sidebar.slider(key="d_k").set_value(7).run()
    at.sidebar.text_input(key="sentence").set_value("attention is all you need").run()

    assert not at.exception and not at.error
    assert any("(5 × 7)" in c.value for c in at.caption)


def test_separate_qkv_and_hand_editing_modes():
    at = start()
    at.sidebar.radio(key="qkv_mode").set_value("Separate Q, K and V").run()
    assert not at.exception

    at.sidebar.toggle(key="editable").set_value(True).run()
    assert not at.exception and not at.error
    assert len(at.main.get("dataframe")) == 3  # one editable table each for Q, K and V


def test_masks_add_the_mask_figure():
    at = start()
    before = charts(at)
    at.sidebar.checkbox(key="causal").set_value(True).run()
    at.sidebar.checkbox(key="padded").set_value(True).run()

    assert not at.exception and not at.error
    assert charts(at) == before + 1


@pytest.mark.parametrize("page", PAGES)
def test_empty_sentence_shows_an_error_not_a_crash(page):
    at = start(page)
    at.sidebar.text_input(key="sentence").set_value("   ").run()

    assert not at.exception
    assert "at least one word" in at.error[0].value


def test_too_long_sentence_shows_an_error():
    at = start()
    at.sidebar.text_input(key="sentence").set_value(" ".join(["word"] * 13)).run()

    assert not at.exception
    assert "at most 12" in at.error[0].value


def test_single_token_sentence_works_on_every_page():
    at = start()
    at.sidebar.text_input(key="sentence").set_value("hello").run()
    for page in PAGES:
        at.sidebar.radio(key="page").set_value(page).run()
        assert not at.exception and not at.error, page


def test_multi_head_page_handles_every_head_count():
    at = start("Multi-head attention")
    at.sidebar.select_slider(key="d_model").set_value(12).run()
    assert not at.exception

    for heads in (1, 3, 12):
        at.sidebar.select_slider(key="num_heads_12").set_value(heads).run()
        assert not at.exception and not at.error, heads
        assert at.metric[1].value == str(heads)


BERT_PAGE = "Pretrained BERT (optional)"


def test_bert_page_without_transformers_explains_how_to_install(monkeypatch):
    from attentionlab import pretrained

    monkeypatch.setattr(pretrained, "transformers_available", lambda: False)
    at = start(BERT_PAGE)

    assert not at.exception
    assert "not installed" in at.info[0].value
    assert charts(at) == 0


def test_bert_page_asks_before_downloading(monkeypatch):
    pytest.importorskip("transformers")
    from attentionlab import pretrained

    # Pretend nothing is cached, and fail loudly if anything tries to load a model.
    monkeypatch.delenv("ATTENTIONLAB_LOCAL_MODEL", raising=False)
    monkeypatch.setattr(pretrained, "is_model_cached", lambda name: False)
    monkeypatch.setattr(pretrained, "load_model", lambda *a, **k: pytest.fail("loaded without consent"))
    at = start(BERT_PAGE)

    assert not at.exception
    assert "Nothing is downloaded until you press the button" in at.warning[0].value
    assert at.button(key="bert_download").label == "Download and load the model"
    assert charts(at) == 0
    # With nothing on disk (a fresh hosted deployment) the small model is offered first.
    assert at.sidebar.selectbox(key="bert_model").value == "google/bert_uncased_L-2_H-128_A-2"
    assert "18 MB" in at.warning[0].value


def test_bert_page_starts_on_a_model_that_is_already_on_disk(monkeypatch):
    pytest.importorskip("transformers")
    from attentionlab import pretrained

    def refuse(*args, **kwargs):
        raise pretrained.PretrainedModelError("stub: not loading a real model in this test")

    monkeypatch.delenv("ATTENTIONLAB_LOCAL_MODEL", raising=False)
    monkeypatch.setattr(pretrained, "is_model_cached", lambda name: name == "bert-base-uncased")
    monkeypatch.setattr(pretrained, "load_model", refuse)
    at = start(BERT_PAGE)

    assert not at.exception
    assert at.sidebar.selectbox(key="bert_model").value == "bert-base-uncased"
    assert not at.warning  # no download prompt for a model that is on disk


def test_bert_page_with_a_local_model(monkeypatch, tiny_bert_dir):
    monkeypatch.setenv("ATTENTIONLAB_LOCAL_MODEL", tiny_bert_dir)
    at = start(BERT_PAGE)

    assert not at.exception and not at.error
    # Layers, heads, tokens: [CLS] + 14 word pieces ("didn't" splits into three) + [SEP].
    assert [m.value for m in at.metric[:3]] == ["3", "4", "16"]
    assert charts(at) == 3  # entropy overview, heads grid, single head
    assert "They match" in at.success[0].value  # from-scratch code reproduces the model

    at.slider(key=f"bert_layer_{tiny_bert_dir}").set_value(2).run()
    at.sidebar.text_area(key="bert_sentence").set_value("the dog ran").run()
    assert not at.exception and not at.error
    assert at.metric[2].value == "5"

    at.sidebar.text_area(key="bert_sentence").set_value("").run()
    assert not at.exception
    assert "Type a sentence" in at.error[0].value


def test_masking_page_compares_before_and_after():
    at = start("Masking")
    assert charts(at) == 1  # no mask yet: just the plain weights

    at.sidebar.checkbox(key="causal").set_value(True).run()

    assert not at.exception
    assert charts(at) == 3  # the mask, without it, with it
    assert at.metric[0].value == "15 of 36"  # upper triangle of a 6 x 6
