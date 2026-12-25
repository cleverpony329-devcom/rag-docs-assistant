import pytest

from rag_docs.evaluate import Item, evaluate
from rag_docs.search import BM25, Index, fuse, tokenize


def test_tokenize_splits_identifiers():
    assert tokenize("HTTPException") == ["httpexception", "http", "exception"]
    assert tokenize("response_model") == ["response_model", "response", "model"]


def test_bm25_prefers_rare_words():
    scores = BM25(["the the cat", "the dog", "the bird"]).scores("the dog")
    assert scores.argmax() == 1


def test_fuse_rewards_agreement():
    assert fuse([[1, 2, 3], [2, 4, 1]])[0] == 2


@pytest.mark.parametrize("mode", ["keyword", "vector", "hybrid"])
def test_search_modes(index, mode):
    assert index.search("large UploadFile uploads", k=1, mode=mode)[0].page == "files.md"


def test_keyword_search_without_a_match_is_empty(index):
    assert index.search("zebra", mode="keyword") == []


def test_save_and_load(index, embedder, tmp_path):
    index.save(tmp_path / "saved")
    loaded = Index.load(tmp_path / "saved", embedder)
    assert loaded.chunks == index.chunks
    assert loaded.search("cors") == index.search("cors")


def test_empty_index_is_rejected(embedder):
    with pytest.raises(ValueError, match="no text"):
        Index.build([], embedder)


def test_evaluate(index):
    items = [Item("a", "UploadFile", ("files.md",)), Item("b", "UploadFile", ("cors.md",))]
    keyword = evaluate(index, items)[0]
    assert (keyword.hit_1, keyword.hit_5, keyword.mrr_10) == (0.5, 0.5, 0.5)
    assert keyword.missed == ("b",)
    with pytest.raises(ValueError, match="gone.md"):
        evaluate(index, [Item("c", "x", ("gone.md",))])
