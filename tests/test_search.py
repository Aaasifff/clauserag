import pytest

from app import llm
from app.ingestion import Chunk
from app.vectorstore import VectorStore, keyword_scores

# Fake embeddings with very different lengths: only cosine distance ranks them correctly.
VECTORS = {"payment": [300.0, 0.0], "notice": [0.0, 2.0], "both": [10.0, 10.0]}


@pytest.fixture
def store(tmp_path):
    return VectorStore(
        tmp_path,
        embed_documents=lambda texts: [VECTORS[text.split()[0]] for text in texts],
        embed_query=lambda text: [1.0, 0.0] if "pay" in text else [0.0, 1.0],
    )


def add(store, name, *texts):
    store.add_document([Chunk(text, name, n + 1, n) for n, text in enumerate(texts)])


def test_search_uses_cosine_similarity(store):
    add(store, "a.txt", "payment terms", "notice period", "both topics")
    results = store.search("pay")
    assert [r["text"] for r in results] == ["payment terms", "both topics", "notice period"]
    assert results[0]["score"] == pytest.approx(0.75, abs=0.01)  # no keyword match: 0.75 * 1


def test_keyword_match_adds_a_quarter(store):
    add(store, "a.txt", "notice period", "payment terms")
    assert store.search("notice")[0]["score"] == pytest.approx(1.0, abs=0.01)


def test_search_can_be_limited_to_one_document(store):
    add(store, "a.txt", "payment terms")
    add(store, "b.txt", "payment rules")
    assert {r["doc_name"] for r in store.search("pay", doc_names=["b.txt"])} == {"b.txt"}


def test_indexing_again_replaces_the_old_version(store):
    add(store, "a.txt", "payment terms", "notice period")
    add(store, "a.txt", "payment changed")
    assert [r["text"] for r in store.search("pay")] == ["payment changed"]


def test_empty_store_returns_nothing(store):
    assert store.search("pay") == []


def test_keyword_scores_ignore_plurals_and_common_words():
    texts = ["Invoices are due in 45 days", "The term is 24 months"]
    assert keyword_scores("the invoice", texts) == [1.0, 0.0]
    assert keyword_scores("what is the", texts) == [0.0, 0.0]


def test_prompt_labels_each_excerpt_for_citation():
    result = {"doc_name": "a.pdf", "page": 3, "text": "60 days", "score": 1.0}
    system, user = llm.build_messages("How much notice?", [result])
    assert "[a.pdf, p.3]\n60 days" in user["content"]
    assert llm.REFUSAL in system["content"]
