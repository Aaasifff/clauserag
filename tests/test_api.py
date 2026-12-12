import pytest
from fastapi.testclient import TestClient

from app import api, llm
from app.vectorstore import VectorStore


@pytest.fixture
def client(tmp_path, monkeypatch):
    store = VectorStore(
        tmp_path,
        embed_documents=lambda texts: [[1.0, 0.0] for _ in texts],
        embed_query=lambda text: [1.0, 0.0],
    )
    monkeypatch.setattr(llm, "answer", lambda question, results: f"from {results[0]['doc_name']}")
    api.app.dependency_overrides[api.get_store] = lambda: store
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def upload(client, name="lease.txt", content=b"1. Rent\nAED 5,000 a month."):
    return client.post("/documents", files={"file": (name, content)})


def test_upload_then_ask(client):
    assert upload(client).json() == {"document": "lease.txt", "clauses": 1}
    reply = client.post("/ask", json={"question": "What is the rent?"}).json()
    assert reply["answer"] == "from lease.txt"
    assert reply["sources"][0]["page"] == 1


def test_asking_without_documents_is_404(client):
    assert client.post("/ask", json={"question": "What is the rent?"}).status_code == 404


def test_unreadable_and_oversized_files_are_rejected(client, monkeypatch):
    assert upload(client, "photo.png").status_code == 422
    assert upload(client, content=b" ").status_code == 422
    monkeypatch.setattr(api, "MAX_BYTES", 5)
    assert upload(client).status_code == 413


def test_upload_name_cannot_leave_the_folder(client):
    assert upload(client, "..\\..\\evil.txt").json()["document"] == "evil.txt"
