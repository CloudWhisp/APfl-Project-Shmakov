"""Tests for correctness of the API work"""
import importlib
import sys
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


class FakeModel:
    """A lightweight replacement for SentenceTransformer"""



@pytest.fixture
def api_module():
    """Import the API module without loading a real ML model"""
    with patch(
        "sentence_transformers.SentenceTransformer",
        return_value=FakeModel()
    ):
        sys.modules.pop("API.main", None)
        module = importlib.import_module("API.main")

    return module


@pytest.fixture
def client(api_module, tmp_path, monkeypatch):
    """Create a test client with an isolated documents directory"""
    monkeypatch.setattr(api_module, "USER_TEXTS_PATH", tmp_path)

    return TestClient(api_module.app)


def test_ping(client):
    response = client.get("/ping")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_root(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {"message": "API is running"}


def test_upload_pdf(client):
    response = client.post(
        "/upload",
        files=[
            ("files", ("document.pdf", b"PDF content", "application/pdf"))
        ]
    )

    assert response.status_code == 200
    assert response.json() == {
        "uploaded": 1,
        "files": ["document.pdf"]
    }


def test_upload_txt(client):
    response = client.post(
        "/upload",
        files=[
            ("files", ("document.txt", b"Text content", "text/plain"))
        ]
    )

    assert response.status_code == 200
    assert response.json()["uploaded"] == 1


def test_upload_multiple_files(client):
    response = client.post(
        "/upload",
        files=[
            ("files", ("first.txt", b"First document", "text/plain")),
            ("files", ("second.pdf", b"Second document", "application/pdf"))
        ]
    )

    assert response.status_code == 200
    assert response.json()["uploaded"] == 2


def test_upload_unsupported_extension(client):
    response = client.post(
        "/upload",
        files=[
            ("files", ("document.docx", b"Content", "application/octet-stream"))
        ]
    )

    assert response.status_code == 400
    assert "Unsupported file format" in response.json()["detail"]


def test_upload_empty_file(client):
    response = client.post(
        "/upload",
        files=[
            ("files", ("empty.txt", b"", "text/plain"))
        ]
    )

    assert response.status_code == 400
    assert "is empty" in response.json()["detail"]


def test_get_documents(client):
    client.post(
        "/upload",
        files=[
            ("files", ("first.txt", b"First", "text/plain")),
            ("files", ("second.pdf", b"Second", "application/pdf"))
        ]
    )

    response = client.get("/documents")

    assert response.status_code == 200
    assert set(response.json()["documents"]) == {
        "first.txt",
        "second.pdf"
    }


def test_search_success(client, api_module, monkeypatch):
    """Check that the search endpoint returns results"""

    (api_module.USER_TEXTS_PATH / "document.txt").write_text(
        "Some document text.",
        encoding="utf-8"
    )

    class FakeTextLoader:
        def __init__(self, path):
            self.path = path

        @staticmethod
        def load():
            return [("document.txt", "Some document text.")]

    class FakeTextProcessor:
        def __init__(self, model, chunk_size):
            self.model = model
            self.chunk_size = chunk_size

        def split_texts_into_chunks(self, texts):
            pass

        def encode_chunks(self):
            pass

        @staticmethod
        def get_chunks():
            return ["fake chunk"]

    class FakeSearchEngine:
        def __init__(self, model, chunks):
            self.model = model
            self.chunks = chunks

        def build_matrix(self):
            pass

        @staticmethod
        def search(query, top_k):
            _ = query
            _ = top_k
            return [
                ("Империализм как высшая стадия капитализма", 0.15),
                ("Апельсинчики", 0.32)
            ]

    monkeypatch.setattr(api_module, "TextLoader", FakeTextLoader)
    monkeypatch.setattr(api_module, "TextProcessor", FakeTextProcessor)
    monkeypatch.setattr(api_module, "SearchEngine", FakeSearchEngine)

    response = client.post(
        "/search",
        params={"query": "Что-нибудь", "top_k": 2}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["query"] == "Что-нибудь"
    assert data["top_k"] == 2
    assert len(data["results"]) == 2
    assert data["results"][0] == ["Империализм как высшая стадия капитализма", 0.15]


def test_search_empty_query(client):
    response = client.post(
        "/search",
        params={"query": "", "top_k": 2}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Search query cannot be empty"


def test_search_missing_query(client):
    response = client.post(
        "/search",
        params={"top_k": 2}
    )

    assert response.status_code == 422
