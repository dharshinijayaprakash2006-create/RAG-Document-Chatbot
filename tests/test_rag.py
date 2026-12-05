import pytest
from fastapi.testclient import TestClient

from backend.text_splitter import split_pages
from backend.document_loader import load_pdf
from backend import rag_workflow
from backend.main import app

client = TestClient(app)


def test_splitter_makes_overlapping_chunks():
    pages = [{"page": 1, "text": "Java is a language. " * 200}]
    chunks = split_pages(pages, chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(c["page"] == 1 for c in chunks)
    assert all(len(c["text"]) <= 300 for c in chunks)


def test_bad_pdf_is_rejected(tmp_path):
    bad = tmp_path / "fake.pdf"
    bad.write_text("this is not a pdf")
    with pytest.raises(ValueError):
        load_pdf(str(bad))


def test_home_endpoint():
    r = client.get("/")
    assert r.status_code == 200


def test_non_pdf_upload_rejected():
    r = client.post("/upload", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_workflow_no_chunks_gives_fallback(monkeypatch):
    monkeypatch.setattr(rag_workflow, "retrieve", lambda q, k=4, source=None: [])
    graph = rag_workflow.build_graph()
    result = graph.invoke({"question": "x", "source": None, "chunks": [], "answer": ""})
    assert "could not find" in result["answer"].lower()


def test_workflow_with_chunks_calls_llm(monkeypatch):
    fake = [{"text": "Overloading means same name, different parameters.",
             "source": "a.pdf", "page": 1, "distance": 0.2}]
    monkeypatch.setattr(rag_workflow, "retrieve", lambda q, k=4, source=None: fake)
    monkeypatch.setattr(rag_workflow, "call_llm", lambda p: "FAKE ANSWER")
    graph = rag_workflow.build_graph()
    result = graph.invoke({"question": "x", "source": None, "chunks": [], "answer": ""})
    assert result["answer"] == "FAKE ANSWER"
