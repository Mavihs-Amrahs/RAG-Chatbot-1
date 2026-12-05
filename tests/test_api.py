from fastapi.testclient import TestClient

import backend.main as api


client = TestClient(api.app)


def setup_function():
    api.knowledge_bases.clear()


def test_status_requires_session_header():
    response = client.get("/status")
    assert response.status_code == 400


def test_status_is_isolated_by_session():
    response = client.get("/status", headers={"X-Session-ID": "session-a"})

    assert response.status_code == 200
    assert response.json() == {
        "ready": False,
        "documents": [],
        "document_count": 0,
        "chunk_count": 0,
    }


def test_query_rejects_blank_question():
    response = client.post(
        "/query",
        headers={"X-Session-ID": "session-a"},
        json={"question": "   "},
    )

    assert response.status_code == 400


def test_query_requires_uploaded_documents():
    response = client.post(
        "/query",
        headers={"X-Session-ID": "session-a"},
        json={"question": "What does the document say?"},
    )

    assert response.status_code == 400


def test_reset_only_clears_current_session(monkeypatch):
    fake_store = {"index": object(), "chunks": [], "vectors": []}
    api.knowledge_bases["session-a"] = {
        "vector_store": fake_store,
        "chunks": [],
        "documents": ["a.txt"],
    }
    api.knowledge_bases["session-b"] = {
        "vector_store": fake_store,
        "chunks": [],
        "documents": ["b.txt"],
    }

    response = client.post(
        "/reset",
        headers={"X-Session-ID": "session-a"},
    )

    assert response.status_code == 200
    assert "session-a" not in api.knowledge_bases
    assert "session-b" in api.knowledge_bases
