from uuid import UUID

import pytest
from fastapi.testclient import TestClient

import backend.main as api


SESSION_A = "10000000-0000-4000-8000-000000000001"
SESSION_B = "20000000-0000-4000-8000-000000000002"

client = TestClient(api.app)


def setup_function():
    api.knowledge_bases.clear()


def test_status_requires_session_header():
    response = client.get("/status")
    assert response.status_code == 400


def test_status_rejects_non_uuid_session_id():
    response = client.get(
        "/status",
        headers={"X-Session-ID": "not-a-uuid"},
    )
    assert response.status_code == 400


def test_status_returns_empty_state_for_new_session():
    response = client.get(
        "/status",
        headers={"X-Session-ID": SESSION_A},
    )

    assert response.status_code == 200
    assert response.json() == {
        "ready": False,
        "documents": [],
        "document_count": 0,
        "chunk_count": 0,
    }


def test_status_isolated_by_session():
    fake_store = {"index": object(), "chunks": [], "vectors": []}
    api.knowledge_bases[SESSION_A] = {
        "vector_store": fake_store,
        "chunks": [{"text": "hello"}],
        "documents": ["a.txt"],
    }

    response_a = client.get(
        "/status",
        headers={"X-Session-ID": SESSION_A},
    )
    response_b = client.get(
        "/status",
        headers={"X-Session-ID": SESSION_B},
    )

    assert response_a.json()["documents"] == ["a.txt"]
    assert response_a.json()["ready"] is True
    assert response_b.json()["documents"] == []
    assert response_b.json()["ready"] is False


def test_query_rejects_blank_question():
    response = client.post(
        "/query",
        headers={"X-Session-ID": SESSION_A},
        json={"question": "   "},
    )

    assert response.status_code == 400


def test_query_requires_uploaded_documents():
    response = client.post(
        "/query",
        headers={"X-Session-ID": SESSION_A},
        json={"question": "What does the document say?"},
    )

    assert response.status_code == 400


def test_reset_only_clears_current_session():
    fake_store = {"index": object(), "chunks": [], "vectors": []}
    api.knowledge_bases[SESSION_A] = {
        "vector_store": fake_store,
        "chunks": [],
        "documents": ["a.txt"],
    }
    api.knowledge_bases[SESSION_B] = {
        "vector_store": fake_store,
        "chunks": [],
        "documents": ["b.txt"],
    }

    response = client.post(
        "/reset",
        headers={"X-Session-ID": SESSION_A},
    )

    assert response.status_code == 200
    assert SESSION_A not in api.knowledge_bases
    assert SESSION_B in api.knowledge_bases


def test_session_ids_are_normalized():
    upper_uuid = SESSION_A.upper()
    assert api.get_session_id(upper_uuid) == str(UUID(SESSION_A))
