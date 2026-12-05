import pytest

from rag_pipeline import (
    split_text,
    split_documents,
    is_comparison_question,
    build_sources,
)


def test_split_text_returns_empty_for_blank_input():
    assert split_text("   ") == []


def test_split_text_preserves_all_text_with_expected_overlap():
    text = "a" * 1200
    chunks = split_text(text, chunk_size=500, chunk_overlap=100)

    assert len(chunks) == 3
    reconstructed = chunks[0] + chunks[1][100:] + chunks[2][100:]
    assert reconstructed == text


def test_split_documents_preserves_source_and_page():
    documents = [
        {"text": "alpha " * 30, "source": "notes.pdf", "page": 2}
    ]

    chunks = split_documents(documents)

    assert chunks
    assert all(chunk["source"] == "notes.pdf" for chunk in chunks)
    assert all(chunk["page"] == 2 for chunk in chunks)


@pytest.mark.parametrize(
    "question",
    [
        "Compare both reports",
        "What is common between these documents?",
        "Explain the differences",
        "How are A vs B similar?",
    ],
)
def test_comparison_detection(question):
    assert is_comparison_question(question)


@pytest.mark.parametrize(
    "question",
    [
        "What is the project deadline?",
        "Summarize the security section",
        "List the database technologies",
    ],
)
def test_normal_question_is_not_comparison(question):
    assert not is_comparison_question(question)


def test_build_sources_deduplicates_source_page_pairs():
    results = [
        {"source": "a.pdf", "page": 0},
        {"source": "a.pdf", "page": 0},
        {"source": "a.pdf", "page": 1},
        {"source": "b.txt", "page": None},
    ]

    assert build_sources(results) == [
        {"source": "a.pdf", "page": 0},
        {"source": "a.pdf", "page": 1},
        {"source": "b.txt", "page": None},
    ]
