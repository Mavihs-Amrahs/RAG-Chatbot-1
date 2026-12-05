import pytest

from rag_pipeline import (
    split_text,
    split_documents,
    is_comparison_question,
    build_sources,
    create_vector_store,
    normal_search,
    comparison_search,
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


@pytest.fixture
def sample_store():
    chunks = [
        {
            "text": "TCP establishes a connection using SYN SYN-ACK and ACK messages with sequence numbers.",
            "source": "networking.txt",
            "page": 0,
        },
        {
            "text": "TCP congestion control uses a congestion window to regulate unacknowledged network data.",
            "source": "networking.txt",
            "page": 1,
        },
        {
            "text": "Database transactions use ACID properties including atomicity consistency isolation and durability.",
            "source": "database.txt",
            "page": 0,
        },
        {
            "text": "B tree indexes keep database keys sorted and support efficient range queries.",
            "source": "database.txt",
            "page": 1,
        },
    ]
    return create_vector_store(chunks)


def test_tfidf_retrieval_ranks_matching_network_chunk_first(sample_store):
    results = normal_search(
        sample_store,
        "How does TCP establish a connection with SYN and ACK?",
    )

    assert results
    assert results[0]["source"] == "networking.txt"
    assert "SYN" in results[0]["text"]


def test_comparison_retrieval_includes_each_relevant_document(sample_store):
    results = comparison_search(
        sample_store,
        "Compare TCP congestion control and database transactions",
    )

    retrieved_sources = {result["source"] for result in results}

    assert "networking.txt" in retrieved_sources
    assert "database.txt" in retrieved_sources


def test_tfidf_retrieval_returns_no_chunks_for_unrelated_query(sample_store):
    results = normal_search(
        sample_store,
        "What is the capital city of France?",
    )

    assert results == []



def test_broad_comparison_falls_back_to_representative_chunks(sample_store):
    results = comparison_search(
        sample_store,
        "compare both documents",
    )

    retrieved_sources = {result["source"] for result in results}

    assert retrieved_sources == {"networking.txt", "database.txt"}
    assert results
    assert all(result.get("retrieval_fallback") is True for result in results)


def test_comparison_fallback_spreads_samples_across_long_document():
    chunks = [
        {
            "text": f"Unique section number {index} contains content about item {index}.",
            "source": "long-report.pdf",
            "page": index,
        }
        for index in range(30)
    ]
    chunks.extend([
        {
            "text": f"Separate document contains unrelated term {index}.",
            "source": "second-report.pdf",
            "page": index,
        }
        for index in range(30)
    ])
    store = create_vector_store(chunks)

    results = comparison_search(store, "compare both documents")
    long_report_pages = [
        result["page"]
        for result in results
        if result["source"] == "long-report.pdf"
    ]

    assert len(long_report_pages) == 6
    assert long_report_pages[0] == 0
    assert long_report_pages[-1] == 29
