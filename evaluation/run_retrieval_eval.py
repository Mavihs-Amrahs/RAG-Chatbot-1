"""Run a reproducible retrieval-only benchmark on a small synthetic corpus.

This measures retrieval/source coverage and local TF-IDF vectorization + sparse cosine-similarity query latency.
It does not evaluate Groq answer quality or end-to-end API latency.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_pipeline import create_vector_store, search_documents, split_documents  # noqa: E402


CORPUS = [
    {
        "text": """
Computer networking uses packet switching to move data across interconnected networks.
Routers inspect destination IP prefixes and forward packets using routing tables.
On a local area network, Address Resolution Protocol (ARP) maps an IPv4 address to a
link-layer MAC address. A host broadcasts an ARP request and the owner of the address
replies with its hardware address.

TCP establishes a reliable connection with a three-way handshake. The client sends SYN,
the server responds with SYN-ACK, and the client completes the handshake with ACK.
Sequence numbers and acknowledgements help detect missing or duplicated data. TCP uses
a congestion window to control how much unacknowledged data can be in flight. Congestion
control reduces the sending rate when the network shows signs of congestion and increases
it cautiously when the path is stable.

DNS resolution translates a human-readable domain name into an IP address. A recursive
resolver can consult cached records, contact authoritative name servers, and return the
result with a time-to-live value. Caching reduces repeated lookups and lowers latency.
Network availability is also improved by redundant paths, routing convergence, and
monitoring packet loss, latency, and throughput.
""",
        "source": "networking.txt",
        "page": 0,
    },
    {
        "text": """
A relational database stores data in tables made up of rows and columns. A primary key
uniquely identifies each row. A foreign key references a key in another table and helps
preserve referential integrity between related records.

Database normalization organizes attributes and relations to reduce duplicated data and
avoid insertion, update, and deletion anomalies. First, second, and third normal forms
apply progressively stronger rules to dependencies between attributes. Appropriate
normalization makes updates more consistent, although analytical systems sometimes use
denormalization to reduce read-time joins.

A database transaction groups operations into one logical unit. ACID means atomicity,
consistency, isolation, and durability. Atomicity means either all transaction changes
commit or none do. Durability means committed changes survive a crash. Isolation controls
how concurrent transactions observe one another.

A B+ tree index keeps keys in sorted order and links leaf nodes, making equality and
range lookups efficient. A query planner estimates the cost of possible execution plans
and may choose an index scan instead of a full table scan. Indexes improve selected reads
but consume storage and add work to inserts, updates, and deletes, so they should match
the application's query patterns.
""",
        "source": "database.txt",
        "page": 0,
    },
    {
        "text": """
Application security protects confidentiality, integrity, and availability. The principle
of least privilege gives each user, process, or service only the permissions required for
its task. Authorization checks should be enforced by the server for each protected action.
Audit logs record important access and administrative events.

AES is a symmetric encryption algorithm: the same secret key is used to encrypt and
decrypt data. Encryption protects the confidentiality of stored or transmitted content,
but key generation, storage, rotation, and access control must also be handled securely.
A cryptographic hash is one-way and is not a substitute for encryption.

Passwords should not be stored in plaintext. A password-hashing function such as Argon2,
bcrypt, or scrypt derives a verifier using a unique random salt and a deliberately
expensive computation. A salt prevents identical passwords from producing identical
stored hashes and makes precomputed rainbow-table attacks less useful.

TLS protects data in transit. During the handshake, the server presents a certificate
that binds its identity to a public key. The client validates the certificate chain and
hostname before establishing encrypted session keys. Multi-factor authentication combines
independent factors, such as a password and a hardware security key or authenticator,
to reduce the risk of account takeover when one factor is compromised.
""",
        "source": "security.txt",
        "page": 0,
    },
]


def percentile(values: list[float], quantile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), quantile))


def main() -> None:
    dataset_path = ROOT / "evaluation" / "dataset.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = dataset["cases"]

    documents = split_documents(CORPUS)
    build_started = time.perf_counter()
    vector_store = create_vector_store(documents)
    index_build_seconds = time.perf_counter() - build_started

    measurements = []
    for case in cases:
        started = time.perf_counter()
        results = search_documents(vector_store, case["question"])
        elapsed_ms = (time.perf_counter() - started) * 1000

        expected = set(case["expected_sources"])
        top_five = results[:5]
        top_five_sources = {item["source"] for item in top_five}
        retrieved_sources = {item["source"] for item in results}

        first_relevant_rank = next(
            (
                rank
                for rank, item in enumerate(top_five, start=1)
                if item["source"] in expected
            ),
            None,
        )
        reciprocal_rank = (
            1.0 / first_relevant_rank if first_relevant_rank is not None else 0.0
        )
        is_comparison = len(expected) > 1
        comparison_coverage = (
            len(expected.intersection(retrieved_sources)) / len(expected)
            if is_comparison
            else None
        )

        measurements.append(
            {
                "id": case["id"],
                "question": case["question"],
                "expected_sources": sorted(expected),
                "retrieved_sources_top5": sorted(top_five_sources),
                "retrieved_sources_all": sorted(retrieved_sources),
                "hit_at_5": bool(expected.intersection(top_five_sources)),
                "reciprocal_rank_at_5": reciprocal_rank,
                "comparison_document_coverage": comparison_coverage,
                "retrieval_latency_ms": round(elapsed_ms, 3),
            }
        )

    single_doc_cases = [
        row for row in measurements if len(row["expected_sources"]) == 1
    ]
    comparison_cases = [
        row for row in measurements if len(row["expected_sources"]) > 1
    ]
    latencies = [row["retrieval_latency_ms"] for row in measurements]

    report = {
        "benchmark": "synthetic document retrieval benchmark",
        "num_cases": len(measurements),
        "num_single_document_cases": len(single_doc_cases),
        "num_comparison_cases": len(comparison_cases),
        "index_build_seconds": round(index_build_seconds, 3),
        "single_document_hit_rate_at_5": round(
            statistics.mean(row["hit_at_5"] for row in single_doc_cases), 4
        ) if single_doc_cases else None,
        "single_document_mrr_at_5": round(
            statistics.mean(row["reciprocal_rank_at_5"] for row in single_doc_cases), 4
        ) if single_doc_cases else None,
        "comparison_document_coverage": round(
            statistics.mean(
                row["comparison_document_coverage"] for row in comparison_cases
            ), 4
        ) if comparison_cases else None,
        "retrieval_latency_ms_p50": round(statistics.median(latencies), 3),
        "retrieval_latency_ms_p95": round(percentile(latencies, 95), 3),
        "note": (
            "Retrieval-only benchmark. Latency covers local query embedding and FAISS "
            "search after index construction; it excludes Groq generation, network time, "
            "and Streamlit/API overhead. The corpus is synthetic and small."
        ),
        "cases": measurements,
    }

    output_dir = ROOT / "evaluation" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "latest.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps({key: value for key, value in report.items() if key != "cases"}, indent=2))
    print(f"\nDetailed per-question results: {output_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
