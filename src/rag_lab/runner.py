"""Runner: load, chunk, retrieve, score.

Run with ``uv run rag-lab``. With the stub components and k=2 it prints
``recall@2 = 0.667``.
"""

from __future__ import annotations

from .metrics import recall_at_k
from .stubs import StubRetriever, chunk_docs, load_docs, load_golden
from .types import Chunk

K = 2
"""Number of chunks retrieved per question."""


def main() -> None:
    """Run one retrieval configuration over the golden set and print recall@K."""
    docs = load_docs()
    golden = load_golden()
    chunks = chunk_docs(docs)

    # Index time: the retriever builds whatever it needs once, up front.
    retriever = StubRetriever(chunks, golden)

    # Query time: one retrieval per golden question, keyed by question_id.
    retrieved: dict[str, list[Chunk]] = {}
    for row in golden:
        top = retriever.retrieve(row.question, K)
        # A retriever that ignores k would inflate recall@K without anyone
        # noticing, so a contract violation stops the run instead.
        if len(top) > K:
            raise ValueError(f"retriever returned {len(top)} chunks, expected at most {K}")
        retrieved[row.question_id] = top

    print(f"recall@{K} = {recall_at_k(retrieved, golden):.3f}")
