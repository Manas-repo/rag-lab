"""Stub loader, chunker and retriever for the walking skeleton.

Small hand-written data with a known answer. With k=2 the runner must print
``recall@2 = 0.667``: two of three questions have their golden chunk in the
top 2. The expected value is deliberately neither 0 nor 1, so it proves both
the hit test (0.0 would mean the hit test is broken) and the top-k cutoff
(1.0 would mean the cutoff is broken).

Each stub is replaced by a real component in a later step, behind the same
signature: the loaders by the TechQA loader, ``chunk_docs`` by a token-sized
chunker, ``StubRetriever`` by BM25.
"""

from __future__ import annotations

from .types import Chunk, Doc, GoldenRow

D1_TEXT = (
    "DB2 backup fails with SQL2062N when the target disk is full. "
    "Free disk space on the target and run the backup again."
)
D2_TEXT = (
    "To reset a WebSphere admin password, run the password reset script. "
    "Restart the application server after the reset completes."
)


def _span(text: str, passage: str) -> tuple[int, int]:
    """Return the half-open (start, end) of ``passage`` inside ``text``.

    Offsets are found by search rather than counted by hand, which rules out
    off-by-one errors in the fixture data. Raises if the passage is missing.
    """
    start = text.find(passage)
    if start == -1:
        raise ValueError(f"passage not found: {passage!r}")
    return start, start + len(passage)


def load_docs() -> list[Doc]:
    """Return two hand-written documents."""
    return [Doc("d1", D1_TEXT), Doc("d2", D2_TEXT)]


def load_golden() -> list[GoldenRow]:
    """Return three questions, each answered by a passage inside one sentence."""
    rows = [
        ("q1", "Why does my DB2 backup fail with SQL2062N?", "d1", D1_TEXT,
         "SQL2062N when the target disk is full"),
        ("q2", "How do I fix a DB2 backup that failed for disk space?", "d1", D1_TEXT,
         "Free disk space on the target"),
        ("q3", "What do I do after resetting the WebSphere password?", "d2", D2_TEXT,
         "Restart the application server"),
    ]
    golden = []
    for qid, question, doc_id, text, passage in rows:
        start, end = _span(text, passage)
        golden.append(GoldenRow(qid, question, doc_id, start, end))
    return golden


def chunk_docs(docs: list[Doc]) -> list[Chunk]:
    """Return one chunk per sentence for the two stub documents.

    Takes ``docs`` to match the real chunker's signature.
    """
    text_of = {d.doc_id: d.text for d in docs}
    pieces = [
        ("c1", "d1", "DB2 backup fails with SQL2062N when the target disk is full."),
        ("c2", "d1", "Free disk space on the target and run the backup again."),
        ("c3", "d2", "To reset a WebSphere admin password, run the password reset script."),
        ("c4", "d2", "Restart the application server after the reset completes."),
    ]
    chunks = []
    for chunk_id, doc_id, sentence in pieces:
        start, end = _span(text_of[doc_id], sentence)
        chunks.append(Chunk(chunk_id, doc_id, start, end, sentence))
    return chunks


class StubRetriever:
    """Retriever with a fixed ranking per question, chosen so recall@2 = 2/3.

        q1 -> c1 (correct), c3, c4    hit at rank 1
        q2 -> c3, c2 (correct), c4    hit at rank 2
        q3 -> c1, c2, c4 (correct)    correct chunk at rank 3, a miss at k=2

    It knows the questions in advance, which a real retriever never does.
    It exists only to exercise the runner and the metrics end to end.
    """

    def __init__(self, chunks: list[Chunk], golden: list[GoldenRow]) -> None:
        self._by_id = {c.chunk_id: c for c in chunks}
        order = {"q1": ["c1", "c3", "c4"], "q2": ["c3", "c2", "c4"], "q3": ["c1", "c2", "c4"]}
        self._ranking = {g.question: order[g.question_id] for g in golden}

    def retrieve(self, query: str, k: int) -> list[Chunk]:
        ranked = [self._by_id[i] for i in self._ranking[query]]
        return ranked[:k]
