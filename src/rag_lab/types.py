"""Data shapes passed between the stages of the lab.

These types are the contracts between stages. Every real component that
replaces a stub (loader, chunker, retriever) accepts and returns exactly
these shapes, so swapping a component never changes the runner or the
metrics.

Offsets are character positions in the original document text, half-open
like Python slices: a span [start, end) covers ``text[start:end]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Doc:
    """One knowledge-base document."""

    doc_id: str
    """Stable identifier. Chunks and golden rows refer back to it."""
    text: str
    """Full document text. All offsets index into this string."""


@dataclass(frozen=True)
class GoldenRow:
    """One evaluation question and the location of its answer.

    The answer is anchored to the source document (``doc_id`` plus character
    offsets), not to a chunk. That keeps the golden set valid for every
    chunking strategy: whatever boundaries a chunker picks, a retrieved chunk
    can be checked against the same span.
    """

    question_id: str
    question: str
    doc_id: str
    start: int
    """First character of the golden passage in the document."""
    end: int
    """One past the last character of the golden passage (exclusive)."""


@dataclass(frozen=True)
class Chunk:
    """One piece of a document, as produced by a chunker.

    Frozen so metrics can never alter a chunk by accident. Derived chunks
    (for example a chunk truncated to a token budget) are new instances.
    """

    chunk_id: str
    doc_id: str
    start: int
    """Where the chunk starts in the document text."""
    end: int
    """One past where the chunk ends in the document text (exclusive)."""
    text: str
    """Always equal to ``doc.text[start:end]``."""


class Retriever(Protocol):
    """Interface every retriever implements.

    Index-time work (building lookups, indexes or embeddings) happens in the
    constructor. ``retrieve`` is the query-time call and returns at most ``k``
    chunks, best first.
    """

    def retrieve(self, query: str, k: int) -> list[Chunk]: ...
