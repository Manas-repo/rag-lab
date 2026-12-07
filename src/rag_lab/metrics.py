"""Retrieval metrics.

Pure, deterministic functions: retrieved chunks and golden rows in, numbers
out. Each one is unit tested against hand-computed values in
``tests/test_metrics.py``.

Conventions used throughout:

* Spans are character offsets into the source document, half-open:
  [start, end) includes ``start`` and excludes ``end``.
* A chunk is a hit for a question when it comes from the same document
  and its span overlaps the golden passage by at least one character.
* The golden set is the denominator for every average. A question the
  retriever skipped, or returned nothing for, scores 0. It is never
  dropped, because dropping it would reward a retriever for giving up on
  hard questions.
"""

from __future__ import annotations

import re
from dataclasses import replace

from .types import Chunk, GoldenRow

# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

# Interim tokenizer: one token per run of non-whitespace characters.
# It will be replaced by a model tokenizer (tiktoken) behind the same
# token_spans signature, so the budget logic below does not change.
_TOKEN = re.compile(r"\S+")


def token_spans(text: str) -> list[tuple[int, int]]:
    """Return the half-open (start, end) character span of each token in ``text``.

    Spans are relative to ``text``. Returning spans rather than a count lets
    callers map "the first N tokens" back to an exact character position.
    """
    return [m.span() for m in _TOKEN.finditer(text)]


# ---------------------------------------------------------------------------
# Hit test
# ---------------------------------------------------------------------------


def is_hit(chunk: Chunk, row: GoldenRow) -> bool:
    """Return True if ``chunk`` overlaps the golden passage of ``row``.

    Two half-open spans overlap when each starts before the other ends.
    Spans that only touch (one ends where the other starts) share no
    character and are not a hit.
    """
    return chunk.doc_id == row.doc_id and chunk.start < row.end and row.start < chunk.end


def overlap_len(chunk: Chunk, row: GoldenRow) -> int:
    """Return the number of characters ``chunk`` shares with the golden passage.

    The shared part starts at the later of the two starts and ends at the
    earlier of the two ends. When the spans do not overlap that difference is
    negative, so it is clamped to 0. Chunks from another document share 0.

    Example: chunk [50, 150) and golden [100, 200) share [100, 150), so 50.
    """
    if chunk.doc_id != row.doc_id:
        return 0
    shared_start = max(chunk.start, row.start)
    shared_end = min(chunk.end, row.end)
    return max(0, shared_end - shared_start)


# ---------------------------------------------------------------------------
# Rank-based metrics
# ---------------------------------------------------------------------------


def recall_at_k(retrieved: dict[str, list[Chunk]], golden: list[GoldenRow]) -> float:
    """Return the share of golden questions with at least one hit in their chunks.

    ``retrieved`` maps question_id to that question's top-k chunks, best
    first. Each question contributes one yes or no, so a golden passage split
    across two retrieved chunks still counts once and recall never exceeds 1.
    """
    hits = 0
    for row in golden:
        top = retrieved.get(row.question_id, [])
        if any(is_hit(c, row) for c in top):
            hits += 1
    return hits / len(golden)


def mrr(retrieved: dict[str, list[Chunk]], golden: list[GoldenRow]) -> float:
    """Return the mean reciprocal rank of the first hit over the golden set.

    Per question the score is 1 / rank of the first chunk that hits, with
    ranks counted from 1, or 0 when nothing hits. Only the first hit counts:
    later hits (for example the second half of a split passage) add nothing.
    Two configurations with equal recall@k can differ here, because MRR
    rewards placing the right chunk higher.
    """
    total = 0.0
    for row in golden:
        top = retrieved.get(row.question_id, [])
        for rank, chunk in enumerate(top, start=1):
            if is_hit(chunk, row):
                total += 1 / rank
                break
    return total / len(golden)


# ---------------------------------------------------------------------------
# Token budget and precision
# ---------------------------------------------------------------------------


def fit_to_budget(ranked: list[Chunk], budget: int) -> list[Chunk]:
    """Return the context that fits in ``budget`` tokens, in rank order.

    Whole chunks are taken while they fit. The first chunk that does not fit
    is truncated to the tokens that are left, and nothing after it is taken.
    Every configuration is therefore compared on the same amount of context,
    whatever its chunk size, and the retriever's ranking is never reordered.

    A truncated chunk keeps its ``doc_id`` and ``start`` and gets a new
    ``end`` and ``text``. The new end is the character where the last kept
    token ends, taken from ``token_spans``. Token counts and character
    offsets are different units and are never added together; a stale
    ``end`` would let a cut-off golden passage still count as a hit.
    """
    taken: list[Chunk] = []
    left = budget
    for c in ranked:
        if left <= 0:
            # Also covers budget == 0. Without this check, spans[left - 1]
            # below would be spans[-1], the last token, keeping the whole chunk.
            break
        spans = token_spans(c.text)
        if len(spans) <= left:
            taken.append(c)
            left -= len(spans)
        else:
            cut = spans[left - 1][1]  # end of the last token that still fits
            taken.append(replace(c, end=c.start + cut, text=c.text[:cut]))
            break
    return taken


def precision_at_budget(
    retrieved: dict[str, list[Chunk]], golden: list[GoldenRow], budget: int
) -> float:
    """Return the average share of retrieved text that is golden, at a token budget.

    Per question, the ranked chunks are cut with ``fit_to_budget`` and the
    score is golden characters / retrieved characters. Measuring characters
    rather than whole chunks counts the wasted part of a partly relevant
    chunk. The scores are averaged over the golden set.

    An empty context (question skipped, nothing returned, or a zero budget)
    scores 0 and stays in the denominator. Unanswerable questions have no
    golden passage and are not scored here: they belong to refusal metrics.
    """
    total = 0.0
    for row in golden:
        top = retrieved.get(row.question_id, [])
        context = fit_to_budget(top, budget)
        chars = sum(len(c.text) for c in context)
        if chars == 0:
            continue
        golden_chars = sum(overlap_len(c, row) for c in context)
        total += golden_chars / chars
    return total / len(golden)
