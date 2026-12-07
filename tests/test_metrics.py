"""Unit tests for rag_lab.metrics on small hand-made data.

Every expected value is computed by hand from the data in the test and
written down before the code runs, so the tests check the code against an
independent calculation rather than against itself. Float results are
compared with ``pytest.approx``.
"""

from __future__ import annotations

import pytest

from rag_lab.metrics import (
    fit_to_budget,
    is_hit,
    mrr,
    overlap_len,
    precision_at_budget,
    recall_at_k,
    token_spans,
)
from rag_lab.types import Chunk, GoldenRow

# --- Builders -------------------------------------------------------------------


def ch(cid: str, doc: str, start: int, end: int, text: str | None = None) -> Chunk:
    """Build a Chunk. Without ``text``, use filler of matching length (one token)."""
    return Chunk(cid, doc, start, end, text if text is not None else "x" * (end - start))


def words(cid: str, doc: str, start: int, text: str) -> Chunk:
    """Build a Chunk from real words, with ``end`` derived from the text length."""
    return Chunk(cid, doc, start, start + len(text), text)


def row(qid: str, doc: str, start: int, end: int) -> GoldenRow:
    """Build a GoldenRow. The question text is irrelevant to the metrics."""
    return GoldenRow(qid, f"question {qid}", doc, start, end)


# --- Tokenizer ------------------------------------------------------------------


def test_token_spans_gives_word_positions():
    # "ab" covers characters 0-1, the space is 2, "cde" covers 3-5.
    # As half-open spans: (0, 2) and (3, 6).
    assert token_spans("ab cde") == [(0, 2), (3, 6)]


# --- Shared data: three questions, k = 2 ------------------------------------
#
# Golden passages:  q1 d1 [10, 20)   q2 d1 [40, 60)   q3 d2 [0, 10)
#
#   q1: rank 1 miss (d1 [30, 40), after the passage), rank 2 hit (d1 [10, 30))
#   q2: rank 1 hit  (d1 [35, 50)), rank 2 hit (d1 [50, 65)): split passage
#   q3: rank 1 miss (d1 [0, 10), wrong doc), rank 2 miss (d2 [20, 30), no overlap)
#
# Expected: recall@2 = (1 + 1 + 0) / 3 = 2/3
#           MRR      = (1/2 + 1/1 + 0) / 3 = 1.5 / 3 = 0.5


def three_questions() -> tuple[dict[str, list[Chunk]], list[GoldenRow]]:
    """Return fresh (retrieved, golden) data for the table above.

    A function rather than a module constant, so a test that mutates its
    copy cannot affect another test."""
    golden = [row("q1", "d1", 10, 20), row("q2", "d1", 40, 60), row("q3", "d2", 0, 10)]
    retrieved = {
        "q1": [ch("a", "d1", 30, 40), ch("b", "d1", 10, 30)],
        "q2": [ch("c", "d1", 35, 50), ch("d", "d1", 50, 65)],
        "q3": [ch("e", "d1", 0, 10), ch("f", "d2", 20, 30)],
    }
    return retrieved, golden


# --- recall@k and MRR -------------------------------------------------------


def test_recall_counts_each_question_once():
    # q2 has two hits but counts once (any per question), so recall is 2/3, not 1.0.
    retrieved, golden = three_questions()
    assert recall_at_k(retrieved, golden) == pytest.approx(2 / 3)


def test_mrr_uses_first_hit_rank_from_one():
    # q1 first hit at rank 2 -> 1/2; q2 at rank 1 -> 1 (its rank-2 hit is ignored);
    # q3 no hit -> 0.  (0.5 + 1 + 0) / 3 = 0.5
    # Guards against ranks from 0 (q2 would divide by zero) and against
    # summing every hit (q2 would add 1.5).
    retrieved, golden = three_questions()
    assert mrr(retrieved, golden) == pytest.approx(0.5)


def test_mrr_missing_question_scores_zero():
    # The retriever skipped q2 entirely. q1 = 0.5, q2 = 0, q3 = 0.
    # Still divided by all 3 golden questions: 0.5 / 3 = 1/6.
    retrieved, golden = three_questions()
    del retrieved["q2"]
    assert mrr(retrieved, golden) == pytest.approx(1 / 6)


# --- overlap length -----------------------------------------------------------


def test_overlap_len_cases():
    g = row("q", "d1", 10, 20)                # golden passage d1 [10, 20), 10 characters
    # shared = min(ends) - max(starts), clamped at 0
    assert overlap_len(ch("p", "d1", 5, 15), g) == 5    # chunk hangs off the left: [10, 15)
    assert overlap_len(ch("p", "d1", 12, 25), g) == 8   # chunk hangs off the right: [12, 20)
    assert overlap_len(ch("p", "d1", 0, 30), g) == 10   # golden inside chunk: all 10
    assert overlap_len(ch("p", "d1", 12, 18), g) == 6   # chunk inside golden: the chunk's 6
    assert overlap_len(ch("p", "d1", 10, 20), g) == 10  # exactly equal (boundaries included)
    assert overlap_len(ch("p", "d1", 0, 10), g) == 0    # touching: end 10 is exclusive
    assert overlap_len(ch("p", "d1", 0, 5), g) == 0     # far apart: raw gap 5 - 10 = -5, clamped
    assert overlap_len(ch("p", "d2", 10, 20), g) == 0   # same span, different doc


# --- budget cut -----------------------------------------------------------------
#
# Three 5-word chunks. Spans of C's text (positions inside C.text):
#   index 0 "alpha" (0, 5)   1 "beta" (6, 10)   2 "gamma" (11, 16)
#         3 "delta" (17, 22) 4 "epsilon" (23, 30)

A = "one two three four five"
B = "six seven eight nine ten"
C = "alpha beta gamma delta epsilon"


def test_fit_to_budget_takes_whole_chunks_that_fit():
    a, b = words("a", "d1", 0, A), words("b", "d1", 100, B)
    # Budget 20 > 10 tokens in total: both come back unchanged.
    assert fit_to_budget([a, b], 20) == [a, b]
    # Budget 10 is filled exactly by a and b; c must NOT be taken (left is 0).
    c = words("c", "d1", 200, C)
    assert fit_to_budget([a, b, c], 10) == [a, b]


def test_fit_to_budget_truncates_first_chunk_that_does_not_fit():
    a, b = words("a", "d1", 0, A), words("b", "d1", 100, B)
    c = words("c", "d1", 200, C)
    d = words("d", "d1", 300, A)              # after the cut: must not be taken
    # Budget 12: a takes 5 (left 7), b takes 5 (left 2), c is cut to 2 tokens.
    # Cut = end of token number 2 = spans[1][1] = 10 ("beta" ends at 10).
    # New end = 200 + 10 = 210; new text = C[:10] = "alpha beta".
    got = fit_to_budget([a, b, c, d], 12)
    assert got == [a, b, Chunk("c", "d1", 200, 210, "alpha beta")]


def test_fit_to_budget_zero_budget_takes_nothing():
    # With left = 0, spans[left - 1] would be spans[-1] (the last token)
    # and the whole chunk would be kept.
    assert fit_to_budget([words("c", "d1", 200, C)], 0) == []


# --- precision at a budget --------------------------------------------------------


def test_precision_at_budget_counts_characters():
    # Golden d1 [100, 200). A d1 [50, 150) shares 50, B d1 [150, 250) shares 50,
    # C d2 [100, 200) shares 0.  (50 + 50 + 0) / 300 = 1/3.
    # Filler text is one token per chunk, so budget 10 takes all three.
    golden = [row("q1", "d1", 100, 200)]
    retrieved = {"q1": [ch("A", "d1", 50, 150), ch("B", "d1", 150, 250), ch("C", "d2", 100, 200)]}
    assert precision_at_budget(retrieved, golden, 10) == pytest.approx(1 / 3)


def test_precision_empty_context_scores_zero_and_still_counts():
    # q1 retrieves exactly its passage: 1.0.
    # q2 was skipped: 0, and it stays in the denominator. (1.0 + 0) / 2 = 0.5.
    # If skipped questions were dropped, this would wrongly be 1.0.
    golden = [row("q1", "d1", 0, 10), row("q2", "d1", 20, 30)]
    retrieved = {"q1": [ch("a", "d1", 0, 10)]}
    assert precision_at_budget(retrieved, golden, 10) == pytest.approx(0.5)
    # Budget 0: every context is empty, so precision is 0, not a divide-by-zero crash.
    assert precision_at_budget(retrieved, golden, 0) == 0.0


# --- Truncation must update offsets -------------------------------------------------


def test_truncation_removes_false_hit():
    # "reset the admin password" at d1 [100, 124). Golden passage = "password",
    # spans (16, 24) inside the text, so d1 [116, 124).
    chunk = words("c", "d1", 100, "reset the admin password")
    g = row("q", "d1", 116, 124)
    assert is_hit(chunk, g)                   # before the cut: a hit
    # Budget 3 keeps "reset the admin": cut = spans[2][1] = 15, new end 115.
    (cut,) = fit_to_budget([chunk], 3)        # exactly one chunk expected
    assert cut.end == 115
    assert not is_hit(cut, g)                 # after the cut: no longer a hit
