# rag-lab

A retrieval experimentation lab. Give it a document set and a golden set of questions, and it runs several retrieval pipelines on the same questions, scores them with the same metrics, and recommends the pipeline that fits the client's constraints (quality, context budget, cost, latency).

There is no single best chunker or retriever. The right choice depends on the documents and the questions, so the lab measures it instead of guessing.

> **Status: early, V1 in progress.** The walking skeleton and the retrieval metrics are built and unit tested. Real data, chunkers and retrievers come next (see [Roadmap](#roadmap)). There are no benchmark results yet.

## How it works

```mermaid
flowchart LR
    D[Documents] --> L[Loader + validator]
    G[Golden set<br/>question + doc_id + offsets] --> L
    L --> C[Chunker<br/>strategy under test]
    C --> R[Retriever<br/>BM25, later vector and hybrid]
    R --> B[Budget cut<br/>fixed token budget]
    B --> M[Metrics<br/>recall@k, MRR, precision]
    M --> P[Report and<br/>recommendation]

    classDef det fill:#f59e0b,stroke:#b45309,color:#000
    class L,C,R,B,M,P det
```

Orange means deterministic code. V1 has no LLM steps. Reranking, answer generation and LLM-judged faithfulness are planned for later versions and will be marked separately.

Every stage passes the same typed shapes (`Doc`, `GoldenRow`, `Chunk`, and a `Retriever` protocol in [`types.py`](src/rag_lab/types.py)), so any stage can be swapped without touching the others. Today the loader, chunker and retriever are stubs on two hand-written documents.

## Metrics

All metrics are pure functions in [`metrics.py`](src/rag_lab/metrics.py), tested against hand-computed values.

| Metric | Question it answers | Per question | Notes |
|---|---|---|---|
| recall@k | Did we find the answer at all? | 1 if any top-k chunk hits, else 0 | A passage split across two chunks counts once |
| MRR | How high is the first right chunk? | 1 / rank of the first hit, else 0 | Separates configs with equal recall |
| precision at budget | How much of the context is useful? | golden characters / retrieved characters | Measured after the token-budget cut |

**How a hit is decided.** The golden answer is stored as a span in the original document (`doc_id`, start and end character offsets), not as a chunk. A retrieved chunk is a hit when it comes from the same document and its span overlaps the golden span. That keeps one golden set valid for every chunking strategy, however the chunks are cut.

**Why a fixed token budget.** Larger chunks contain the answer more often just by being larger, so raw recall@k favours them. The lab fills the same number of context tokens for every configuration (whole chunks in rank order, the first chunk that does not fit is truncated), then measures precision on that context.

**Missing results count.** Every average is over the full golden set. A question the retriever skipped or returned nothing for scores 0, so a retriever cannot improve its score by giving up on hard questions.

## Run it

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run rag-lab      # prints recall@2 = 0.667 on the stub data
uv run pytest -q    # 11 tests
```

The stub data is built so the expected recall is 2/3. A broken hit test would print 0.0 and a broken top-k cutoff would print 1.0, so the number itself checks the wiring.

## Design decisions

- **Measure before building components.** The runner and metrics were built first, on stubs, so every real component is judged by them the day it lands.
- **Golden answers anchored to the document.** Offsets into the source text, not chunk IDs or content hashes, which would only match one chunking strategy.
- **Overlap by at least one character counts as a hit** in V1. A minimum overlap share is a planned refinement once chunk sizes are compared.
- **Truncation updates offsets.** A truncated chunk gets a new end computed from token positions, so a golden passage that was cut off no longer counts as a hit.
- **Interim tokenizer.** Tokens are whitespace-separated words until a model tokenizer (tiktoken) is added behind the same function.

## Known limits

- Stub data only: two documents, three questions. No real dataset yet.
- Word-based token counting is an approximation of model tokens.
- Chunkers that overlap neighbouring chunks would count shared golden characters twice in precision. Not an issue for the planned non-overlapping chunkers; to be handled before overlap is tested.
- No statistical comparison between configurations yet (paired counts and bootstrap intervals are planned).

## Roadmap

V1, the thinnest end-to-end version:

1. Walking skeleton with stubs. Done.
2. Retrieval metrics with unit tests. Done.
3. Real data: load the TechQA technical support question set (IBM) into golden rows (document offsets plus a verbatim text check), with a validating loader.
4. Token-sized chunker that keeps offsets, at two chunk sizes.
5. BM25 retriever.
6. Results written as JSONL, a report with paired counts, and a first recommendation.

Later versions add vector and hybrid search, a reranker, a relevance gate that refuses when nothing relevant is found (with false-answer and false-refusal rates), answer generation with citation checks, and eval-gated CI.

## License

MIT. See [LICENSE](LICENSE).
