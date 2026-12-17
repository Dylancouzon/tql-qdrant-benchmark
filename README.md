# tQL vs. cross-encoder reranking in Qdrant

A reproducible benchmark of **transformer Query Likelihood (tQL)** from
[Jedidi et al., "Query Likelihood, Three Decades Later" (arXiv:2612.25077)](https://arxiv.org/abs/2612.25077)
inside a modern Qdrant hybrid search stack, compared with a state-of-the-art supervised reranker.

**Question:** does "Qdrant hybrid + tQL" compete with "Qdrant hybrid + best FastEmbed reranker"?

**Short answer:** no. The supervised cross-encoder (`BAAI/bge-reranker-v2-m3`) wins by 6 to 8.5 nDCG@10 points,
and the gap is statistically significant. The interesting finding is the other half of the paper: **RM3-tQL query
expansion is a strong, label-free upgrade for the sparse leg**. It beats tuned dense + BM25 hybrid search by 6 points
without any reranker.

## Results

BEIR TREC-COVID: 171,332 documents, 50 queries with deep graded judgments. Rerankers score the top 100 candidates.

| # | Pipeline | nDCG@10 | R@100 |
|---|---|---:|---:|
| 1 | BM25 (`Qdrant/bm25`, IDF modifier) | 0.644 | 0.125 |
| 2 | Dense (`granite-embedding-small-english-r2`) | 0.645 | 0.132 |
| 3 | Hybrid RRF (1 + 2, Qdrant Query API) | 0.678 | 0.140 |
| 4 | **Hybrid → `bge-reranker-v2-m3`** (baseline) | **0.801** | 0.140 |
| 5 | Hybrid → tQL reranker | 0.716 | 0.140 |
| 6 | BM25 → tQL reranker | 0.770 | 0.125 |
| 7 | BM25 + RM3-tQL (expansion only, no reranker) | 0.739 | 0.143 |
| 8 | Hybrid (dense, BM25 + RM3-tQL) | 0.729 | 0.149 |
| 9 | Hybrid (dense, BM25 + RM3-tQL) → tQL (full paper pipeline) | 0.724 | 0.149 |

Paired randomization test on per-query nDCG@10 (20k permutations, `results/significance.txt`):

| Comparison | Δ nDCG@10 | Wins / ties / losses | p |
|---|---:|---|---:|
| bge (4) vs. tQL reranker (5) | +0.085 | 33 / 2 / 15 | 0.003 |
| bge (4) vs. full tQL pipeline (9) | +0.078 | 32 / 2 / 16 | 0.007 |
| bge (4) vs. BM25 + RM3-tQL (7) | +0.062 | 34 / 1 / 15 | 0.005 |
| BM25 + RM3-tQL (7) vs. hybrid (3) | +0.061 | 32 / 2 / 16 | 0.023 |
| tQL reranker (5) vs. hybrid (3) | +0.038 | 29 / 1 / 20 | 0.196 |

Check against the paper's TREC-COVID numbers (Anserini BM25 first stage): BM25 + RM3-tQL 0.721 (ours 0.739),
BM25 → tQL 0.739 (ours 0.770). Our numbers are slightly higher, which is consistent with a stronger BM25 baseline
(0.644 vs. 0.595). The reproduction is faithful.

### Takeaways

1. **For reranking, use a supervised cross-encoder.** tQL is unsupervised by design (a pure next-token LM, no
   relevance labels). The paper itself shows it trails supervised rerankers, and in a Qdrant hybrid stack the gap is
   about 8.5 points.
2. **tQL prefers lexical candidate lists.** tQL reranking BM25 candidates (0.770) beats tQL reranking hybrid
   candidates (0.716). Dense-only candidates that are relevant but share few words with the query get low query
   likelihood. A cross-encoder does not have this problem.
3. **RM3-tQL is the useful part.** As a query expansion step, it lifts BM25 from 0.644 to 0.739 with no training data.
   It costs about 50 LM forward passes per query (the feedback documents), so it is an offline or high-latency
   option, not a drop-in for interactive search. Fusing it with the dense leg did not help on this dataset (0.729).
4. **Cost on CPU** (2 vCPU, no GPU): bge-reranker-v2-m3 (FastEmbed ONNX, fp32) about 0.85 s per pair. tQL (Gaggle
   0.6B, PyTorch bf16 with AMX) about 0.3 s per pair. Different runtimes and precisions, so treat this as
   indicative only. Neither is interactive at depth 100 on CPU.

## Setup

| Component | Choice |
|---|---|
| Vector DB | Qdrant 1.20.4 (Docker), `qdrant-client` 1.20.1 |
| Dense | `ibm-granite/granite-embedding-small-english-r2` (384d, cosine), HNSW `m=32`, `ef_construct=256`, search `hnsw_ef=256` |
| Sparse | FastEmbed `Qdrant/bm25`, `k1=0.9`, `b=0.4` (Anserini BEIR defaults), `avg_len` set to the corpus average (113.3 stemmed tokens), Qdrant `Modifier.IDF` |
| Fusion | Query API, two prefetches (limit 100 each), RRF, top 100 |
| Baseline reranker | FastEmbed `TextCrossEncoder("BAAI/bge-reranker-v2-m3")`, the strongest cross-encoder in FastEmbed 0.10.0 |
| tQL | `castorini/gaggle-nanochat-0.6b-pretrained-climbmix-20261121`, prompt `{passage}\nI found the answer in this passage after searching for: {query}`, score = sum of query-token log-probabilities, passage ≤ 512 tokens, query ≤ 128 tokens |
| RM3-tQL | Paper eqs. 10 and 11: BM25 top-50 feedback docs weighted by normalized tQL likelihood, 200 terms, original query weight λ = 0.6, terms from FastEmbed's BM25 tokenizer, sent to Qdrant as a weighted sparse query |
| Text | `title + " " + text` for embedding, BM25 and both rerankers |
| Metrics | `ir_measures` nDCG@10 and R@100 on BEIR qrels |

### Deviations and notes

- **Document embeddings** were computed with `sentence-transformers` in bf16 (same weights, CLS pooling) because
  FastEmbed's ONNX runtime ran at about 10 docs/s on the 2-vCPU sandbox. A parity check against FastEmbed gave
  cosine ≥ 0.996 (mean 0.9996). Query embeddings, BM25 and the baseline reranker all use FastEmbed.
- **BM25 sparse vectors** are built in `index.py` with the corpus `avg_len`. They are asserted identical to FastEmbed's
  own `Bm25.embed` output.
- **Dataset size.** Corpus size barely affects this comparison: reranker cost scales with queries × depth.
  TREC-COVID was chosen because the paper reports on it (useful as a sanity check) and its judgments are deep.
  The trade-off is only 50 queries, so the p-values above matter.
- RM3 in Anserini builds a weighted Lucene query. Here the same term weights go into a Qdrant sparse dot product with
  the IDF modifier, which is equivalent up to BM25 scoring details.

## Reproduce

Requirements: Docker, Python 3.11+, about 6 GB of RAM and 10 GB of disk.

```bash
pip install -r requirements.txt
./reproduce.sh
```

`results/` already holds every intermediate output (retrieval runs, all reranker scores), and each stage skips work
that is cached there. So `./reproduce.sh` re-derives the metrics in minutes once the index is built, and
`cd src && python3 run.py eval` re-scores without Qdrant at all. To recompute everything from scratch:

```bash
rm results/*.jsonl results/runs.json
./reproduce.sh
```

From scratch on 2 vCPUs, expect about 2 hours to embed the corpus, about 40 minutes of tQL scoring, and about 70
minutes for bge-reranker. A GPU cuts all three to minutes, after a small change to move the models to CUDA in `embed_corpus.py`
and `tql.py` and to use `fastembed-gpu`.

## Files

| Path | Contents |
|---|---|
| `src/download.py` | Fetches TREC-COVID and the Gaggle model from Hugging Face |
| `src/embed_corpus.py` | Dense document embeddings |
| `src/index.py` | Creates and fills the Qdrant collection |
| `src/run.py` | Retrieval, reranking, RM3-tQL and evaluation stages |
| `src/tql.py` | tQL scorer |
| `src/analysis.py` | Per-query significance tests |
| `results/runs.json` | Top-100 doc ids per query for every first stage (plus FastEmbed query vectors) |
| `results/bge.jsonl`, `results/tql.jsonl` | `[qid, doc_id, score]` for every reranked pair |
| `results/metrics.txt`, `results/significance.txt`, `results/per_query_ndcg10.tsv` | Final numbers |
