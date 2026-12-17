#!/bin/bash
# Full reproduction. Each stage caches to results/, so the script resumes after interruptions.
# To recompute from scratch: rm results/*.jsonl results/runs.json
set -e
cd "$(dirname "$0")/src"
docker run -d --name qdrant -p 6333:6333 -v "$PWD/../qdrant_storage:/qdrant/storage" qdrant/qdrant:v1.20.4 2>/dev/null || docker start qdrant
python3 download.py
python3 embed_corpus.py          # granite-small-r2 doc vectors (PyTorch bf16, resumable chunks)
python3 index.py                 # dense + BM25 (IDF modifier) collection
python3 run.py retrieve          # bm25 / dense / hybrid RRF top-100
python3 run.py tql bm25 50       # tQL scores for RM3 feedback docs
python3 run.py rm3               # RM3-tQL expanded sparse query (+ hybrid)
python3 run.py tql hybrid 100
python3 run.py tql hybrid_rm3tql 100
python3 run.py tql bm25 100
python3 run.py bge hybrid 100
python3 run.py eval
python3 analysis.py
