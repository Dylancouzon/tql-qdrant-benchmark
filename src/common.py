import pandas as pd, numpy as np, json, os
from collections import Counter

ROOT = os.environ.get("BENCH_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")
COLL = "trec_covid"
DENSE_MODEL = "ibm-granite/granite-embedding-small-english-r2"
BM25_K, BM25_B = 0.9, 0.4  # Anserini BEIR defaults (as in the paper)
CACHE = os.path.join(ROOT, "results")  # score caches: delete *.jsonl / runs.json to recompute
os.makedirs(CACHE, exist_ok=True)


def load_corpus():
    c = pd.read_parquet(f"{DATA}/trec-covid/corpus/corpus-00000-of-00001.parquet")
    c["full"] = (c.title.fillna("") + " " + c.text.fillna("")).str.strip()
    return c


def load_queries():
    q = pd.read_parquet(f"{DATA}/trec-covid/queries/queries-00000-of-00001.parquet")
    qrels = pd.read_csv(f"{DATA}/trec-covid-qrels/test.tsv", sep="\t", dtype=str)
    qids = set(qrels["query-id"])
    q = q[q["_id"].astype(str).isin(qids)]
    return dict(zip(q["_id"].astype(str), q["text"])), qrels


def qrels_dict(qrels):
    d = {}
    for r in qrels.itertuples(index=False):
        d.setdefault(str(r[0]), {})[str(r[1])] = int(r[2])
    return d


def bm25_model(avg_len=None):
    from fastembed import SparseTextEmbedding
    kw = dict(k=BM25_K, b=BM25_B)
    if avg_len:
        kw["avg_len"] = avg_len
    return SparseTextEmbedding("Qdrant/bm25", **kw)


def bm25_tokens(model, text):
    """Same pipeline FastEmbed uses at index time -> list of stemmed tokens."""
    from fastembed.sparse.bm25 import remove_non_alphanumeric
    inner = model.model
    return inner._stem(inner.tokenizer.tokenize(remove_non_alphanumeric(text)))


def token_id(tok):
    import mmh3
    return abs(mmh3.hash(tok))


class ScoreCache:
    """Append-only jsonl cache of (qid, docid) -> score."""
    def __init__(self, name):
        self.path = f"{CACHE}/{name}.jsonl"
        self.d = {}
        if os.path.exists(self.path):
            for line in open(self.path):
                r = json.loads(line)
                self.d[(r[0], r[1])] = r[2]

    def missing(self, qid, docids):
        return [d for d in docids if (qid, d) not in self.d]

    def add(self, qid, items):
        with open(self.path, "a") as f:
            for d, s in items:
                self.d[(qid, d)] = s
                f.write(json.dumps([qid, d, s]) + "\n")

    def get(self, qid, d):
        return self.d[(qid, d)]
