"""Per-query comparison + paired randomization test between pipelines."""
import json, numpy as np, ir_measures
from ir_measures import nDCG
from common import *
from run import load_runs, QIDS, qrels_df

qrels = qrels_dict(qrels_df); runs = load_runs()
def as_run(lst): return {q: {d: float(len(v) - i) for i, d in enumerate(v)} for q, v in lst.items()}
def rr(kind, n):
    c = ScoreCache(kind); return {q: {d: c.get(q, d) for d in runs[n][q][:100]} for q in QIDS}
P = {"hybrid": as_run(runs["hybrid"]),
     "bm25_rm3tql": as_run(runs["bm25_rm3tql"]),
     "hybrid >> bge": rr("bge", "hybrid"),
     "hybrid >> tql": rr("tql", "hybrid"),
     "hybrid_rm3tql >> tql": rr("tql", "hybrid_rm3tql")}
per = {k: {m.query_id: m.value for m in ir_measures.iter_calc([nDCG @ 10], qrels, v)} for k, v in P.items()}
def cmp(a, b, n=20000, seed=0):
    x = np.array([per[a][q] for q in QIDS]); y = np.array([per[b][q] for q in QIDS]); d = x - y
    rng = np.random.default_rng(seed); obs = abs(d.mean())
    perm = np.abs((d * rng.choice([-1, 1], size=(n, len(d)))).mean(1))
    print(f"{a:22s} vs {b:22s}  delta {d.mean():+.4f}  wins/ties/losses {(d>1e-9).sum()}/{(abs(d)<=1e-9).sum()}/{(d<-1e-9).sum()}  p={(perm>=obs).mean():.4f}")
cmp("hybrid >> bge", "hybrid >> tql")
cmp("hybrid >> bge", "hybrid_rm3tql >> tql")
cmp("hybrid >> bge", "bm25_rm3tql")
cmp("hybrid >> tql", "hybrid")
cmp("bm25_rm3tql", "hybrid")
