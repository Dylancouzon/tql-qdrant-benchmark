"""Benchmark stages. usage: python3 run.py retrieve | tql RUN DEPTH | bge RUN DEPTH | rm3 | eval"""
import sys, json, time, numpy as np
from qdrant_client import QdrantClient, models
from common import *

cl = QdrantClient("localhost", timeout=120)
queries, qrels_df = load_queries()
QIDS = sorted(queries, key=int)
SP = models.SearchParams(hnsw_ef=256)
RUNS = f"{CACHE}/runs.json"


def load_runs():
    return json.load(open(RUNS)) if os.path.exists(RUNS) else {}


def save_runs(r):
    json.dump(r, open(RUNS, "w"))


def ids(res):
    return [p.payload["doc_id"] for p in res.points]


def hybrid(dense_vec, sparse_vec, limit=100, pre=100):
    return cl.query_points(COLL, prefetch=[
        models.Prefetch(query=dense_vec, using="dense", limit=pre, params=SP),
        models.Prefetch(query=sparse_vec, using="bm25", limit=pre)],
        query=models.FusionQuery(fusion=models.Fusion.RRF), limit=limit, with_payload=["doc_id"])


def retrieve():
    from fastembed import TextEmbedding
    de = TextEmbedding(DENSE_MODEL, threads=2)
    bm = bm25_model()
    runs = load_runs(); lat = []
    for name in ["bm25", "dense", "hybrid"]: runs[name] = {}
    for qid in QIDS:
        q = queries[qid]
        dv = list(de.query_embed(q))[0].tolist()
        sv = list(bm.query_embed(q))[0]
        sv = models.SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist())
        runs["bm25"][qid] = ids(cl.query_points(COLL, query=sv, using="bm25", limit=100, with_payload=["doc_id"]))
        runs["dense"][qid] = ids(cl.query_points(COLL, query=dv, using="dense", limit=100, search_params=SP, with_payload=["doc_id"]))
        t = time.time(); runs["hybrid"][qid] = ids(hybrid(dv, sv)); lat.append(time.time() - t)
    runs["_dense_qvec"] = {qid: list(de.query_embed(queries[qid]))[0].tolist() for qid in QIDS}
    save_runs(runs)
    print("hybrid query latency (Qdrant only) p50 %.1f ms" % (1000 * np.median(lat)))


_docs = None
def doc_text():
    global _docs
    if _docs is None:
        c = load_corpus(); _docs = dict(zip(c._id, c.full))
    return _docs


def rerank_scores(kind, run, depth):
    runs = load_runs(); docs = doc_text(); cache = ScoreCache(kind)
    if kind == "tql":
        from tql import TQL
        m = TQL(f"{MODELS}/gaggle-0.6b"); fn = lambda q, ds: m.score([(q, d) for d in ds], batch_size=4)
    else:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        m = TextCrossEncoder("BAAI/bge-reranker-v2-m3", threads=2); fn = lambda q, ds: list(m.rerank(q, ds, batch_size=8))
    for i, qid in enumerate(QIDS):
        miss = cache.missing(qid, runs[run][qid][:depth])
        if not miss: continue
        t = time.time(); s = fn(queries[qid], [docs[d] for d in miss])
        cache.add(qid, list(zip(miss, map(float, s))))
        print(f"{kind} {run} q{i+1}/{len(QIDS)} {len(miss)} pairs {time.time()-t:.0f}s", flush=True)


def rm3_tql(fb_docs=50, fb_terms=200, lam=0.6):
    """RM3-tQL (paper eq. 10-11) over FastEmbed BM25 tokens; expanded query -> Qdrant sparse search."""
    runs = load_runs(); docs = doc_text(); cache = ScoreCache("tql"); bm = bm25_model()
    runs["bm25_rm3tql"], runs["hybrid_rm3tql"] = {}, {}
    for qid in QIDS:
        fb = runs["bm25"][qid][:fb_docs]
        ll = np.array([cache.get(qid, d) for d in fb])
        w = np.exp(ll - ll.max()); w /= w.sum()                       # Pr_tQL(Q|D) / sum_D' Pr_tQL(Q|D')
        rm1 = Counter()
        for d, wd in zip(fb, w):
            tk = bm25_tokens(bm, docs[d])
            if not tk: continue
            for t, cnt in Counter(tk).items(): rm1[t] += wd * cnt / len(tk)
        top = dict(rm1.most_common(fb_terms)); z = sum(top.values())
        qt = bm25_tokens(bm, queries[qid]); qm = Counter(qt)
        weights = Counter()
        for t, v in top.items(): weights[t] += (1 - lam) * v / z
        for t, cnt in qm.items(): weights[t] += lam * cnt / len(qt)
        idx = {}
        for t, v in weights.items(): idx[token_id(t)] = idx.get(token_id(t), 0) + v
        sv = models.SparseVector(indices=list(idx), values=list(idx.values()))
        runs["bm25_rm3tql"][qid] = ids(cl.query_points(COLL, query=sv, using="bm25", limit=100, with_payload=["doc_id"]))
        runs["hybrid_rm3tql"][qid] = ids(hybrid(runs["_dense_qvec"][qid], sv))
    save_runs(runs); print("rm3 done")


def evaluate():
    import ir_measures
    from ir_measures import nDCG, R
    qrels = qrels_dict(qrels_df); runs = load_runs()
    rows = []
    def ev(name, run):
        r = ir_measures.calc_aggregate([nDCG @ 10, R @ 100], qrels, run)
        rows.append((name, r[nDCG @ 10], r[R @ 100]))
    def as_run(lst): return {q: {d: float(len(v) - i) for i, d in enumerate(v)} for q, v in lst.items()}
    for n in ["bm25", "dense", "hybrid", "bm25_rm3tql", "hybrid_rm3tql"]:
        if n in runs: ev(n, as_run(runs[n]))
    for kind in ["bge", "tql"]:
        c = ScoreCache(kind)
        for n in ["bm25", "hybrid", "hybrid_rm3tql"]:
            if n not in runs: continue
            if not all((q, d) in c.d for q in QIDS for d in runs[n][q][:100]): continue
            run = {q: {d: c.get(q, d) for d in runs[n][q][:100]} for q in QIDS}
            ev(f"{n} >> {kind}", run)
    for name, nd, r in rows: print(f"{name:28s} nDCG@10 {nd:.4f}  R@100 {r:.4f}")
    json.dump(rows, open(f"{CACHE}/results.json", "w"))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "retrieve": retrieve()
    elif cmd in ("tql", "bge"): rerank_scores(cmd, sys.argv[2], int(sys.argv[3]))
    elif cmd == "rm3": rm3_tql()
    elif cmd == "eval": evaluate()
