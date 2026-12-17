"""Build the Qdrant collection: dense (granite-small-r2, 384d cosine) + sparse BM25 (IDF modifier)."""
import numpy as np, glob, time
from qdrant_client import QdrantClient, models
from common import *

c = load_corpus()
n = len(c)
order = np.load(f"{DATA}/emb/order.npy")
chunks = sorted(glob.glob(f"{DATA}/emb/chunk_*.npy"))
emb_sorted = np.concatenate([np.load(f) for f in chunks])
assert len(emb_sorted) == n, (len(emb_sorted), n)
emb = np.empty_like(emb_sorted); emb[order] = emb_sorted

bm = bm25_model()
toks = [bm25_tokens(bm, t) for t in c.full.tolist()]
avg_len = float(np.mean([len(t) for t in toks]))
print("avg_len (stemmed tokens):", avg_len)
open(f"{CACHE}/avg_len.txt", "w").write(str(avg_len))
k, b = BM25_K, BM25_B

def sparse(tokens):
    cnt = Counter(tokens); L = len(tokens)
    norm = k * (1 - b + b * L / avg_len)
    idx, val = [], []
    for t, f in cnt.items():
        idx.append(token_id(t)); val.append(f * (k + 1) / (f + norm))
    return models.SparseVector(indices=idx, values=val)

# sanity: our sparse == FastEmbed's own doc embedding with the same params
fe = list(bm25_model(avg_len).embed(c.full.tolist()[:3]))
for i in range(3):
    s = sparse(toks[i]); a = dict(zip(s.indices, s.values)); bb = dict(zip(fe[i].indices.tolist(), fe[i].values.tolist()))
    assert a.keys() == bb.keys() and all(abs(a[x] - bb[x]) < 1e-5 for x in a), "bm25 mismatch"
print("bm25 parity with FastEmbed OK")

cl = QdrantClient("localhost", prefer_grpc=False, timeout=300)
if cl.collection_exists(COLL):
    cl.delete_collection(COLL)
cl.create_collection(
    COLL,
    vectors_config={"dense": models.VectorParams(size=384, distance=models.Distance.COSINE,
                                                 hnsw_config=models.HnswConfigDiff(m=32, ef_construct=256))},
    sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),  # bulk load, index after
)
B = 512; t0 = time.time()
for s in range(0, n, B):
    pts = [models.PointStruct(id=i, vector={"dense": emb[i].tolist(), "bm25": sparse(toks[i])},
                              payload={"doc_id": c._id.iat[i], "title": c.title.iat[i], "text": c.text.iat[i]})
           for i in range(s, min(n, s + B))]
    cl.upsert(COLL, pts, wait=False)
    if s % (B * 40) == 0: print(s, f"{time.time()-t0:.0f}s", flush=True)
cl.update_collection(COLL, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10000))
while True:
    info = cl.get_collection(COLL)
    if info.status == models.CollectionStatus.GREEN and info.points_count == n: break
    time.sleep(10)
print("indexed", info.points_count, info.indexed_vectors_count, f"{time.time()-t0:.0f}s")
