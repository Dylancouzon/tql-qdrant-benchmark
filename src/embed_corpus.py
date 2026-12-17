import pandas as pd, numpy as np, torch, os, time
from common import DATA
from sentence_transformers import SentenceTransformer
OUT=f"{DATA}/emb"; os.makedirs(OUT, exist_ok=True)
c = pd.read_parquet(f"{DATA}/trec-covid/corpus/corpus-00000-of-00001.parquet")
txt = (c.title.fillna("") + " " + c.text.fillna("")).str.strip().tolist()
order = np.argsort([len(t) for t in txt]); np.save(f"{OUT}/order.npy", order)
st = SentenceTransformer("ibm-granite/granite-embedding-small-english-r2", device="cpu", model_kwargs={"dtype": torch.bfloat16}); st.max_seq_length=512
CH=8192; t0=time.time()
for k, s in enumerate(range(0, len(order), CH)):
    f=f"{OUT}/chunk_{k:03d}.npy"
    if os.path.exists(f): continue
    idx = order[s:s+CH]
    e = st.encode([txt[i] for i in idx], batch_size=32, normalize_embeddings=True).astype(np.float32)
    np.save(f, e); print(k, s+len(idx), f"{time.time()-t0:.0f}s", flush=True)
print("DONE", flush=True)
