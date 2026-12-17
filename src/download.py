"""Fetch BEIR TREC-COVID (corpus, queries, qrels) and the Gaggle 0.6B base LM."""
from huggingface_hub import snapshot_download
from common import DATA, MODELS
snapshot_download("BeIR/trec-covid", repo_type="dataset", local_dir=f"{DATA}/trec-covid")
snapshot_download("BeIR/trec-covid-qrels", repo_type="dataset", local_dir=f"{DATA}/trec-covid-qrels")
snapshot_download("castorini/gaggle-nanochat-0.6b-pretrained-climbmix-20261121", local_dir=f"{MODELS}/gaggle-0.6b",
                  allow_patterns=["*.json", "*.py", "model.safetensors", "tokenizer/*"])
