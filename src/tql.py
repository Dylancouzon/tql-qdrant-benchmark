"""tQL: transformer query likelihood (Jedidi et al., arXiv:2612.25077).
score(Q, D) = sum_t log P_M(q_t | D, I, q_<t), prompt from the paper, passage <=512 tok, query <=128 tok."""
import torch, time
from transformers import AutoTokenizer, AutoModelForCausalLM

PROMPT_MID = "\nI found the answer in this passage after searching for: "

class TQL:
    def __init__(self, path, dtype=torch.bfloat16, max_doc=512, max_q=128):
        torch.set_num_threads(torch.get_num_threads())
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=dtype).eval()
        self.bos = self.tok.bos_token_id
        self.pad = self.tok.pad_token_id
        self.max_doc, self.max_q = max_doc, max_q
        self._mid = self.tok(PROMPT_MID, add_special_tokens=False)["input_ids"]

    def _enc(self, q, d):
        d_ids = self.tok(d, add_special_tokens=False)["input_ids"][: self.max_doc]
        q_ids = self.tok(q, add_special_tokens=False)["input_ids"][: self.max_q]
        ctx = [self.bos] + d_ids + self._mid
        return ctx, q_ids

    @torch.inference_mode()
    def score(self, pairs, batch_size=8):
        """pairs: list of (query, doc). returns list of summed log-probs of query tokens."""
        enc = [self._enc(q, d) for q, d in pairs]
        order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]) + len(enc[i][1]))
        out = [0.0] * len(enc)
        for s in range(0, len(order), batch_size):
            idx = order[s : s + batch_size]
            seqs = [enc[i][0] + enc[i][1] for i in idx]
            L = max(map(len, seqs))
            ids = torch.full((len(idx), L), self.pad, dtype=torch.long)
            for r, sq in enumerate(seqs):
                ids[r, : len(sq)] = torch.tensor(sq)
            logits = self.model(input_ids=ids, use_cache=False).logits.float()  # right padding: causal => no mask needed
            logp = torch.log_softmax(logits, -1)
            for r, i in enumerate(idx):
                c, qi = enc[i]
                pos = torch.arange(len(c) - 1, len(c) - 1 + len(qi))
                out[i] = logp[r, pos, torch.tensor(qi)].sum().item()
        return out

if __name__ == "__main__":
    import sys
    m = TQL(__import__("common").MODELS + "/gaggle-0.6b")
    q = "what are the symptoms of covid-19"
    docs = ["Fever, dry cough and fatigue are the most common symptoms reported by patients with COVID-19. " * 6,
            "The stock market fell sharply on Tuesday as investors worried about inflation. " * 6]
    print(m.score([(q, d) for d in docs]))
    # timing at realistic length (~300 doc tokens)
    d = ("Severe acute respiratory syndrome coronavirus 2 infection leads to a spectrum of clinical outcomes. " * 25)
    pairs = [(q, d)] * 16
    for bs in (4, 8, 16):
        t = time.time(); m.score(pairs, batch_size=bs); print("bs", bs, "sec/pair", (time.time() - t) / 16, "doc toks", len(m.tok(d)["input_ids"][:512]))
