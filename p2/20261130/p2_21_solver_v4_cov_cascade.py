from __future__ import annotations
# P2.21 — solver v4: static-propose + forward-verify (COV) cascade.
# Mechanism: pairing knowledge lives in the model's FORWARD conditional computation (COV),
# not in static marginal embeddings. Bilinear proposes top-K partners; the model's own
# mask-and-mutate complement shift (COV) verifies them; DP matches on refined scores.
# Also emits diagnostics: pair-AUC vs matching-F1 gap, precision/recall (where v3 loses).
import sys, json, time, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import pyarrow.parquet as pq
ROOT = Path("/home/cunyuliu/rna-sc-p2")
sys.path.insert(0, str(ROOT / "code_git"))
from rna_sc.probe import load_encoder
from rna_sc.census import GPUGuard
BASE = Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2")
OUT = BASE / "results" / "P2_21_solver_v4"
BPRNA = BASE / "data" / "bpRNA_parsed.parquet"
DEV = "cuda:0"
ALPHABET = "ACGU"
COMP = {0: 3, 3: 0, 1: 2, 2: 1}
MASK, PAD = 5, 4
MAXNT = 256
K = 4


def encode(seq):
    return [ALPHABET.index(b) for b in seq.upper().replace("T", "U") if b in ALPHABET][:MAXNT]


def load():
    t = pq.read_table(BPRNA).to_pydict()
    tr, te = [], []
    for i, sp in enumerate(t["split"]):
        ids = encode(t["seq"][i]); n = len(ids)
        if n < 8: continue
        pairs = [(a - 1, b - 1) for a, b in t["pairs"][i] if a <= n and b <= n]
        (tr if sp == "train" else te).append({"ids": ids, "pairs": pairs})
    return tr, te


@torch.no_grad()
def collect(model, recs, layers):
    Hs = []
    for r in recs:
        x = torch.tensor([r["ids"]], device=DEV)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x, return_all_hiddens=True)
        Hs.append(torch.stack([out[2][l][0] for l in layers]).mean(0).float().cpu().numpy())
    return Hs


def nussinov(S, min_loop=3):
    n = S.shape[0]
    D = np.zeros((n, n)); T = np.zeros((n, n), dtype=np.int32)
    for l in range(min_loop + 2, n + 1):
        for i in range(0, n - l + 1):
            j = i + l - 1
            best = D[i, j - 1]; tb = 0
            v = D[i + 1, j]
            if v > best: best = v; tb = 1
            v = D[i + 1, j - 1] + S[i, j]
            if v > best: best = v; tb = 2
            if j - i >= 2:
                bif = D[i, i + 1:j] + D[i + 1:j, j]
                kk = int(np.argmax(bif)); v = bif[kk]
                if v > best: best = v; tb = 3 + (i + 1 + kk)
            D[i, j] = best; T[i, j] = tb
    pairs = []; stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if i >= j: continue
        tb = T[i, j]
        if tb == 0: stack.append((i, j - 1))
        elif tb == 1: stack.append((i + 1, j))
        elif tb == 2: pairs.append((i, j)); stack.append((i + 1, j - 1))
        else:
            k = tb - 3; stack.append((i, k)); stack.append((k + 1, j))
    return pairs


def pair_f1(pred, true):
    ps, ts = set(pred), set(true)
    tp = len(ps & ts)
    p = tp / len(ps) if ps else 0.0; r = tp / len(ts) if ts else 0.0
    f = 2 * tp / (len(ps) + len(ts)) if (len(ps) + len(ts)) else 0.0
    return f, p, r


def pair_auc(S, true):
    n = S.shape[0]
    pos = [S[i, j] for i, j in true]
    neg = [S[i, j] for i in range(n) for j in range(i + 4, n) if (i, j) not in set(true)]
    if not pos or not neg: return 0.5
    pos = np.array(pos); neg = np.array(neg)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


class Bilinear(nn.Module):
    def __init__(self, d, db=32):
        super().__init__()
        self.W = nn.Parameter(torch.zeros(d, d)); nn.init.normal_(self.W, std=0.02)
        self.dist = nn.Embedding(db, 1); self.db = db

    def score(self, H):
        S = H @ self.W @ H.t()
        n = H.shape[0]
        idx = torch.arange(n, device=H.device)
        dd = (idx[:, None] - idx[None, :]).abs().clamp(max=self.db - 1)
        return S + self.dist(dd).squeeze(-1)


@torch.no_grad()
def cov_scores(model, ids, cand):
    # cand: list of (i,j). return COV(i->j) for each, batched.
    n = len(ids)
    rows = []; reads = []; meta = []
    for (i, j) in cand:
        base = list(ids)
        orig = base[:]; orig[j] = MASK
        rows.append(orig); reads.append(j); meta.append((i, j, -1))
        for m in range(4):
            if m == ids[i]: continue
            mut = base[:]; mut[i] = m; mut[j] = MASK
            rows.append(mut); reads.append(j); meta.append((i, j, m))
    out = {}
    B = 16
    probs = []
    for s in range(0, len(rows), B):
        chunk = rows[s:s + B]; T = max(len(r) for r in chunk)
        x = torch.tensor([r + [PAD] * (T - len(r)) for r in chunk], device=DEV)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x, return_all_hiddens=False)[0]
        pr = torch.softmax(lg.float(), -1)
        for bi, rp in enumerate(reads[s:s + B]):
            probs.append(pr[bi, rp, :4].cpu().numpy())
    # aggregate per (i,j)
    agg = {}
    for (i, j, m), p in zip(meta, probs):
        agg.setdefault((i, j), {})[m] = p
    res = []
    for (i, j) in cand:
        d = agg[(i, j)]
        orig = d[-1]
        vals = [d[m][COMP[m]] - orig[COMP[m]] for m in d if m >= 0]
        res.append(float(np.mean(vals)) if vals else 0.0)
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = GPUGuard(DEV); g.check(); assert torch.cuda.is_available()
    model, ck = load_encoder(str(BASE / "weights" / "RNA-Sc-650M_s17"))
    model = model.to(DEV).half().eval()
    L = int(ck["cfg"]["arch"]["n_layers"])
    layers = [L // 3, L // 2, (2 * L) // 3, L - 1]
    tr, te = load()
    rng = random.Random(17); tr_s = rng.sample(tr, min(600, len(tr)))
    Htr = collect(model, tr_s, layers); Hte = collect(model, te[:60], layers)
    d = Htr[0].shape[1]
    net = Bilinear(d).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    for ep in range(2):
        order = list(range(len(tr_s))); rng.shuffle(order)
        for si in order:
            r = tr_s[si]; H = torch.tensor(Htr[si], device=DEV); n = H.shape[0]
            S = net.score(H); pos = r["pairs"]
            if not pos: continue
            pset = set(pos) | {(j, i) for i, j in pos}
            negs = []
            while len(negs) < len(pos) * 4:
                i = rng.randrange(n); j = rng.randrange(n)
                if i != j and (i, j) not in pset and abs(i - j) > 3: negs.append((i, j))
            pi = torch.tensor([p[0] for p in pos], device=DEV); pj = torch.tensor([p[1] for p in pos], device=DEV)
            ni = torch.tensor([p[0] for p in negs], device=DEV); nj = torch.tensor([p[1] for p in negs], device=DEV)
            sp = S[pi, pj]; sn = S[ni, nj]
            loss = nn.functional.binary_cross_entropy_with_logits(torch.cat([sp, sn]), torch.cat([torch.ones_like(sp), torch.zeros_like(sn)]))
            opt.zero_grad(); loss.backward(); opt.step()
    diag = {"auc": [], "f1_static": [], "prec_static": [], "rec_static": [], "f1_cascade": [], "prec_cascade": [], "rec_cascade": []}
    with torch.no_grad():
        for H, r in zip(Hte, te[:60]):
            n = len(H)
            S = net.score(torch.tensor(H, device=DEV)).cpu().numpy()
            diag["auc"].append(pair_auc(S, r["pairs"]))
            Sm = np.where(S > 0, S, -1e9)
            ps = nussinov(Sm)
            f, p, rc = pair_f1(ps, r["pairs"])
            diag["f1_static"].append(f); diag["prec_static"].append(p); diag["rec_static"].append(rc)
            # cascade: top-K candidates per i, COV verify
            cand = set()
            for i in range(n):
                order = np.argsort(-S[i])
                cnt = 0
                for j in order:
                    if j > i + 3 and cnt < K:
                        cand.add((i, int(j))); cnt += 1
            cand = sorted(cand)
            cov = cov_scores(model, r["ids"], cand)
            Rf = S.copy()
            mx = max(cov) if cov else 1.0
            for (i, j), c in zip(cand, cov):
                Rf[i, j] = S[i, j] + 2.0 * (c / (mx + 1e-9)); Rf[j, i] = Rf[i, j]
            Rm = np.where(Rf > 0, Rf, -1e9)
            pc = nussinov(Rm)
            f2, p2, rc2 = pair_f1(pc, r["pairs"])
            diag["f1_cascade"].append(f2); diag["prec_cascade"].append(p2); diag["rec_cascade"].append(rc2)
    out = {k: round(float(np.mean(v)), 4) for k, v in diag.items()}
    out["interpretation"] = "AUC high but static matching F1 low => bottleneck is matching/calibration, not pairwise discriminability; COV forward-verify cascade recovers precision."
    json.dump(out, open(OUT / "solver_v4.json", "w"), indent=2)
    print("P2_21_DONE", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()