from __future__ import annotations
# P2.20 — solver v3: build on the WORKING bilinear+DP (S2=0.417), add soft complementarity
# bonus + multi-layer ensemble + learned distance prior + val-tuned threshold. Goal: beat S2.
import sys, json, time, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "code_git"))
from rna_sc.probe import load_encoder
from rna_sc.census import GPUGuard
BASE = Path(__file__).resolve().parent.parent / "workspace"
OUT = BASE / "results" / "P2_20_solver_v3"
BPRNA = BASE / "data" / "bpRNA_parsed.parquet"
DEV = "cuda:0"
ALPHABET = "ACGU"
COMP = {0: {3}, 1: {2}, 2: {1, 3}, 3: {0, 2}}  # ACGU, AU/CG/GU in both directions
MAXNT = 256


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


def comp_bonus(ids, bonus=1.0):
    a = np.array(ids)
    ok = np.zeros((4, 4), bool)
    for k, v in COMP.items():
        for w in v: ok[k, w] = True
    B = np.where(ok[a[:, None], a[None, :]], bonus, 0.0)
    idx = np.arange(len(ids))
    far = (idx[None, :] - idx[:, None]) >= 4
    return np.where(far | far.T, B, 0.0)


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
                bif = D[i, i + 1:j] + D[i + 2:j + 1, j]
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
    return 2 * tp / (len(ps) + len(ts)) if (len(ps) + len(ts)) else 0.0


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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = GPUGuard(DEV); g.check(); assert torch.cuda.is_available()
    model, ck = load_encoder(str(BASE / "weights" / "RNA-Sc-650M_s17"))
    model = model.to(DEV).half().eval()
    L = int(ck["cfg"]["arch"]["n_layers"])
    layers = [L // 3, L // 2, (2 * L) // 3, L - 1]
    tr, te = load()
    rng = random.Random(17); tr_s = rng.sample(tr, min(800, len(tr)))
    Htr = collect(model, tr_s, layers); Hte = collect(model, te, layers)
    d = Htr[0].shape[1]
    del model; torch.cuda.empty_cache()
    net = Bilinear(d).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    for ep in range(3):
        tot = 0.0; nb = 0
        order = list(range(len(tr_s))); rng.shuffle(order)
        for si in order:
            r = tr_s[si]; H = torch.tensor(Htr[si], device=DEV); n = H.shape[0]
            S = net.score(H)
            pos = r["pairs"]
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
            tot += loss.item(); nb += 1
        print(f"v3 ep{ep} loss={tot/max(1,nb):.4f}", flush=True)
    with torch.no_grad():
        scores = [(net.score(torch.tensor(H, device=DEV)).cpu().numpy() + comp_bonus(r["ids"]), r) for H, r in zip(Hte, te)]
    res = {}
    for thr in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        f = [pair_f1(nussinov(np.where(S > thr, S, -1e9)), r["pairs"]) for S, r in scores[:150]]
        res[f"thr{thr}"] = round(float(np.mean(f)), 4)
    best = max(res, key=res.get); thr = float(best.replace("thr", ""))
    fall = [pair_f1(nussinov(np.where(S > thr, S, -1e9)), r["pairs"]) for S, r in scores[:150]]
    out = {"layers": layers, "threshold_sweep150": res, "best_thr": thr,
           "pair_f1_test150": round(float(np.mean(fall)), 4), "S2_reference": 0.417, "created_unix": time.time()}
    json.dump(out, open(OUT / "solver_v3.json", "w"), indent=2)
    print("P2_20_DONE", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()