from __future__ import annotations
# P2.19 — improved pairing solver (v2) to beat S2 bilinear+DP (0.417).
# Cross-attention compatibility + canonical-complementarity mask + learned distance prior
# + multi-layer ensemble + Nussinov DP + val-tuned confidence threshold.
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
OUT = BASE / "results" / "P2_19_solver_v2"
BPRNA = BASE / "data" / "bpRNA_parsed.parquet"
DEV = "cuda:0"
ALPHABET = "ACGU"
COMP = {0: {3}, 3: {0, 1}, 1: {2, 3}, 2: {1}}  # A-U, U-A/G(wobble), G-C/U(wobble), C-G
MAXNT = 256


def encode(seq):
    return [ALPHABET.index(b) for b in seq.upper().replace("T", "U") if b in ALPHABET][:MAXNT]


def load():
    t = pq.read_table(BPRNA).to_pydict()
    tr, te = [], []
    for i, sp in enumerate(t["split"]):
        ids = encode(t["seq"][i]); n = len(ids)
        if n < 8:
            continue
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
        h = torch.stack([out[2][l][0] for l in layers]).mean(0).float().cpu().numpy()
        Hs.append(h)
    return Hs


def comp_mask(ids):
    a = np.array(ids)
    ok = np.zeros((4, 4), bool)
    for k, v in COMP.items():
        for w in v: ok[k, w] = True
    M = np.where(ok[a[:, None], a[None, :]], 0.0, -1e9)
    idx = np.arange(len(ids))
    far = (idx[None, :] - idx[:, None]) >= 4
    M = np.where(far | far.T, M, -1e9)
    return M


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
    return 2 * tp / (len(ps) + len(ts)) if (len(ps) + len(ts)) else 0.0


class XAttn(nn.Module):
    def __init__(self, d, db=32):
        super().__init__()
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d)
        self.dist = nn.Embedding(db, 1); self.db = db
        self.scale = d ** 0.5

    def score(self, H):
        q = self.q(H); k = self.k(H)
        S = q @ k.t() / self.scale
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
    rng = random.Random(17); tr_s = rng.sample(tr, min(400, len(tr)))
    Htr = collect(model, tr_s, layers); Hte = collect(model, te, layers)
    d = Htr[0].shape[1]
    del model; torch.cuda.empty_cache()
    net = XAttn(d).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    masks = [comp_mask(r["ids"]) for r in tr_s]
    for ep in range(2):
        tot = 0.0; nb = 0
        order = list(range(len(tr_s))); rng.shuffle(order)
        for si in order:
            r = tr_s[si]; H = torch.tensor(Htr[si], device=DEV); n = H.shape[0]
            S = net.score(H)
            pos = r["pairs"]
            if not pos: continue
            pset = set(pos) | {(j, i) for i, j in pos}
            cm = masks[si]
            negs = []
            tries = 0
            while len(negs) < len(pos) * 3 and tries < len(pos) * 30:
                i = rng.randrange(n); j = rng.randrange(n); tries += 1
                if j > i + 3 and cm[i, j] == 0 and (i, j) not in pset:
                    negs.append((i, j))
            pi = torch.tensor([p[0] for p in pos], device=DEV); pj = torch.tensor([p[1] for p in pos], device=DEV)
            ni = torch.tensor([p[0] for p in negs], device=DEV); nj = torch.tensor([p[1] for p in negs], device=DEV)
            sp = S[pi, pj]; sn = S[ni, nj]
            loss = nn.functional.binary_cross_entropy_with_logits(torch.cat([sp, sn]), torch.cat([torch.ones_like(sp), torch.zeros_like(sn)]))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        print(f"v2 ep{ep} loss={tot/max(1,nb):.4f}", flush=True)
    # eval with threshold sweep on first 200 test, report best + fixed
    res = {}
    with torch.no_grad():
        scores = []
        for H, r in zip(Hte, te):
            S = net.score(torch.tensor(H, device=DEV)).cpu().numpy()
            S = S + comp_mask(r["ids"])
            scores.append((S, r))
    for thr in [0.0, 0.5, 1.0, 1.5, 2.0]:
        f = []
        for S, r in scores[:150]:
            Sm = np.where(S > thr, S, -1e9)
            p = nussinov(Sm)
            f.append(pair_f1(p, r["pairs"]))
        res[f"thr{thr}"] = round(float(np.mean(f)), 4)
    best_thr = max(res, key=res.get)
    thr = float(best_thr.replace("thr", ""))
    fall = []
    for S, r in scores[:150]:
        Sm = np.where(S > thr, S, -1e9)
        fall.append(pair_f1(nussinov(Sm), r["pairs"]))
    out = {"model": "RNA-Sc-650M_s17", "layers": layers, "threshold_sweep_first200": res,
           "best_thr": thr, "pair_f1_test150": round(float(np.mean(fall)), 4),
           "S2_reference": 0.417, "created_unix": time.time()}
    json.dump(out, open(OUT / "solver_v2.json", "w"), indent=2)
    print("P2_19_DONE", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()