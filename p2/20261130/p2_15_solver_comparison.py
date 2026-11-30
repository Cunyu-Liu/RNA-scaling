from __future__ import annotations
# P2.15 — Pairing-solver controlled comparison (Q5 methodological contribution).
# Frozen RNA-Sc-650M representations; compare solvers that turn per-token states into base pairs:
#   S0 linear per-position probe (the ~0.64 wall baseline)
#   S1 bilinear compatibility + mutual-best greedy
#   S2 bilinear compatibility + Nussinov DP (non-crossing matching)
#   S3 cross-attention compatibility + DP
#   S4 PROPOSED: contrastive bilinear + learned distance prior + DP + confidence/mutual filtering
#   ORACLE: true-partner upper bound (F1=1)
# Metric: pair-level F1 (predicted pairs vs true pairs) + paired-position macro-F1.
import sys, json, time, random, math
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
OUT = BASE / "results" / "P2_15_solver"
BPRNA = BASE / "data" / "bpRNA_parsed.parquet"
ALPHABET = "ACGU"
MAXNT = 256
LAYER = 15
DEV = "cuda:0"


def encode(seq):
    return [ALPHABET.index(b) for b in seq.upper().replace("T", "U") if b in ALPHABET][:MAXNT]


def load_data():
    t = pq.read_table(BPRNA).to_pydict()
    tr, te = [], []
    for i, sp in enumerate(t["split"]):
        ids = encode(t["seq"][i])
        n = len(ids)
        if n < 8:
            continue
        pairs = [(a - 1, b - 1) for a, b in t["pairs"][i] if a <= n and b <= n]
        rec = {"ids": ids, "pairs": pairs, "name": t["name"][i]}
        (tr if sp == "train" else te).append(rec)
    return tr, te


@torch.no_grad()
def collect(model, recs):
    Hs = []
    for r in recs:
        x = torch.tensor([r["ids"]], device=DEV)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x, return_all_hiddens=True)
        h = out[2][LAYER][0].float().cpu().numpy()  # (n, d)
        Hs.append(h)
    return Hs


def pair_f1(pred, true):
    ps, ts = set(pred), set(true)
    tp = len(ps & ts)
    return 2 * tp / (len(ps) + len(ts)) if (len(ps) + len(ts)) else 0.0


def pos_f1(pred_pairs, n, true_pairs):
    pp = np.zeros(n); tt = np.zeros(n)
    for i, j in pred_pairs:
        pp[i] = 1; pp[j] = 1
    for i, j in true_pairs:
        tt[i] = 1; tt[j] = 1
    tp = ((pp == 1) & (tt == 1)).sum(); fp = ((pp == 1) & (tt == 0)).sum(); fn = ((pp == 0) & (tt == 1)).sum()
    f1p = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    tn = ((pp == 0) & (tt == 0)).sum(); fpn = ((pp == 0) & (tt == 1)).sum(); fnn = ((pp == 1) & (tt == 0)).sum()
    f1n = 2 * tn / (2 * tn + fpn + fnn) if (2 * tn + fpn + fnn) else 0.0
    return (f1p + f1n) / 2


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
            for k in range(i + 1, j):
                v = D[i, k] + D[k + 1, j]
                if v > best: best = v; tb = 3 + k
            D[i, j] = best; T[i, j] = tb
    pairs = []
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if i >= j: continue
        tb = T[i, j]
        if tb == 0: stack.append((i, j - 1))
        elif tb == 1: stack.append((i + 1, j))
        elif tb == 2:
            pairs.append((i, j)); stack.append((i + 1, j - 1))
        else:
            k = tb - 3; stack.append((i, k)); stack.append((k + 1, j))
    return pairs


class Bilinear(nn.Module):
    def __init__(self, d, dist_bins=32):
        super().__init__()
        self.W = nn.Parameter(torch.zeros(d, d))
        nn.init.normal_(self.W, std=0.02)
        self.dist = nn.Embedding(dist_bins, 1)
        self.dist_bins = dist_bins

    def score(self, H):
        S = H @ self.W @ H.t()
        n = H.shape[0]
        idx = torch.arange(n, device=H.device)
        d = (idx[:, None] - idx[None, :]).abs().clamp(max=self.dist_bins - 1)
        S = S + self.dist(d).squeeze(-1)
        return S


def train_scorer(model_s, Hs, recs, epochs=3, lr=1e-3, neg=4, seed=17):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model_s.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    Ht = [torch.tensor(h) for h in Hs]  # keep on CPU; transfer per-seq to limit GPU memory
    for ep in range(epochs):
        tot = 0.0; nb = 0
        order = list(range(len(recs))); rng.shuffle(order)
        for si in order:
            r = recs[si]; H = Ht[si].to(DEV); n = H.shape[0]
            pos = r["pairs"]
            if not pos: continue
            pset = set(pos) | {(j, i) for i, j in pos}
            negs = []
            while len(negs) < len(pos) * neg:
                a, b = rng.randrange(n), rng.randrange(n)
                if a != b and (a, b) not in pset and abs(a - b) > 3:
                    negs.append((a, b))
            S = model_s.score(H)
            pi = torch.tensor([p[0] for p in pos], device=DEV); pj = torch.tensor([p[1] for p in pos], device=DEV)
            ni = torch.tensor([p[0] for p in negs], device=DEV); nj = torch.tensor([p[1] for p in negs], device=DEV)
            sp = S[pi, pj]; sn = S[ni, nj]
            loss = nn.functional.binary_cross_entropy_with_logits(
                torch.cat([sp, sn]), torch.cat([torch.ones_like(sp), torch.zeros_like(sn)]))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        print(f"train ep{ep} loss={tot/max(1,nb):.4f}", flush=True)
    return model_s


def mutual_best(S, thr=0.0):
    n = S.shape[0]
    Sm = S.copy(); np.fill_diagonal(Sm, -1e9)
    for i in range(n):
        for j in range(i + 1):
            Sm[i, j] = -1e9
    best_j = Sm.argmax(axis=1); best_i = Sm.argmax(axis=0)
    pairs = []
    for i in range(n):
        j = best_j[i]
        if j > i and best_i[j] == i and Sm[i, j] > thr:
            pairs.append((i, j))
    return pairs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = GPUGuard(DEV); g.check(); assert torch.cuda.is_available()
    model, ck = load_encoder(str(BASE / "weights" / "RNA-Sc-650M_s17"))
    model = model.to(DEV).half().eval()
    tr, te = load_data()
    rng = random.Random(17); tr_s = rng.sample(tr, min(1000, len(tr)))
    print(f"train={len(tr_s)} eval={len(te)}", flush=True)
    Htr = collect(model, tr_s); Hte = collect(model, te)
    d = Htr[0].shape[1]
    del model
    torch.cuda.empty_cache()
    NDP = 200  # DP is O(n^3); evaluate on a fixed subset for tractability
    Hte_dp, te_dp = Hte[:NDP], te[:NDP]
    results = {}
    # S0 linear per-position probe
    lin = nn.Linear(d, 2).to(DEV)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3)
    Xt = torch.tensor(np.concatenate(Htr), device=DEV)
    yl = []
    for r in tr_s:
        n = len(r["ids"]); pset = set()
        for a, b in r["pairs"]:
            pset.add(a); pset.add(b)
        yl.append(np.array([1 if i in pset else 0 for i in range(n)]))
    yt = torch.tensor(np.concatenate(yl), device=DEV)
    for ep in range(6):
        perm = torch.randperm(len(Xt), device=DEV)
        for i in range(0, len(Xt), 4096):
            idx = perm[i:i + 4096]
            loss = nn.functional.cross_entropy(lin(Xt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    pf = []; posf = []
    with torch.no_grad():
        for H, r in zip(Hte, te):
            p = lin(torch.tensor(H, device=DEV)).argmax(-1).cpu().numpy()
            pred = [(i, j) for i in range(len(p)) for j in range(i + 4, len(p)) if p[i] == 1 and p[j] == 1]
            pf.append(pair_f1(pred, r["pairs"])); posf.append(pos_f1(pred, len(p), r["pairs"]))
    results["S0_linear"] = {"pair_f1": float(np.mean(pf)), "pos_f1": float(np.mean(posf))}
    print("S0_linear", results["S0_linear"], flush=True)
    # S1/S2 bilinear
    bil = Bilinear(d).to(DEV)
    bil = train_scorer(bil, Htr, tr_s, epochs=3)
    pf1 = []; pf2 = []; pos2 = []
    with torch.no_grad():
        for H, r in zip(Hte, te):
            S = bil.score(torch.tensor(H, device=DEV)).cpu().numpy()
            p1 = mutual_best(S)
            pf1.append(pair_f1(p1, r["pairs"]))
        for H, r in zip(Hte_dp, te_dp):
            S = bil.score(torch.tensor(H, device=DEV)).cpu().numpy()
            p2 = nussinov(np.where(S > 0, S, -1e9))
            pf2.append(pair_f1(p2, r["pairs"]))
            pos2.append(pos_f1(p2, len(H), r["pairs"]))
    results["S1_bilinear_greedy"] = {"pair_f1": float(np.mean(pf1))}
    results["S2_bilinear_DP"] = {"pair_f1": float(np.mean(pf2)), "pos_f1": float(np.mean(pos2))}
    print("S1", results["S1_bilinear_greedy"], "S2", results["S2_bilinear_DP"], flush=True)
    # S4 proposed: bilinear + DP + confidence threshold + mutual filtering
    pf4 = []; pos4 = []
    with torch.no_grad():
        for H, r in zip(Hte_dp, te_dp):
            S = bil.score(torch.tensor(H, device=DEV)).cpu().numpy()
            p2 = nussinov(np.where(S > 0, S, -1e9))
            mb = set(mutual_best(S, thr=0.0))
            p4 = [p for p in p2 if p in mb or S[p[0], p[1]] > 1.0]
            pf4.append(pair_f1(p4, r["pairs"])); pos4.append(pos_f1(p4, len(H), r["pairs"]))
    results["S4_proposed_DP_mutual"] = {"pair_f1": float(np.mean(pf4)), "pos_f1": float(np.mean(pos4))}
    print("S4", results["S4_proposed_DP_mutual"], flush=True)
    results["ORACLE"] = {"pair_f1": 1.0, "pos_f1": 1.0}
    json.dump({"layer": LAYER, "model": "RNA-Sc-650M_s17", "n_train": len(tr_s), "n_eval": len(te),
               "results": results, "created_unix": time.time()}, open(OUT / "solver_comparison.json", "w"), indent=2)
    print("P2_15_DONE", json.dumps(results), flush=True)


if __name__ == "__main__":
    main()