from __future__ import annotations
# P2.23 — solver v6: JOINT interaction scorer (MLP on [h_i,h_j,|i-j|,base-onehot]) to raise
# RECALL (v4/v5 diag: static marginal bilinear caps recall ~0.53; non-crossing DP prior is good).
# Joint features capture non-separable pair info closer to the Oracle's joint-state access.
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
OUT = BASE / "results" / "P2_23_solver_v6"
BPRNA = BASE / "data" / "bpRNA_parsed.parquet"
DEV = "cuda:0"
ALPHABET = "ACGU"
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


def prf(pred, true):
    ps, ts = set(pred), set(true)
    tp = len(ps & ts)
    p = tp / len(ps) if ps else 0.0; r = tp / len(ts) if ts else 0.0
    f = 2 * tp / (len(ps) + len(ts)) if (len(ps) + len(ts)) else 0.0
    return f, p, r


class JointMLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * d + 1 + 8, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x)

    def pair_feat(self, H, i, j, ids):
        n = H.shape[0]
        dist = abs(i - j) / max(1, n)
        bi = torch.zeros(4, device=H.device); bi[ids[i]] = 1
        bj = torch.zeros(4, device=H.device); bj[ids[j]] = 1
        return torch.cat([H[i], H[j], torch.tensor([dist], device=H.device), bi, bj])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = GPUGuard(DEV); g.check(); assert torch.cuda.is_available()
    model, ck = load_encoder(str(BASE / "weights" / "RNA-Sc-650M_s17"))
    model = model.to(DEV).half().eval()
    L = int(ck["cfg"]["arch"]["n_layers"])
    layers = [L // 3, L // 2, (2 * L) // 3, L - 1]
    tr, te = load()
    rng = random.Random(17); tr_s = rng.sample(tr, min(400, len(tr)))
    Htr = collect(model, tr_s, layers); Hte = collect(model, te[:60], layers)
    d = Htr[0].shape[1]
    del model; torch.cuda.empty_cache()
    net = JointMLP(d).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    for ep in range(3):
        order = list(range(len(tr_s))); rng.shuffle(order)
        tot = 0.0; nb = 0
        for si in order:
            r = tr_s[si]; H = torch.tensor(Htr[si], device=DEV); n = H.shape[0]
            pos = r["pairs"]
            if not pos: continue
            pset = set(pos) | {(j, i) for i, j in pos}
            negs = []
            while len(negs) < len(pos) * 3:
                i = rng.randrange(n); j = rng.randrange(n)
                if i != j and (i, j) not in pset and abs(i - j) > 3: negs.append((i, j))
            feats = torch.stack([net.pair_feat(H, i, j, r["ids"]) for i, j in pos + negs])
            lab = torch.cat([torch.ones(len(pos)), torch.zeros(len(negs))]).to(DEV)
            loss = nn.functional.binary_cross_entropy_with_logits(net(feats).squeeze(-1), lab)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        print(f"v6 ep{ep} loss={tot/max(1,nb):.4f}", flush=True)
    res = {}
    with torch.no_grad():
        for thr in [0.0, 0.5, 1.0]:
            fs = []; ps = []; rs = []
            for H, r in zip(Hte, te[:60]):
                n = len(H); Ht = torch.tensor(H, device=DEV)
                S = np.full((n, n), -1e9)
                for i in range(n):
                    for j in range(i + 4, n):
                        S[i, j] = net(net.pair_feat(Ht, i, j, r["ids"])).item()
                Sm = np.where(S > thr, S, -1e9)
                f, p, rc = prf(nussinov(Sm), r["pairs"])
                fs.append(f); ps.append(p); rs.append(rc)
            res[f"thr{thr}"] = {"f1": round(float(np.mean(fs)), 4), "prec": round(float(np.mean(ps)), 4), "rec": round(float(np.mean(rs)), 4)}
    json.dump(res, open(OUT / "solver_v6.json", "w"), indent=2)
    print("P2_23_DONE", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()