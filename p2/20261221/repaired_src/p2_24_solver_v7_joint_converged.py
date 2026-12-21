from __future__ import annotations
# P2.24 — solver v7: joint interaction scorer trained TO CONVERGENCE (val early-stop),
# hard-negative mining, val-calibrated threshold, test150 protocol (same ladder as v3).
# Mechanism: v4 diag (AUC .949 / recall .533) + v6 (60seq: recall .575 up, precision .523 down,
# undertrained 400seq x 3ep) -> joint access raises recall; convergence + hard negatives +
# calibration must convert it into F1 without precision collapse. Oracle: joint state suffices.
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
OUT = BASE / "results" / "P2_24_solver_v7"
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


def prf(pred, true):
    ps, ts = set(pred), set(true)
    tp = len(ps & ts)
    p = tp / len(ps) if ps else 0.0; r = tp / len(ts) if ts else 0.0
    f = 2 * tp / (len(ps) + len(ts)) if (len(ps) + len(ts)) else 0.0
    return f, p, r


class JointMLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * d + 1 + 8, 512), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x)


def pair_feats(H, ids, pairs):
    n = H.shape[0]
    ii = torch.tensor([p[0] for p in pairs], device=H.device)
    jj = torch.tensor([p[1] for p in pairs], device=H.device)
    dist = (jj - ii).float().abs() / max(1, n)
    bi = torch.nn.functional.one_hot(torch.tensor(ids, device=H.device)[ii], 4).float()
    bj = torch.nn.functional.one_hot(torch.tensor(ids, device=H.device)[jj], 4).float()
    return torch.cat([H[ii], H[jj], dist.unsqueeze(1), bi, bj], dim=1)


def soft_comp_bonus(ids, pairs, w=0.5):
    b = torch.zeros(len(pairs))
    for k, (i, j) in enumerate(pairs):
        if ids[j] in COMP.get(ids[i], set()):
            b[k] = w
    return b


def mine_negs(r, rng, k=3):
    n = len(r["ids"]); pos = r["pairs"]
    pset = set(pos) | {(j, i) for i, j in pos}
    negs = []
    for (i, j) in pos:
        d = j - i
        cands = []
        for _ in range(8):  # near-distance negatives
            di = rng.randrange(max(1, n - 4))
            dj = di + max(4, d + rng.randint(-3, 3))
            if dj < n and (di, dj) not in pset: cands.append((di, dj))
        for _ in range(8):  # same-complement-class negatives
            di = rng.randrange(n - 4)
            opts = [dj for dj in range(di + 4, n) if r["ids"][dj] in COMP.get(r["ids"][di], set()) and (di, dj) not in pset]
            if opts: cands.append((di, rng.choice(opts)))
        while len(cands) < k:
            di = rng.randrange(n); dj = rng.randrange(n)
            if di != dj and abs(di - dj) > 3 and (di, dj) not in pset: cands.append((di, dj))
        negs.extend(cands[:k])
    return negs


@torch.no_grad()
def score_all(net, H, ids, bonus=0.0):
    n = H.shape[0]
    pairs = [(i, j) for i in range(n) for j in range(i + 4, n)]
    S = np.full((n, n), -1e9)
    if not pairs: return S
    for s in range(0, len(pairs), 8192):
        chunk = pairs[s:s + 8192]
        f = pair_feats(H, ids, chunk)
        v = net(f).squeeze(-1).float().cpu().numpy()
        if bonus:
            v = v + soft_comp_bonus(ids, chunk, bonus).numpy()
        for (i, j), x in zip(chunk, v): S[i, j] = x
    return S


def eval_arm(net, Hte, te, thr, bonus):
    fs = []; ps = []; rs = []
    for H, r in zip(Hte, te):
        Ht = torch.tensor(H, device=DEV)
        S = score_all(net, Ht, r["ids"], bonus)
        Sm = np.where(S > thr, S, -1e9)
        f, p, rc = prf(nussinov(Sm), r["pairs"])
        fs.append(f); ps.append(p); rs.append(rc)
    return {"f1": round(float(np.mean(fs)), 4), "prec": round(float(np.mean(ps)), 4),
            "rec": round(float(np.mean(rs)), 4)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = GPUGuard(DEV); g.check(); assert torch.cuda.is_available()
    model, ck = load_encoder(str(BASE / "weights" / "RNA-Sc-650M_s17"))
    model = model.to(DEV).half().eval()
    L = int(ck["cfg"]["arch"]["n_layers"])
    layers = [L // 3, L // 2, (2 * L) // 3, L - 1]
    tr, te = load()
    rng = random.Random(17)
    tr_s = rng.sample(tr, min(1000, len(tr)))
    rng.shuffle(tr_s)
    nval = 100
    trn, val = tr_s[:-nval], tr_s[-nval:]
    te150 = te[:150]
    Htrn = collect(model, trn, layers); Hval = collect(model, val, layers)
    Hte = collect(model, te150, layers)
    d = Htrn[0].shape[1]
    del model; torch.cuda.empty_cache()
    net = JointMLP(d).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    curve = []; best_val = 1e9; best_ep = -1; best_state = None; patience = 6
    for ep in range(60):
        order = list(range(len(trn))); rng.shuffle(order)
        tot = 0.0; nb = 0
        net.train()
        for si in order:
            r = trn[si]; H = torch.tensor(Htrn[si], device=DEV)
            pos = r["pairs"]
            if not pos: continue
            negs = mine_negs(r, rng, 3)
            feats = pair_feats(H, r["ids"], pos + negs)
            lab = torch.cat([torch.ones(len(pos)), torch.zeros(len(negs))]).to(DEV)
            loss = nn.functional.binary_cross_entropy_with_logits(net(feats).squeeze(-1), lab)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        net.eval()
        with torch.no_grad():
            vt = 0.0; vn = 0
            for H, r in zip(Hval, val):
                if not r["pairs"]: continue
                Ht = torch.tensor(H, device=DEV)
                negs = mine_negs(r, rng, 3)
                f = pair_feats(Ht, r["ids"], r["pairs"] + negs)
                lab = torch.cat([torch.ones(len(r["pairs"])), torch.zeros(len(negs))]).to(DEV)
                vt += nn.functional.binary_cross_entropy_with_logits(net(f).squeeze(-1), lab).item(); vn += 1
        vl = vt / max(1, vn)
        curve.append({"ep": ep, "train": round(tot / max(1, nb), 4), "val": round(vl, 4)})
        print(f"v7 ep{ep} train={tot/max(1,nb):.4f} val={vl:.4f}", flush=True)
        if vl < best_val - 1e-4:
            best_val = vl; best_ep = ep
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if ep - best_ep >= patience:
            print(f"v7 EARLY_STOP ep{ep} best_ep{best_ep} best_val{best_val:.4f}", flush=True)
            break
    net.load_state_dict(best_state)
    net.eval()
    # threshold calibration on VAL (not test), both arms
    sweep = {}
    for thr in [0.0, 0.5, 1.0, 1.5, 2.0]:
        a = eval_arm(net, Hval, val, thr, 0.0)
        b = eval_arm(net, Hval, val, thr, 0.5)
        sweep[f"thr{thr}"] = {"armA_joint": a, "armB_joint_softcomp": b}
    thrA = max(sweep, key=lambda k: sweep[k]["armA_joint"]["f1"])
    thrB = max(sweep, key=lambda k: sweep[k]["armB_joint_softcomp"]["f1"])
    tA = float(thrA[3:]); tB = float(thrB[3:])
    resA = eval_arm(net, Hte, te150, tA, 0.0)
    resB = eval_arm(net, Hte, te150, tB, 0.5)
    out = {"protocol": "test150 (te[:150]), same ladder as v3/S2",
           "n_train": len(trn), "n_val": nval, "best_ep": best_ep, "best_val": round(best_val, 4),
           "loss_curve": curve, "thrA": tA, "thrB": tB, "val_sweep": sweep,
           "armA_joint_test150": resA, "armB_joint_softcomp_test150": resB,
           "v3_reference_test150": 0.5011, "S2_reference_test150": 0.417,
           "created_unix": time.time()}
    json.dump(out, open(OUT / "solver_v7.json", "w"), indent=1)
    torch.save(best_state, OUT / "jointmlp_best.pt")
    print("P2_24_DONE", json.dumps({"best_ep": best_ep, "armA": resA, "armB": resB}), flush=True)


if __name__ == "__main__":
    main()