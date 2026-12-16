#!/usr/bin/env python3
from __future__ import annotations

"""T-P2.71 迭代思路4：上下文窗口配对打分（target 选择 gap 瓶颈）。

现有 JointMLP 配对特征 = [h_i,h_j,|j-i|/n,onehot_i,onehot_j]（仅两点）。本卡扩展局部邻域上下文：
[h_i,h_j, h_{i-1},h_{i+1},h_{j-1},h_{j+1}, |j-i|/n, onehot_i, onehot_j]（越界置 0），
捕获堆叠/局部上下文→提升配对判别力。在 bpRNA giga 冻结 avg4 cache 上训头（K20 池 pointwise pool-BCE，
同 G4fast 协议），校准 val，零样本到 8 数据集（同 G4fast 评测），3 种子。需 GPU+llr_env。
产物 P2_71_context/<ds>.json。lm 骨架复用 p2_65_frozen_stack 的 encode_frozen/target 流程。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_25_solver_candidate_recall as p25  # noqa: E402
import p2_26_solver_v8_calibration as p26  # noqa: E402
import p2_27_solver_v9_listwise_v2 as v9  # noqa: E402
import p2_28_solver_benchmark as p28  # noqa: E402
import p2_43_top_finetune as p43  # noqa: E402
import p2_58_focal_stack as p58  # noqa: E402
from p2_42_external_adapter import load_external  # noqa: E402
from p2_42_run_solver import make_pools_k, paired_ci  # noqa: E402

BASE = p25.BASE
OUT_ROOT = BASE / "results" / "P2_65_generalize"
GIGA = OUT_ROOT / "external_fast" / "RiNALMo-giga"
P42 = BASE / "results" / "P2_42_generalize" / "RiNALMo-giga" / "hidden_cache"
OUT = BASE / "results" / "P2_71_context"
SEEDS = [2701, 2702, 2703]
AVG4 = [11, 16, 22, 32]
D = 1280
TOP4 = [29, 30, 31, 32]
VAL_SUB = 25
ORDER = ["archiveii", "testsetb", "rfam_temporal", "bprna_ts0", "pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard"]


class CtxJointMLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6 * d + 1 + 8, 512), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x)


def pair_features_ctx(h, ids, pairs):
    n = h.shape[0]
    ii = torch.tensor([a for a, _ in pairs], device=h.device)
    jj = torch.tensor([b for _, b in pairs], device=h.device)
    dist = (jj - ii).float().abs() / max(1, n)
    tok = torch.tensor(ids, device=h.device)
    z = torch.zeros(h.shape[1], device=h.device, dtype=h.dtype)
    imp = lambda idx, m: h[idx] if (0 <= m < n) else z
    im1 = torch.stack([imp(i - 1, int(i - 1)) for i in ii])
    ip1 = torch.stack([imp(i + 1, int(i + 1)) for i in ii])
    jm1 = torch.stack([imp(j - 1, int(j - 1)) for j in jj])
    jp1 = torch.stack([imp(j + 1, int(j + 1)) for j in jj])
    oh = lambda t: torch.nn.functional.one_hot(t, 4).float()
    return torch.cat([h[ii], h[jj], im1, ip1, jm1, jp1, dist.unsqueeze(1), oh(tok[ii]), oh(tok[jj])], dim=1)


def score_all_ctx(net, h, ids, batch=4096):
    n = h.shape[0]
    pairs = [(i, j) for i in range(n) for j in range(i + 4, n)]
    scores = np.full((n, n), -1e9, dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(pairs), batch):
            chunk = pairs[s:s + batch]
            feats = pair_features_ctx(h, ids, chunk)
            vals = net(feats).squeeze(-1).float().cpu().numpy()
            for (i, j), v in zip(chunk, vals):
                scores[i, j] = v
    return scores


def train_head(hidden_tr, recs_tr, pools_tr, hidden_val, recs_val, pools_val, seed, device, tag):
    net = CtxJointMLP(D).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    torch.manual_seed(seed)
    best_loss = float("inf"); best_state = None; best_ep = -1
    for ep in range(40):
        order = list(range(len(recs_tr))); np.random.RandomState(seed + ep).shuffle(order)
        net.train(); tot = 0.0; cnt = 0
        for si in order:
            rec = recs_tr[si]; pool = sorted(pools_tr[si])
            if not pool:
                continue
            true = p25.normalize_pairs(rec["pairs"])
            labels = torch.tensor([1.0 if p in true else 0.0 for p in pool], device=device)
            if labels.sum() == 0:
                continue
            h = torch.tensor(hidden_tr[si], device=device)
            logits = net(pair_features_ctx(h, rec["ids"], pool)).squeeze(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()); cnt += 1
        net.eval(); vt = 0.0; vc = 0
        with torch.no_grad():
            for si in range(len(recs_val)):
                rec = recs_val[si]; pool = sorted(pools_val[si])
                if not pool:
                    continue
                true = p25.normalize_pairs(rec["pairs"])
                labels = torch.tensor([1.0 if p in true else 0.0 for p in pool], device=device)
                if labels.sum() == 0:
                    continue
                h = torch.tensor(hidden_val[si], device=device)
                logits = net(pair_features_ctx(h, rec["ids"], pool)).squeeze(-1)
                vt += float(nn.functional.binary_cross_entropy_with_logits(logits, labels)); vc += 1
        vl = vt / max(1, vc)
        if vl < best_loss - 1e-5:
            best_loss = vl; best_ep = ep; best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if ep - best_ep >= 6:
            break
    if best_state is None:
        raise RuntimeError("no ckpt")
    net.load_state_dict(best_state); net.eval()
    print(f"CtxHead {tag} best_ep={best_ep} val_bce={best_loss:.5f}", flush=True)
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "summary.json").exists():
        print("P2.71 SKIP"); return
    enc, sha, _ = load_external("RiNALMo-giga", args.device)
    p43.TOP_LAYERS = AVG4
    tr_pool, te_pool = p25.load_records()
    trn, val, te = p28.build_split(tr_pool, te_pool)
    records = {"train": trn, "val": val}
    manifest = json.loads((P42 / "manifest.json").read_text())
    hidden, _ = v9.load_p28_hidden(P42, {"train": trn, "val": val}, manifest["layers"]["avg4"], sha, "RiNALMo-giga")
    names = [n for n in ORDER if (OUT_ROOT / n / "records.json").exists()]
    targets = {}
    for nm in names:
        recs = json.loads((OUT_ROOT / nm / "records.json").read_text())
        for r in recs:
            r["pairs"] = [tuple(p) for p in r["pairs"]]
        targets[nm] = recs
    print("P2.71 encoding targets...", flush=True)
    tgt = {nm: [p43.encode_ft(enc, r["ids"], args.device, False).float().cpu().numpy() for r in recs] for nm, recs in targets.items()}
    per_ds = {nm: {"per_seed": {}, "per_seq": {"ctx": {}, "baseline": {}}} for nm in names}
    for seed in seeds:
        ck = torch.load(GIGA / f"heads_seed{seed}.pt", map_location=args.device)
        teacher = p25.JointMLP(D).to(args.device); teacher.load_state_dict(ck["teacher"]); teacher.eval()
        pools_tr = make_pools_k(teacher, hidden["train"], trn, args.device, 20)
        pools_val = make_pools_k(teacher, hidden["val"], val, args.device, 20)
        net = train_head(hidden["train"], trn, pools_tr, hidden["val"], val, pools_val, seed, args.device, f"ctx_seed{seed}")
        torch.save(net.state_dict(), OUT / f"ctx_head_seed{seed}.pt")
        val_sub = val[:VAL_SUB]; hid_val_sub = hidden["val"][:VAL_SUB]
        rv = [score_all_ctx(net, torch.tensor(h, device=args.device), r["ids"]) for h, r in zip(hid_val_sub, val_sub)]
        bv = [p26.bonus_matrix(r["ids"]) for r in val_sub]
        pv = pools_val[:VAL_SUB]
        params, _, _, _ = v9.calibrate(rv, bv, val_sub, pv)
        w_base, _ = p58.calibrate_w(rv, bv, val_sub, pv, params)
        for nm in names:
            recs = targets[nm]
            pool_t = make_pools_k(teacher, tgt[nm], recs, args.device, 20)
            raw = [score_all_ctx(net, torch.tensor(h, device=args.device), r["ids"]) for h, r in zip(tgt[nm], recs)]
            bon = [p26.bonus_matrix(r["ids"]) for r in recs]
            m_ctx = p58.evaluate_gc(raw, bon, recs, pool_t, w_base, **params)
            rb, bb = v9.arm_scores(teacher, tgt[nm], recs, args.device)
            cal = json.loads((GIGA / f"calib_seed{seed}.json").read_text())
            m_base = p58.evaluate_gc(rb, bb, recs, pool_t, cal["w20"], **cal["params20"])
            per_ds[nm]["per_seed"][seed] = {"ctx": m_ctx["f1"], "baseline_giga": m_base["f1"], "params": params, "w_base": w_base}
            for a, mm in (("ctx", m_ctx), ("baseline", m_base)):
                per_ds[nm]["per_seq"].setdefault(a, {})[seed] = [float(x) for x in mm["per_sequence"]["f1"]]
            print(f"P2.71 {nm} seed{seed} ctx={m_ctx['f1']:.4f} base={m_base['f1']:.4f}", flush=True)
    summary = {"seeds": seeds, "datasets": {}}
    for nm in names:
        ps = per_ds[nm]["per_seed"]; n = len(targets[nm])
        agg = {a: float(np.mean([ps[s][a] for s in seeds])) for a in ("ctx", "baseline_giga")}
        sm = {a: [float(np.mean([per_ds[nm]["per_seq"][a][s][i] for s in seeds])) for i in range(n)] for a in ("ctx", "baseline")}
        d = [sm["ctx"][i] - sm["baseline"][i] for i in range(n)]
        summary["datasets"][nm] = {"n_records": n, "per_seed": ps, "aggregate": agg,
                                   "delta_ctx_baseline": {"mean": float(np.mean(d)), "ci95": paired_ci(d, 6711)}}
        (OUT / f"{nm}.json").write_text(json.dumps(summary["datasets"][nm], indent=1))
    summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"P2.71_DONE {json.dumps({nm: {a: round(summary['datasets'][nm]['aggregate'][a], 4) for a in ('ctx','baseline_giga')} for nm in names})}", flush=True)


if __name__ == "__main__":
    main()