#!/usr/bin/env python3
from __future__ import annotations

"""T-P2.65 G4：外部模型（RiNALMo micro/mega/giga、NucleicBERT）求解器零样本到多数据集。

每模型按 P2.42 协议在 bpRNA train900/val100 训冻结老师+FT头并**持久化**（P2.42 未存头），
校准 params/w_base 在 bpRNA val 选定冻结；零样本 v15（FT top4 + K10 池 + GC 堆叠）到 9 数据集。
模型自适应：top4=末四层[L-4..L-1]，avg4=[L//3,L//2,2L//3,L-1]（与 P2.42 cache manifest 一致）。
关键：目标集冻结 avg4 hidden 在 FT 修改 enc 之前用新鲜冻结 enc 预算（FT 改 top4 含 L-1∈avg4）。
3 种子，逐序列 pair-F1 macro，配对 CI。需 GPU + llr_env（multimolecule/rna-ft-eval）。
产物 results/P2_65_generalize/external/<model>/<ds>.json + 头 ckpt + summary。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_25_solver_candidate_recall as p25  # noqa: E402
import p2_26_solver_v8_calibration as p26  # noqa: E402
import p2_28_solver_benchmark as p28  # noqa: E402
import p2_27_solver_v9_listwise_v2 as v9  # noqa: E402
import p2_43_top_finetune as p43  # noqa: E402
import p2_45_focal_k20 as p45  # noqa: E402
import p2_58_focal_stack as p58  # noqa: E402
from p2_42_external_adapter import load_external  # noqa: E402
from p2_42_run_solver import make_pools_k, paired_ci  # noqa: E402

BASE = p25.BASE
OUT_ROOT = BASE / "results" / "P2_65_generalize"
P42_ROOT = BASE / "results" / "P2_42_generalize"
SEEDS = [2701, 2702, 2703]


def encode_hidden(enc, recs, layers, device):
    p43.TOP_LAYERS = layers
    out = []
    with torch.no_grad():
        for rec in recs:
            out.append(p43.encode_ft(enc, rec["ids"], device, False).float().cpu().numpy())
    return out


def load_target(name):
    recs = json.loads((OUT_ROOT / name / "records.json").read_text())
    for r in recs:
        r["pairs"] = [tuple(p) for p in r["pairs"]]
    return recs


def build_bpRNA():
    train_pool, test_pool = p25.load_records()
    trn, val, te = p28.build_split(train_pool, test_pool)
    if len(trn) != 900 or len(val) != 100 or len(te) != 150:
        raise RuntimeError(f"split sizes {len(trn)}/{len(val)}/{len(te)}")
    return {"train": trn, "val": val, "test": te}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--datasets", default=None)
    ap.add_argument("--focal", action="store_true", help="add v16 focal-K20+stack arm (best variant; use for giga)")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    model = args.model
    out_dir = OUT_ROOT / "external" / model
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "summary.json").exists():
        print(f"G4 SKIP {model} (summary exists)", flush=True)
        return
    enc, sha, top4 = load_external(model, args.device)
    L = enc.n_layers
    avg4 = [L // 3, L // 2, (2 * L) // 3, L - 1]
    d = {"RiNALMo-micro": 480, "RiNALMo-mega": 640, "RiNALMo-giga": 1280}.get(model)
    records = build_bpRNA()
    cache = P42_ROOT / model / "hidden_cache"
    manifest = json.loads((cache / "manifest.json").read_text())
    if manifest["encoder_weight_sha256"] != sha:
        raise RuntimeError(f"{model} encoder sha mismatch vs P2.42 cache")
    hidden, _ = v9.load_p28_hidden(cache, records, manifest["layers"]["avg4"], sha, model)
    if d is None:
        d = hidden["train"][0].shape[1]
    _order = ["pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard", "testsetb", "rfam_temporal", "bprna_ts0", "archiveii"]
    names = args.datasets.split(",") if args.datasets else [n for n in _order if (OUT_ROOT / n / "records.json").exists()]
    targets = {nm: load_target(nm) for nm in names}
    # 预算目标集冻结 avg4 hidden（FT 之前，新鲜冻结 enc）
    p43.TOP_LAYERS = avg4
    tgt_frozen = {nm: encode_hidden(enc, recs, avg4, args.device) for nm, recs in targets.items()}
    print(f"G4 {model} L={L} d={d} top4={top4} avg4={avg4} targets={names}", flush=True)

    arms = ["baseline_frozen", "v15_ft_stack"] + (["v16_focal_stack"] if args.focal else [])
    per_ds = {nm: {"per_seed": {}, "per_seq": {a: {} for a in arms}} for nm in names}

    def reset_top(enc, base):
        for li in top4:
            enc.blocks[li].load_state_dict(base[li])

    def set_grad(enc):
        for p in enc.parameters():
            p.requires_grad = False
        for li in top4:
            for p in enc.blocks[li].parameters():
                p.requires_grad = True

    base_top = {li: {kk: vv.detach().clone() for kk, vv in enc.blocks[li].state_dict().items()} for li in top4}
    for seed in seeds:
        reset_top(enc, base_top)  # 还原冻结 top4，不重载整编码器（避免显存累积 OOM）
        torch.cuda.empty_cache()
        teacher, _ = v9.train_teacher(hidden["train"], records["train"], d, args.device, seed, f"teacher_{model}")
        pools10 = {s: make_pools_k(teacher, hidden[s], records[s], args.device, 10) for s in records}
        pools20 = {s: make_pools_k(teacher, hidden[s], records[s], args.device, 20) for s in records} if args.focal else None
        torch.save(teacher.state_dict(), out_dir / f"teacher_seed{seed}.pt")
        pb, _, _, _ = v9.calibrate(*v9.arm_scores(teacher, hidden["val"], records["val"], args.device), records["val"], pools10["val"])
        # ---- v15: BCE K10 FT + GC stack ----
        p43.TOP_LAYERS = top4
        reset_top(enc, base_top); set_grad(enc)
        head = p25.JointMLP(d).to(args.device)
        p43.train_ft(enc, head, records["train"], pools10["train"], records["val"], pools10["val"], args.device, seed, f"FT_{model}")
        torch.save({"head": head.state_dict(), "top": {li: enc.blocks[li].state_dict() for li in top4}}, out_dir / f"finetune_FT_seed{seed}.pt")
        rv, bv = p43.arm_scores_ft(enc, head, records["val"], args.device)
        params, _, _, _ = v9.calibrate(rv, bv, records["val"], pools10["val"])
        w_base, _ = p58.calibrate_w(rv, bv, records["val"], pools10["val"], params)
        (out_dir / f"calib_seed{seed}.json").write_text(json.dumps({"params": params, "w_base": w_base, "top4": top4, "avg4": avg4}))
        # ---- v16: focal K20 FT + GC stack (best variant) ----
        if args.focal:
            p43.TOP_LAYERS = top4; p45.TOP_LAYERS = top4
            reset_top(enc, base_top); set_grad(enc)
            head20 = p25.JointMLP(d).to(args.device)
            p45.train_ft_focal(enc, head20, records["train"], pools20["train"], records["val"], pools20["val"], args.device, seed, f"FT20F_{model}")
            torch.save({"head": head20.state_dict(), "top": {li: enc.blocks[li].state_dict() for li in top4}}, out_dir / f"finetune_FT20F_seed{seed}.pt")
            rv20, bv20 = p43.arm_scores_ft(enc, head20, records["val"], args.device)
            params20, _, _, _ = v9.calibrate(rv20, bv20, records["val"], pools20["val"])
            w_base20, _ = p58.calibrate_w(rv20, bv20, records["val"], pools20["val"], params20)
            (out_dir / f"calib20_seed{seed}.json").write_text(json.dumps({"params": params20, "w_base": w_base20}))
        # ---- 零样本到各目标集 ----
        for nm in names:
            recs = targets[nm]
            pool10_t = make_pools_k(teacher, tgt_frozen[nm], recs, args.device, 10)
            m_base = p26.evaluate(*v9.arm_scores(teacher, tgt_frozen[nm], recs, args.device), recs, pool10_t, **pb)
            # v15 scoring needs v15 enc state: reload v15 ckpt
            p43.TOP_LAYERS = top4
            reset_top(enc, base_top)
            ck15 = torch.load(out_dir / f"finetune_FT_seed{seed}.pt", map_location=args.device)
            for li in top4:
                enc.blocks[li].load_state_dict(ck15["top"][li])
            head.load_state_dict(ck15["head"]); enc.eval(); head.eval()
            raw15, bon15 = p43.arm_scores_ft(enc, head, recs, args.device)
            m15 = p58.evaluate_gc(raw15, bon15, recs, pool10_t, w_base, **params)
            entry = {"baseline_frozen": m_base["f1"], "v15_ft_stack": m15["f1"],
                     "v15_precision": m15["precision"], "v15_recall": m15["recall"]}
            per_ds[nm]["per_seq"]["baseline_frozen"][seed] = [float(x) for x in m_base["per_sequence"]["f1"]]
            per_ds[nm]["per_seq"]["v15_ft_stack"][seed] = [float(x) for x in m15["per_sequence"]["f1"]]
            if args.focal:
                pool20_t = make_pools_k(teacher, tgt_frozen[nm], recs, args.device, 20)
                reset_top(enc, base_top)
                ck20 = torch.load(out_dir / f"finetune_FT20F_seed{seed}.pt", map_location=args.device)
                for li in top4:
                    enc.blocks[li].load_state_dict(ck20["top"][li])
                head20.load_state_dict(ck20["head"]); enc.eval(); head20.eval()
                raw16, bon16 = p43.arm_scores_ft(enc, head20, recs, args.device)
                m16 = p58.evaluate_gc(raw16, bon16, recs, pool20_t, w_base20, **params20)
                entry["v16_focal_stack"] = m16["f1"]; entry["v16_precision"] = m16["precision"]; entry["v16_recall"] = m16["recall"]
                per_ds[nm]["per_seq"]["v16_focal_stack"][seed] = [float(x) for x in m16["per_sequence"]["f1"]]
            per_ds[nm]["per_seed"][seed] = entry
            print(f"G4 {model} {nm} seed{seed} {json.dumps(entry)}", flush=True)
    summary = {"model": model, "n_layers": L, "hidden_dim": d, "top4": top4, "avg4": avg4,
               "encoder_sha256": sha, "seeds": seeds, "arms": arms, "datasets": {}}
    for nm in names:
        ps = per_ds[nm]["per_seed"]; n = len(targets[nm])
        agg = {a: float(np.mean([ps[s][a] for s in seeds])) for a in arms}
        sd = {a: float(np.std([ps[s][a] for s in seeds], ddof=1)) for a in arms}
        sm = {a: [float(np.mean([per_ds[nm]["per_seq"][a][s][i] for s in seeds])) for i in range(n)] for a in arms}
        delta = [sm["v15_ft_stack"][i] - sm["baseline_frozen"][i] for i in range(n)]
        ds_entry = {"n_records": n, "per_seed": ps, "aggregate": agg, "sd": sd,
                    "best_arm": max(arms, key=lambda a: agg[a]),
                    "delta_v15_baseline": {"mean": float(np.mean(delta)), "ci95": paired_ci(delta, 6521)}}
        if args.focal:
            d16 = [sm["v16_focal_stack"][i] - sm["v15_ft_stack"][i] for i in range(n)]
            ds_entry["delta_v16_v15"] = {"mean": float(np.mean(d16)), "ci95": paired_ci(d16, 6522)}
        summary["datasets"][nm] = ds_entry
        (out_dir / f"{nm}.json").write_text(json.dumps(ds_entry, indent=1))
    summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"G4_MODEL_DONE {model} {json.dumps({nm: summary['datasets'][nm]['aggregate'] for nm in names})}", flush=True)


if __name__ == "__main__":
    main()