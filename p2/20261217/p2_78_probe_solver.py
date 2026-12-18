from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import p2_24_solver_v7_joint_converged as p24
import p2_25_solver_candidate_recall as p25
import p2_26_solver_v8_calibration as p26
import p2_27_solver_v9_listwise_v2 as v9
import p2_28_solver_benchmark as p28
import p2_42_run_solver as p42
import p2_43_top_finetune as p43
import p2_58_focal_stack as p58
import p2_65_mea_generalize as p65mea
from p2_42_external_adapter import load_external

BASE = p25.BASE
OUT_ROOT = BASE / "results" / "P2_78_probe_solver"
SEEDS = [2701, 2702, 2703]
DATASETS = ["archiveii", "testsetb", "rfam_temporal", "bprna_ts0", "pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard"]
PROBE_ARMS = ["S0_linear_position_probe", "S2_bilinear_DP", "naive_pair_MLP"]
GIGA_MANIFEST_SHA = "0050ec1fbe419a7199b8fb2579a4c6030302a898982a3cc1201eeea72d95a3ae"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")
    tmp.replace(path)


def load_target(name: str) -> list[dict]:
    recs = json.loads((BASE / "results/P2_65_generalize" / name / "records.json").read_text())
    for rec in recs:
        rec["pairs"] = [tuple(p) for p in rec["pairs"]]
    return recs


def load_bpRNA(model: str) -> tuple[dict, dict, list[int], str]:
    records = p42.build_records()
    if model == "RNA-Sc-650M_s17":
        cache = BASE / "results/P2_28_solver_benchmark/hidden_cache"
    else:
        cache = BASE / "results/P2_42_generalize" / model / "hidden_cache"
    manifest = json.loads((cache / "manifest.json").read_text())
    if model == "RiNALMo-giga" and sha256(cache / "manifest.json") != GIGA_MANIFEST_SHA:
        raise RuntimeError("giga cache manifest hash mismatch")
    layers = manifest["layers"]["avg4"]
    hidden, _ = v9.load_p28_hidden(cache, records, layers, manifest["encoder_weight_sha256"], model)
    return records, hidden, layers, manifest["encoder_weight_sha256"]


def encode_target_cache(enc, recs: list[dict], layers: list[int], device: str, cache_dir: Path, model: str, weight_sha: str) -> list[np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    signature = [p28.record_signature(r) for r in recs]
    expected = {"model": model, "encoder_weight_sha256": weight_sha, "layers": layers, "records": signature}
    manifest_path = cache_dir / "manifest.json"
    valid = manifest_path.exists() and json.loads(manifest_path.read_text()) == expected
    p43.TOP_LAYERS = layers
    arrays = []
    for idx, rec in enumerate(recs):
        path = cache_dir / f"avg4_{idx:04d}.npy"
        if valid and path.exists():
            arrays.append(np.load(path))
            continue
        arr = p43.encode_ft(enc, rec["ids"], device, False).float().cpu().numpy()
        tmp = path.with_suffix(".npy.tmp")
        with tmp.open("wb") as handle:
            np.save(handle, arr)
        tmp.replace(path)
        arrays.append(arr)
    if not valid:
        atomic_json(manifest_path, expected)
    return arrays


def seedmean(per_seq: dict, seeds: list[int], n: int) -> list[float]:
    return [float(np.mean([per_seq[str(s)][i] for s in seeds])) for i in range(n)]


def aggregate_arm(per_seed: dict, per_seq: dict, seeds: list[int]) -> dict:
    vals = [per_seed[str(s)]["f1"] for s in seeds]
    return {
        "per_seed": per_seed,
        "mean": float(np.mean(vals)),
        "sd": float(np.std(vals, ddof=1)),
        "per_sequence_f1": {str(s): per_seq[str(s)] for s in seeds},
    }


def train_s0(hidden: dict, records: dict, device: str, seed: int):
    p28.INIT_SEED = seed
    p28.VAL_NEG_SEED = seed + 1000
    return p28.train_linear_probe(hidden["train"], records["train"], hidden["val"], records["val"], device)


def train_s2(hidden: dict, records: dict, device: str, seed: int):
    p28.INIT_SEED = seed
    p28.VAL_NEG_SEED = seed + 1000
    d = hidden["train"][0].shape[1]
    torch.manual_seed(seed)
    net = p28.p20.Bilinear(d).to(device)
    net, info = p28.train_pair_scorer(net, hidden["train"], records["train"], hidden["val"], records["val"], device, 4, f"S2_seed{seed}")
    return net, info


def raw_bilinear(net, hidden: list[np.ndarray], recs: list[dict], device: str) -> list[np.ndarray]:
    out = []
    with torch.no_grad():
        for h in hidden:
            out.append(net.score(torch.tensor(h, device=device)).float().cpu().numpy())
    return out


def raw_v7(net, hidden: list[np.ndarray], recs: list[dict], device: str) -> list[np.ndarray]:
    out = []
    with torch.no_grad():
        for h, rec in zip(hidden, recs):
            out.append(p24.score_all(net, torch.tensor(h, device=device), rec["ids"], 0.5))
    return out


def train_v7(hidden: dict, records: dict, device: str, seed: int):
    d = hidden["train"][0].shape[1]
    torch.manual_seed(seed)
    net = p25.JointMLP(d).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    rng = random.Random(seed)
    best_loss, best_ep, best_state = float("inf"), -1, None
    curve = []
    for ep in range(60):
        order = list(range(len(records["train"])))
        rng.shuffle(order)
        net.train()
        total, count = 0.0, 0
        for si in order:
            rec = records["train"][si]
            if not rec["pairs"]:
                continue
            H = torch.tensor(hidden["train"][si], device=device)
            negs = p24.mine_negs(rec, rng, 3)
            feats = p24.pair_feats(H, rec["ids"], rec["pairs"] + negs)
            labels = torch.cat([torch.ones(len(rec["pairs"])), torch.zeros(len(negs))]).to(device)
            loss = nn.functional.binary_cross_entropy_with_logits(net(feats).squeeze(-1), labels)
            opt.zero_grad(); loss.backward(); opt.step()
            total += float(loss.detach()); count += 1
        net.eval()
        vt, vn = 0.0, 0
        with torch.no_grad():
            for si, rec in enumerate(records["val"]):
                if not rec["pairs"]:
                    continue
                H = torch.tensor(hidden["val"][si], device=device)
                negs = p24.mine_negs(rec, rng, 3)
                feats = p24.pair_feats(H, rec["ids"], rec["pairs"] + negs)
                labels = torch.cat([torch.ones(len(rec["pairs"])), torch.zeros(len(negs))]).to(device)
                vt += float(nn.functional.binary_cross_entropy_with_logits(net(feats).squeeze(-1), labels)); vn += 1
        val_loss = vt / max(1, vn)
        curve.append({"epoch": ep, "train_bce": total / max(1, count), "val_bce": val_loss})
        if val_loss < best_loss - 1e-4:
            best_loss, best_ep = val_loss, ep
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if ep - best_ep >= 6:
            break
    if best_state is None:
        raise RuntimeError("v7 training failed")
    net.load_state_dict(best_state); net.eval()
    return net, {"best_epoch": best_ep, "best_val_bce": best_loss, "curve": curve}


def decode_v7(raw: list[np.ndarray], recs: list[dict], threshold: float) -> list[set[tuple[int, int]]]:
    preds = []
    for mat in raw:
        pred = p24.nussinov(np.where(mat > threshold, mat, -1e9))
        preds.append({(int(i), int(j)) for i, j in pred})
    return preds


def select_v7_threshold(raw: list[np.ndarray], recs: list[dict]) -> tuple[float, dict]:
    sweep, best_key, best_thr = {}, None, None
    for thr in [0.0, 0.5, 1.0, 1.5, 2.0]:
        metrics = p28.evaluate_preds(decode_v7(raw, recs, thr), recs)
        sweep[str(thr)] = {k: metrics[k] for k in ("f1", "precision", "recall")}
        key = (metrics["f1"], metrics["precision"])
        if best_key is None or key > best_key:
            best_key, best_thr = key, thr
    return float(best_thr), sweep


def evaluate_probes(hidden: dict, records: dict, target_hidden: list[np.ndarray], target_records: list[dict], device: str, seeds: list[int], out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {arm: {"per_seed": {}, "per_sequence_f1": {}} for arm in PROBE_ARMS}
    d = hidden["train"][0].shape[1]
    for seed in seeds:
        s0_meta_path = out_dir / f"S0_seed{seed}.json"
        if s0_meta_path.exists():
            lin = nn.Linear(d, 2).to(device)
            lin.load_state_dict(torch.load(out_dir / f"S0_seed{seed}.pt", map_location=device))
            s0_info = json.loads(s0_meta_path.read_text())
            lin.eval()
        else:
            lin, s0_info = train_s0(hidden, records, device, seed)
            torch.save(lin.state_dict(), out_dir / f"S0_seed{seed}.pt")
            atomic_json(s0_meta_path, s0_info)
        s0_preds = p28.s0_preds(lin, target_hidden, target_records, device)
        s0_metrics = p28.evaluate_preds(s0_preds, target_records)
        result[PROBE_ARMS[0]]["per_seed"][str(seed)] = {"f1": s0_metrics["f1"], "precision": s0_metrics["precision"], "recall": s0_metrics["recall"], "training": s0_info}
        result[PROBE_ARMS[0]]["per_sequence_f1"][str(seed)] = [float(x) for x in s0_metrics["per_sequence"]["f1"]]

        s2_meta_path = out_dir / f"S2_seed{seed}.json"
        if s2_meta_path.exists():
            s2 = p28.p20.Bilinear(d).to(device)
            s2.load_state_dict(torch.load(out_dir / f"S2_seed{seed}.pt", map_location=device))
            s2_meta = json.loads(s2_meta_path.read_text())
            s2_info, s2_thr, s2_sweep = s2_meta["training"], s2_meta["threshold"], s2_meta["threshold_sweep"]
            s2.eval()
        else:
            s2, s2_info = train_s2(hidden, records, device, seed)
            s2_val_raw = raw_bilinear(s2, hidden["val"], records["val"], device)
            s2_thr, s2_sweep = p28.select_threshold(s2_val_raw, records["val"], "dp")
            torch.save(s2.state_dict(), out_dir / f"S2_seed{seed}.pt")
            atomic_json(s2_meta_path, {"training": s2_info, "threshold": s2_thr, "threshold_sweep": s2_sweep})
        s2_raw = raw_bilinear(s2, target_hidden, target_records, device)
        s2_preds = [p28.decode_eff(mat, s2_thr, "dp") for mat in s2_raw]
        s2_metrics = p28.evaluate_preds(s2_preds, target_records)
        result[PROBE_ARMS[1]]["per_seed"][str(seed)] = {"f1": s2_metrics["f1"], "precision": s2_metrics["precision"], "recall": s2_metrics["recall"], "threshold": s2_thr, "threshold_sweep": s2_sweep, "training": s2_info}
        result[PROBE_ARMS[1]]["per_sequence_f1"][str(seed)] = [float(x) for x in s2_metrics["per_sequence"]["f1"]]

        v7_meta_path = out_dir / f"naive_pair_MLP_seed{seed}.json"
        if v7_meta_path.exists():
            v7 = p25.JointMLP(d).to(device)
            v7.load_state_dict(torch.load(out_dir / f"naive_pair_MLP_seed{seed}.pt", map_location=device))
            v7_meta = json.loads(v7_meta_path.read_text())
            v7_info, v7_thr, v7_sweep = v7_meta["training"], v7_meta["threshold"], v7_meta["threshold_sweep"]
            v7.eval()
        else:
            v7, v7_info = train_v7(hidden, records, device, seed)
            v7_val_raw = raw_v7(v7, hidden["val"], records["val"], device)
            v7_thr, v7_sweep = select_v7_threshold(v7_val_raw, records["val"])
            torch.save(v7.state_dict(), out_dir / f"naive_pair_MLP_seed{seed}.pt")
            atomic_json(v7_meta_path, {"training": v7_info, "threshold": v7_thr, "threshold_sweep": v7_sweep})
        v7_raw = raw_v7(v7, target_hidden, target_records, device)
        v7_metrics = p28.evaluate_preds(decode_v7(v7_raw, target_records, v7_thr), target_records)
        result[PROBE_ARMS[2]]["per_seed"][str(seed)] = {"f1": v7_metrics["f1"], "precision": v7_metrics["precision"], "recall": v7_metrics["recall"], "threshold": v7_thr, "threshold_sweep": v7_sweep, "training": v7_info}
        result[PROBE_ARMS[2]]["per_sequence_f1"][str(seed)] = [float(x) for x in v7_metrics["per_sequence"]["f1"]]
        print("PROBES_DONE", seed, {a: result[a]["per_seed"][str(seed)]["f1"] for a in PROBE_ARMS}, flush=True)
    for arm in PROBE_ARMS:
        vals = [result[arm]["per_seed"][str(s)]["f1"] for s in seeds]
        result[arm]["mean"] = float(np.mean(vals))
        result[arm]["sd"] = float(np.std(vals, ddof=1))
    return result


def giga_solver(enc, weight_sha: str, layers: list[int], targets: dict[str, list[dict]], target_hidden: dict[str, list[np.ndarray]], device: str, seeds: list[int]) -> dict:
    giga_dir = BASE / "results/P2_65_generalize/external_fast/RiNALMo-giga"
    mea_dir = BASE / "results/P2_65_generalize/mea/RiNALMo-giga"
    d = target_hidden[DATASETS[0]][0].shape[1]
    out = {}
    for name in DATASETS:
        cache_path = OUT_ROOT / "RiNALMo-giga" / "solver_cache" / f"{name}.json"
        if cache_path.exists():
            out[name] = json.loads(cache_path.read_text())
            print("GIGA_SOLVER_CACHE", name, flush=True)
            continue
        recs = targets[name]
        hid = target_hidden[name]
        per_seed = {arm: {} for arm in ["baseline_frozen", "K10+GC", "K20+GC", "K20+GC+MEA", "K20_MFE_no_stack"]}
        per_seq = {arm: {} for arm in per_seed}
        gap_rows = []
        for seed in seeds:
            ck = torch.load(giga_dir / f"heads_seed{seed}.pt", map_location=device)
            teacher = p25.JointMLP(d).to(device); teacher.load_state_dict(ck["teacher"]); teacher.eval()
            head10 = p25.JointMLP(d).to(device); head10.load_state_dict(ck["head10"]); head10.eval()
            head20 = p25.JointMLP(d).to(device); head20.load_state_dict(ck["head20"]); head20.eval()
            calib = json.loads((giga_dir / f"calib_seed{seed}.json").read_text())
            pool10 = p42.make_pools_k(teacher, hid, recs, device, 10)
            pool20 = p42.make_pools_k(teacher, hid, recs, device, 20)
            rb, bb = v9.arm_scores(teacher, hid, recs, device)
            m_base = p26.evaluate(rb, bb, recs, pool10, **calib["pb"])
            r10, b10 = v9.arm_scores(head10, hid, recs, device)
            m10 = p58.evaluate_gc(r10, b10, recs, pool10, calib["w10"], **calib["params10"])
            r20, b20 = v9.arm_scores(head20, hid, recs, device)
            m20 = p58.evaluate_gc(r20, b20, recs, pool20, calib["w20"], **calib["params20"])
            m20_no_stack = p26.evaluate(r20, b20, recs, pool20, **calib["params20"])
            gamma = json.loads((mea_dir / f"{name}.json").read_text())["per_seed"][str(seed)]["gamma"]
            m_mea = p65mea.mea_evaluate(r20, b20, recs, pool20, calib["w20"], gamma, calib["params20"]["temperature"])
            for idx, (rec, pool) in enumerate(zip(recs, pool20)):
                true = {tuple(p) for p in rec["pairs"]}
                eligible = {p for p in true if p[1] - p[0] >= 4}
                coracle = eligible & set(pool)
                f_elig = p26.prf(eligible, true)[0]
                f_coracle = p26.prf(coracle, true)[0]
                f_no_stack = float(m20_no_stack["per_sequence"]["f1"][idx])
                f_mea = float(m_mea["per_sequence"]["f1"][idx])
                gap_rows.append({"seed": seed, "index": idx, "eligible_oracle_f1": f_elig,
                                 "candidate_oracle_f1": f_coracle, "no_stack_f1": f_no_stack,
                                 "mea_f1": f_mea, "protocol_loss": f_elig - f_coracle,
                                 "ranking_basic_decode_loss": f_coracle - f_no_stack,
                                 "global_decode_loss": f_no_stack - f_mea})
            for arm, metrics in [("baseline_frozen", m_base), ("K10+GC", m10), ("K20+GC", m20), ("K20+GC+MEA", m_mea), ("K20_MFE_no_stack", m20_no_stack)]:
                per_seed[arm][str(seed)] = {"f1": metrics["f1"], "precision": metrics["precision"], "recall": metrics["recall"]}
                per_seq[arm][str(seed)] = [float(x) for x in metrics["per_sequence"]["f1"]]
            print("GIGA_SOLVER_DONE", name, seed, {a: per_seed[a][str(seed)]["f1"] for a in per_seed}, flush=True)
        out[name] = {}
        for arm in per_seed:
            vals = [per_seed[arm][str(s)]["f1"] for s in seeds]
            out[name][arm] = {"per_seed": per_seed[arm], "per_sequence_f1": per_seq[arm], "mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}
        gap_summary = {}
        for seed in seeds:
            rr = [r for r in gap_rows if r["seed"] == seed]
            gap_summary[str(seed)] = {k: float(np.mean([r[k] for r in rr])) for k in
                                      ["eligible_oracle_f1", "candidate_oracle_f1", "no_stack_f1", "mea_f1",
                                       "protocol_loss", "ranking_basic_decode_loss", "global_decode_loss"]}
        out[name]["gap_decomposition"] = {"per_seed": gap_summary, "rows": gap_rows}
        atomic_json(cache_path, out[name])
    return out


def load_json_arm(path: Path, arm: str, per_seq_key: str = "per_sequence_f1") -> dict:
    obj = json.loads(path.read_text())
    if "aggregate" in obj:
        per_seed = {str(s): {"f1": obj["per_seed"][str(s)][arm]} for s in SEEDS}
        per_seq = obj[per_seq_key][arm]
        vals = [per_seed[str(s)]["f1"] for s in SEEDS]
        return {"per_seed": per_seed, "per_sequence_f1": per_seq, "mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}
    if "aggregate_test150" in obj:
        per_seed = {str(s): {"f1": obj["per_seed"][str(s)][arm]} for s in SEEDS}
        per_seq = obj[per_seq_key][arm]
        return {"per_seed": per_seed, "per_sequence_f1": per_seq,
                "mean": float(obj["aggregate_test150"][arm]),
                "sd": float(np.std([per_seed[str(s)]["f1"] for s in SEEDS], ddof=1))}
    raise RuntimeError(f"unsupported solver summary schema: {path}")


def compare(probes: dict, solvers: dict, seeds: list[int]) -> dict:
    out = {}
    n = len(next(iter(next(iter(probes.values()))["per_sequence_f1"].values())))
    for solver_name, solver in solvers.items():
        if "mean" not in solver:
            continue
        out[solver_name] = {}
        for probe_name, probe in probes.items():
            sm_solver = seedmean(solver["per_sequence_f1"], seeds, n)
            sm_probe = seedmean(probe["per_sequence_f1"], seeds, n)
            delta = [a - b for a, b in zip(sm_solver, sm_probe)]
            out[solver_name][probe_name] = {"solver_mean": solver["mean"], "probe_mean": probe["mean"], "delta": float(np.mean(delta)), "ci95": p42.paired_ci(delta, 7801)}
    return out


def run_giga(args) -> None:
    out_dir = OUT_ROOT / "RiNALMo-giga"
    out_dir.mkdir(parents=True, exist_ok=True)
    records, hidden, layers, weight_sha = load_bpRNA("RiNALMo-giga")
    if layers != [29, 30, 31, 32]:
        raise RuntimeError(f"unexpected giga cache layers: {layers}")
    enc, sha, _ = load_external("RiNALMo-giga", args.device)
    if sha != weight_sha:
        raise RuntimeError("giga encoder/cache hash mismatch")
    targets = {name: load_target(name) for name in DATASETS}
    target_hidden = {name: encode_target_cache(enc, targets[name], layers, args.device, out_dir / "target_cache" / name, "RiNALMo-giga", weight_sha) for name in DATASETS}
    del enc; torch.cuda.empty_cache()
    solver = giga_solver(None, weight_sha, layers, targets, target_hidden, args.device, args.seeds)
    summary = {"model": "RiNALMo-giga", "layers": layers, "encoder_sha256": weight_sha, "datasets": {}}
    for name in DATASETS:
        if (out_dir / f"{name}.json").exists():
            summary["datasets"][name] = json.loads((out_dir / f"{name}.json").read_text())["comparisons"]
            print("GIGA_DATASET_CACHE", name, flush=True)
            continue
        probes = evaluate_probes(hidden, records, target_hidden[name], targets[name], args.device, args.seeds, out_dir / "heads")
        atomic_json(out_dir / f"{name}.json", {"dataset": name, "n_records": len(targets[name]), "probes": probes, "solvers": solver[name], "comparisons": compare(probes, solver[name], args.seeds)})
        summary["datasets"][name] = json.loads((out_dir / f"{name}.json").read_text())["comparisons"]
        print("GIGA_DATASET_DONE", name, flush=True)
    atomic_json(out_dir / "summary.json", summary)
    print("P2_78_GIGA_DONE", out_dir)


def run_rnasc(args) -> None:
    out_dir = OUT_ROOT / "RNA-Sc-650M_s17"
    out_dir.mkdir(parents=True, exist_ok=True)
    records, hidden, layers, weight_sha = load_bpRNA("RNA-Sc-650M_s17")
    if layers != [9, 14, 18, 27]:
        raise RuntimeError(f"unexpected RNA-Sc cache layers: {layers}")
    enc, _ = p43.load_frozen_encoder(args.device)
    targets = {name: load_target(name) for name in DATASETS}
    target_hidden = {name: encode_target_cache(enc, targets[name], layers, args.device, out_dir / "target_cache" / name, "RNA-Sc-650M_s17", weight_sha) for name in DATASETS}
    del enc; torch.cuda.empty_cache()
    summary = {"model": "RNA-Sc-650M_s17", "layers": layers, "encoder_sha256": weight_sha, "datasets": {}}
    for name in DATASETS:
        if (out_dir / f"{name}.json").exists():
            summary["datasets"][name] = json.loads((out_dir / f"{name}.json").read_text())["comparisons"]
            print("RNASC_DATASET_CACHE", name, flush=True)
            continue
        probes = evaluate_probes(hidden, records, target_hidden[name], targets[name], args.device, args.seeds, out_dir / "heads")
        solver_path = BASE / "results/P2_65_generalize/rnasc" / f"{name}.json"
        solver = {arm: load_json_arm(solver_path, arm) for arm in ["baseline_frozen", "v15_ft_stack", "v16_focal_stack"]}
        atomic_json(out_dir / f"{name}.json", {"dataset": name, "n_records": len(targets[name]), "probes": probes, "solvers": solver, "comparisons": compare(probes, solver, args.seeds), "solver_caveat": "v15/v16 include top-4 encoder fine-tuning; baseline uses matched frozen avg4"})
        summary["datasets"][name] = json.loads((out_dir / f"{name}.json").read_text())["comparisons"]
        print("RNASC_DATASET_DONE", name, flush=True)
    atomic_json(out_dir / "summary.json", summary)
    print("P2_78_RNASC_DONE", out_dir)


def run_crossmodel(args) -> None:
    out_dir = OUT_ROOT / "crossmodel_test150"
    out_dir.mkdir(parents=True, exist_ok=True)
    models = ["RiNALMo-micro", "RiNALMo-mega", "RiNALMo-giga", "NucleicBERT"]
    summary = {"scope": "bpRNA test150", "models": {}}
    for model in models:
        if (out_dir / f"{model}.json").exists():
            summary["models"][model] = json.loads((out_dir / f"{model}.json").read_text())["comparisons"]
            print("CROSSMODEL_CACHE", model, flush=True)
            continue
        records, hidden, layers, weight_sha = load_bpRNA(model)
        probes = evaluate_probes(hidden, records, hidden["test"], records["test"], args.device, args.seeds, out_dir / "heads" / model)
        summary_path = BASE / "results/P2_42_generalize" / f"summary_{model}.json"
        solver = {arm: load_json_arm(summary_path, arm) for arm in ["baseline_frozen", "v10_frozen", "v15_ft_stack"]}
        payload = {"model": model, "layers": layers, "encoder_sha256": weight_sha, "probes": probes, "solvers": solver, "comparisons": compare(probes, solver, args.seeds), "caliber": "primary same-frozen=v10_frozen; v15 secondary includes encoder FT"}
        atomic_json(out_dir / f"{model}.json", payload)
        summary["models"][model] = payload["comparisons"]
        print("CROSSMODEL_DONE", model, flush=True)
    atomic_json(out_dir / "summary.json", summary)
    print("P2_78_CROSSMODEL_DONE", out_dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["giga", "rnasc", "crossmodel"], required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    args.seeds = [int(s) for s in args.seeds.split(",")]
    if args.smoke:
        records, hidden, _, _, device = p42.setup_smoke()
        result = evaluate_probes(hidden, records, hidden["test"], records["test"], device, [2701], Path("/tmp/p2_78_smoke"))
        print("P2_78_SMOKE_OK", {a: result[a]["mean"] for a in PROBE_ARMS})
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; CPU fallback forbidden")
    if args.scope == "giga":
        run_giga(args)
    elif args.scope == "rnasc":
        run_rnasc(args)
    else:
        run_crossmodel(args)


if __name__ == "__main__":
    main()
