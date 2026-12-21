#!/usr/bin/env python3
from __future__ import annotations

"""P2.42 层A 前置：外部模型 bpRNA hidden cache 抽取（P2.28 兼容，供 v10/v14/v15 求解器复用）。

对每个外部模型（RiNALMo micro/mega/giga、NucleicBERT），在与 RNA-Sc-650M 完全相同的
bpRNA train900/val100/test150 划分（p28.build_split, seed17）上，前向抽取**末四层相对深度**
（top4=[L-4..L-1]）原始 block 输出（最终 LN 之前，与 RNA-Sc 约定一致）均值，存
avg4_{split}_{idx:04d}.npy + manifest.json。manifest 字段与 v9.load_p28_hidden 的 fail-closed
校验逐字对齐（protocol/model/encoder_weight_sha256/maxnt/layers.avg4/splits 签名），写完即
读回校验。抽取为冻结前向（no_grad）；v14/v15 的 top-4 微调由求解器侧另行加载 enc 训练。

用法（29874，llr_env）：
  PYTHONPATH=/root/rna-ft-eval/pypath:/home/cunyuliu/rna-ft-eval:/home/cunyuliu/rna-sc-p2 \
  HF_HOME=/root/hf_home /home/cunyuliu/llr_env/bin/python p2_42_extract_external.py \
      --models RiNALMo-micro --device cuda:0
  --smoke：仅 micro、CPU、各 split 前 6/3/3 条，写 smoke 目录并读回校验（部署前冒烟）。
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
import p2_28_solver_benchmark as p28  # noqa: E402
import p2_27_solver_v9_listwise_v2 as v9  # noqa: E402
from p2_42_external_adapter import load_external, EXTERNAL_MODELS  # noqa: E402

BASE = p25.BASE
OUT_ROOT = BASE / "results" / "P2_42_generalize"


def encode_avg4(enc, ids, top4, device):
    x = torch.tensor([ids], device=device)
    with torch.no_grad():
        _, _, hiddens = enc(x, return_all_hiddens=True)
        avg = torch.stack([hiddens[li][0] for li in top4]).mean(0).float().cpu().numpy()
    if avg.shape[0] != len(ids):
        raise RuntimeError(f"hidden nt {avg.shape[0]} != ids {len(ids)}")
    if not np.isfinite(avg).all():
        raise RuntimeError("non-finite external hidden")
    return avg


def build_records(smoke: bool):
    train_pool, test_pool = p25.load_records()
    trn, val, te = p28.build_split(train_pool, test_pool)
    if len(trn) != 900 or len(val) != 100 or len(te) != 150:
        raise RuntimeError(f"unexpected split sizes {len(trn)}/{len(val)}/{len(te)}")
    if smoke:
        trn, val, te = trn[:6], val[:3], te[:3]
    return {"train": trn, "val": val, "test": te}


def extract_model(model_key, records, device, out_dir):
    cache = out_dir / model_key / "hidden_cache"
    manifest_path = cache / "manifest.json"
    if manifest_path.exists():
        try:
            m = json.loads(manifest_path.read_text())
            hidden, _ = v9.load_p28_hidden(cache, records, m["layers"]["avg4"], m["encoder_weight_sha256"], model_key)
            d = hidden["train"][0].shape[1]
            prov = {"model": model_key, "weight_sha256": m["encoder_weight_sha256"], "top4": m["layers"]["avg4"],
                    "hidden_dim": d, "split_sizes": {k: len(v) for k, v in records.items()},
                    "cache_dir": str(cache), "manifest_sha256": p28.sha256_file(manifest_path), "reused": True}
            (out_dir / model_key / "provenance.json").write_text(json.dumps(prov, indent=1))
            print(f"P2_42_CACHE_OK {model_key} top4={m['layers']['avg4']} dim={d} sha={m['encoder_weight_sha256'][:12]} (reused)", flush=True)
            return prov
        except Exception:
            pass  # cache invalid -> re-extract
    enc, weight_sha, top4 = load_external(model_key, device)
    cache.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for split, recs in records.items():
        for idx, rec in enumerate(recs):
            path = cache / f"avg4_{split}_{idx:04d}.npy"
            arr = encode_avg4(enc, rec["ids"], top4, device)
            tmp = path.with_suffix(".npy.tmp")
            with open(tmp, "wb") as fh:
                np.save(fh, arr)
            tmp.replace(path)
        print(f"P2_42_EXTRACT {model_key} {split} n={len(recs)} dim={arr.shape[1]} "
              f"elapsed={time.time()-t0:.1f}s", flush=True)
    manifest = {
        "protocol": "P2.28",
        "model": model_key,
        "encoder_weight_sha256": weight_sha,
        "maxnt": p25.MAXNT,
        "layers": {"avg4": top4},
        "splits": {nm: [p28.record_signature(r) for r in recs] for nm, recs in records.items()},
        "extraction": {"top4_rule": "relative_depth_last4", "block_output": "pre_final_ln",
                       "special_token_strip": "[1:-1]", "device": device,
                       "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
    }
    (cache / "manifest.json").write_text(json.dumps(manifest, indent=1))
    hidden, _ = v9.load_p28_hidden(cache, records, top4, weight_sha, model_key)
    d = hidden["train"][0].shape[1]
    prov = {"model": model_key, "weight_sha256": weight_sha, "top4": top4, "hidden_dim": d,
            "n_layers": enc.n_layers, "split_sizes": {k: len(v) for k, v in records.items()},
            "cache_dir": str(cache), "manifest_sha256": p28.sha256_file(cache / "manifest.json")}
    (out_dir / model_key / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"P2_42_CACHE_OK {model_key} top4={top4} dim={d} sha={weight_sha[:12]}", flush=True)
    return prov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(EXTERNAL_MODELS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.smoke:
        args.models = "RiNALMo-micro"
        args.device = "cpu"
        out_root = Path(args.out) if args.out else HERE / "p2_42_extract_smoke"
    else:
        out_root = Path(args.out) if args.out else OUT_ROOT
    records = build_records(args.smoke)
    out_root.mkdir(parents=True, exist_ok=True)
    provs = {}
    for mk in args.models.split(","):
        mk = mk.strip()
        if not mk:
            continue
        provs[mk] = extract_model(mk, records, args.device, out_root)
    (out_root / "extraction_summary.json").write_text(json.dumps(provs, indent=1))
    print(f"P2_42_EXTRACT_DONE {json.dumps({k: {'top4': v['top4'], 'dim': v['hidden_dim']} for k, v in provs.items()})}",
          flush=True)


if __name__ == "__main__":
    main()