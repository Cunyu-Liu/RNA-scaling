from __future__ import annotations
# P2.14 Part B (100M only) — completes rfamcap structure multi-seed for 100M (rfamcap+main).
# 30M results parsed from the completed original run log (p2_14_struct_s2.log, 5 seeds each).
# Preload optimisation: each layer's GPU tensors loaded once, reused across 5 probe seeds.
import sys, json, time, random, shutil, re, ast
from pathlib import Path
import numpy as np
import torch
import pyarrow.parquet as pq
ROOT = Path("/home/cunyuliu/rna-sc-p2")
sys.path.insert(0, str(ROOT / "code_git"))
import rna_sc.probe_structure_p2_1 as M
from rna_sc.probe import load_encoder
from rna_sc.census import GPUGuard
BASE = Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2")
OUT = BASE / "results" / "P2_14" / "rfamcap_struct_multiseed"
BPRNA = BASE / "data" / "bpRNA_parsed.parquet"
OLDLOG = BASE / "logs" / "p2_14_struct_s2.log"
SEEDS = [17, 29, 43, 61, 79]
MODELS = {"100M_rfamcap": BASE / "weights" / "RNA-Sc-100M_s17_rfamcap",
          "100M_main": BASE / "weights" / "RNA-Sc-100M_s17"}


def parse_30m():
    res = {"30M_rfamcap": {}, "30M_main": {}}
    for line in open(OLDLOG):
        m = re.match(r"STRUCT (30M_rfamcap|30M_main) (\d+) (\{.*\})", line.strip())
        if m:
            name, ps, d = m.group(1), m.group(2), ast.literal_eval(m.group(3))
            res[name][ps] = d
    for name in res:
        assert set(res[name]) == {str(s) for s in SEEDS}, (name, res[name])
    return res


def sample():
    table = pq.read_table(BPRNA).to_pydict()
    by = {"train": [], "test": []}
    for i, sp in enumerate(table["split"]):
        if sp in by:
            by[sp].append(i)
    rng = random.Random(17)
    ti = rng.sample(by["train"], min(8000, len(by["train"])))
    ei = rng.sample(by["test"], min(1305, len(by["test"])))
    return ([table["seq"][i] for i in ti], [table["pairs"][i] for i in ti],
            [table["seq"][i] for i in ei], [table["pairs"][i] for i in ei])


def run_preloaded(x_train_d, y_train_d, x_eval_d, y_eval, device, seed,
                  probe_batch_size=512, epochs=6, lr=1e-3):
    torch.manual_seed(seed)
    d = x_train_d.shape[1]
    weight = torch.zeros(d, 2, device=device, requires_grad=True)
    n_pos = float((y_train_d == 1).sum())
    n_neg = float(len(y_train_d) - n_pos)
    class_weight = torch.tensor([1.0, max(1.0, n_neg / max(1.0, n_pos))], device=device)
    optimizer = torch.optim.AdamW([weight], lr=lr, weight_decay=0.01)
    for _ in range(epochs):
        permutation = torch.randperm(len(x_train_d), device=device)
        for i in range(0, len(x_train_d), probe_batch_size):
            idx = permutation[i:i + probe_batch_size]
            loss = torch.nn.functional.cross_entropy(
                x_train_d[idx] @ weight, y_train_d[idx], weight=class_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        pred = (x_eval_d @ weight).argmax(-1).cpu()
        acc = float((pred == y_eval).float().mean())
    pred_list = pred.tolist(); y_list = y_eval.tolist()
    f1_paired, _, _, _ = M.class_f1(pred_list, y_list, 1)
    f1_unpaired, _, _, _ = M.class_f1(pred_list, y_list, 0)
    return {"acc_unrounded": acc, "f1_paired_legacy_unrounded": f1_paired,
            "f1_macro_unrounded": (f1_paired + f1_unpaired) / 2.0}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = "cuda:0"
    g = GPUGuard(dev); g.check()
    assert torch.cuda.is_available()
    results = parse_30m()
    print("PARSED_30M", json.dumps(results), flush=True)
    tr_seqs, tr_pairs, ev_seqs, ev_pairs = sample()
    for name, run in MODELS.items():
        model, ck = load_encoder(str(run))
        L = int(ck["cfg"]["arch"]["n_layers"])
        cache = Path("/home/cunyuliu/rna-sc-p2/struct_cache") / name
        if cache.exists():
            shutil.rmtree(cache)
        xt, yt = M.collect_token_states(model, dev, tr_seqs, tr_pairs, L, cache / "train", "train")
        xe, ye = M.collect_token_states(model, dev, ev_seqs, ev_pairs, L, cache / "eval", "eval")
        g.verify_cuda_alive()
        yt_d = yt.to(dev)
        per_seed = {str(ps): None for ps in SEEDS}
        for li in range(L):
            xt_d = torch.from_numpy(np.asarray(xt[li])).to(dev).float()
            xe_d = torch.from_numpy(np.asarray(xe[li])).to(dev).float()
            for ps in SEEDS:
                met = run_preloaded(xt_d, yt_d, xe_d, ye, dev, seed=ps + li)
                f1 = met["f1_paired_legacy_unrounded"]
                cur = per_seed[str(ps)]
                if cur is None or f1 > cur["f1"]:
                    per_seed[str(ps)] = {"layer": li, "f1": round(f1, 4),
                                         "f1_macro": round(met["f1_macro_unrounded"], 6)}
            del xt_d, xe_d
            torch.cuda.empty_cache()
        for ps in SEEDS:
            print("STRUCT", name, ps, per_seed[str(ps)], flush=True)
        results[name] = {"n_layers": L, "checkpoint_nt": ck["nt"], "per_seed": per_seed}
        del xt, xe, yt_d, model
        torch.cuda.empty_cache()
        shutil.rmtree(cache)
    # normalise 30M structure (parsed dicts already {layer,f1,f1_macro})
    paired = {}
    for scale in ["30M", "100M"]:
        rf = results[f"{scale}_rfamcap"]; mn = results[f"{scale}_main"]
        rf_ps = rf["per_seed"] if "per_seed" in rf else rf
        mn_ps = mn["per_seed"] if "per_seed" in mn else mn
        diffs = [(rf_ps[str(ps)]["f1"] - mn_ps[str(ps)]["f1"]) * 100 for ps in SEEDS]
        paired[scale] = {"mean_pp": round(float(np.mean(diffs)), 3),
                         "sd_pp": round(float(np.std(diffs, ddof=1)), 3),
                         "sign_positive_frac": float(np.mean([d > 0 for d in diffs])),
                         "per_seed_pp": {str(s): round(d, 3) for s, d in zip(SEEDS, diffs)}}
    json.dump({"models": results, "paired_rfamcap_minus_main": paired,
               "note": "30M from completed original run; 100M preload-fast; randinit floors P2.1 (30M 0.5794/100M 0.5875); sample_seed 17",
               "created_unix": time.time()}, open(OUT / "summary.json", "w"), indent=2)
    print("P2_14_STRUCT_SUMMARY", json.dumps(paired, indent=1), flush=True)
    print("P2_14_STRUCT_DONE", flush=True)


if __name__ == "__main__":
    main()