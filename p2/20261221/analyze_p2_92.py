"""Reconstruct P2.92 cell means, budget gains and paired interactions from endpoint predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SCALES = ("30M", "100M", "300M", "650M")
BUDGETS = ("2B", "5.9B")
ARMS = ("bilinear", "mined", "pool", "fullpool")
SEEDS = (2701, 2702, 2703)
PAIRS = (("pool", "mined"), ("mined", "bilinear"), ("pool", "bilinear"),
         ("fullpool", "bilinear"), ("fullpool", "pool"), ("fullpool", "mined"))
PANELS = ("dev", "test", "archive", "new")


def grouped(values, groups):
    names, group = np.unique(groups, return_inverse=True)
    counts = np.bincount(group)
    sums = np.zeros((len(names), values.shape[1]), dtype=np.float64)
    np.add.at(sums, group, values)
    return names, counts, sums / counts[:, None]


def interactions(cells):
    gains = cells[:, len(ARMS):] - cells[:, :len(ARMS)]
    return np.column_stack([gains[:, ARMS.index(a)] - gains[:, ARMS.index(b)] for a, b in PAIRS])


def analyze(frame, scale, panel, expected, cells_out, effects_out, families_out):
    n = len(expected)
    columns = pd.MultiIndex.from_product([BUDGETS, ARMS, SEEDS], names=["budget", "arm", "seed"])
    if len(frame) != n * len(columns) or set(frame["index"]) != set(range(n)):
        raise ValueError(f"{scale} {panel}: incomplete panel")
    group_labels = frame.drop_duplicates("index").set_index("index").family.sort_index()
    if frame.groupby("index").family.nunique(dropna=False).max() != 1:
        raise ValueError("family identity changes between predictions")
    has_family = panel in ("archive", "new")
    if has_family and (group_labels.isna().any() or (panel == "new" and
                       group_labels.tolist() != expected.family.tolist())):
        raise ValueError("family labels do not match the panel")
    for metric in ("AP", "f1"):
        wide = frame.pivot(index="index", columns=["budget", "arm", "seed"], values=metric)
        if set(wide.columns) != set(columns):
            raise ValueError("missing budget, arm or seed")
        wide = wide.loc[:, columns].sort_index()
        excluded = wide.isna().all(axis=1)
        if not (excluded == wide.isna().any(axis=1)).all():
            raise ValueError("different RNA eligibility across cells or seeds")
        if metric == "f1" and excluded.any():
            raise ValueError("missing F1 for an eligible record")
        if panel == "new" and metric == "AP" and not np.array_equal(excluded, expected.positives_in_pool == 0):
            raise ValueError("AP coverage disagrees with the frozen candidate panel")
        wide = wide.loc[~excluded]
        seed_cells = wide.to_numpy().reshape(len(wide), 2 * len(ARMS), len(SEEDS))
        if not ((0 <= seed_cells) & (seed_cells <= 1)).all():
            raise ValueError("invalid endpoint value")
        groups = group_labels.loc[wide.index].to_numpy() if has_family else wide.index.to_numpy()
        names, counts, averages = grouped(seed_cells.mean(axis=2), groups)
        effects = interactions(averages)
        by_seed = np.stack([interactions(grouped(seed_cells[:, :, s], groups)[2])
                            for s in range(len(SEEDS))], axis=-1)
        common = dict(scale=scale, panel=panel, metric=metric, n_records=len(wide),
                      n_excluded=int(excluded.sum()), n_families=len(names) if has_family else 0)
        if has_family:
            for family, count, vals in zip(names, counts, effects):
                for (a, b), value in zip(PAIRS, vals):
                    families_out.append(dict(**common, family=family, family_n=count,
                                             improved=a, baseline=b, interaction=value))
        rng = np.random.default_rng(9202)
        weights = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=10000)
        for weighting in (("record", "family") if has_family else ("record",)):
            mass = counts if weighting == "record" else np.ones(len(names))
            weights_boot = weights * mass
            boot = np.einsum("dg,gc->dc", weights_boot, effects) / weights_boot.sum(axis=1)[:, None]
            lo, hi = np.quantile(boot, [.025, .975], axis=0)
            point = np.average(effects, axis=0, weights=mass)
            seed_effects = np.average(by_seed, axis=0, weights=mass)
            absolute = np.average(averages, axis=0, weights=mass).reshape(2, len(ARMS))
            gains = absolute[1] - absolute[0]
            for j, arm in enumerate(ARMS):
                cells_out.append(dict(**common, weighting=weighting, arm=arm, short=absolute[0,j],
                                      long=absolute[1,j], budget_gain=gains[j]))
            for j, (a, b) in enumerate(PAIRS):
                leave_one = ((point[j] * mass.sum() - effects[:, j] * mass) /
                             (mass.sum() - mass)) if has_family else None
                effects_out.append(dict(**common, weighting=weighting, improved=a, baseline=b,
                                        gain_improved=gains[ARMS.index(a)], gain_baseline=gains[ARMS.index(b)],
                                        interaction=point[j], low=lo[j], high=hi[j],
                                        leave_family_out_min=leave_one.min() if has_family else None,
                                        leave_family_out_max=leave_one.max() if has_family else None,
                                        **{f"seed_{s}": seed_effects[j,k] for k,s in enumerate(SEEDS)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    family_index = pd.read_csv(args.results / "bprna_new/panel_index.csv").set_index("index").sort_index()
    cells, effects, families = [], [], []
    log_rows = []
    for scale in SCALES:
        log = pd.read_csv(args.results / scale / "training_log.csv")
        if (len(log) != 24 or set(zip(log.budget, log.arm, log.seed)) !=
                {(b, a, s) for b in BUDGETS for a in ARMS for s in SEEDS} or not log.scale.eq(scale).all()):
            raise ValueError(f"{scale}: incomplete training cells")
        log_rows.append(log)
        for panel, n in zip(PANELS, (150, 300, 336, len(family_index))):
            expected = family_index if panel == "new" else pd.DataFrame(index=np.arange(n))
            frame = pd.read_csv(args.results / scale / f"per_sequence_{panel}.csv")
            analyze(frame, scale, panel, expected, cells, effects, families)
    log = pd.concat(log_rows, ignore_index=True)
    exposures = ["train_rnas", "epochs", "steps", "positive_presentations", "negative_presentations"]
    if len(log[exposures].drop_duplicates()) != 1:
        raise ValueError("training exposures differ across cells")
    args.output.mkdir(exist_ok=True, parents=True)
    for name, table in (("cells", cells), ("interactions", effects), ("by_family", families)):
        pd.DataFrame(table).to_csv(args.output / f"p2_92_{name}.csv", index=False)
    print(log[exposures].drop_duplicates().to_string(index=False))
    primary = [r for r in effects if (r["scale"], r["panel"], r["metric"], r["weighting"],
               r["improved"], r["baseline"]) == ("100M","new","AP","family","pool","mined")][0]
    print(pd.Series(primary).to_string())


if __name__ == "__main__":
    main()
