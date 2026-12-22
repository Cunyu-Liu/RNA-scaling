"""Compute P2.95 seed-29 recovered-pair AP readout estimates and interactions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ("mined", "pool")
HEAD_SEEDS = (2701, 2702, 2703)
BUDGETS = ("2B", "5.9B")
PAIR = ("pool", "mined")
CELLS = pd.MultiIndex.from_product([ARMS, HEAD_SEEDS], names=["arm", "seed"])


def matrix(rows, panel, arms=ARMS):
    family_rows = rows[["index", "family"]].drop_duplicates().set_index("index").sort_index()
    if not family_rows.family.equals(panel.family):
        raise ValueError("family assignments or row indices differ from the P2.92 panel")
    wide = rows[rows.arm.isin(arms)].pivot(index="index", columns=["arm", "seed"], values="AP").sort_index()
    cells = pd.MultiIndex.from_product([arms, HEAD_SEEDS], names=["arm", "seed"])
    if set(wide.columns) != set(cells):
        raise ValueError("unexpected readout arms or head seeds")
    wide = wide.loc[:, cells]
    if not (wide.ge(0) & wide.le(1)).all().all():
        raise ValueError("missing or invalid AP")
    return wide


def interval(values, draws):
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(draws, dtype=np.float64)
    return np.quantile(weights @ values / values.size, [.025, .975])


def summarize(seed, cells, panel, draws, families_out):
    budgets, interactions = [], []
    gaps = {}
    for budget in BUDGETS:
        if (seed, budget) not in cells:
            continue
        wide = cells[seed, budget]
        group = wide.groupby(panel.family, sort=True).mean()
        gaps[budget] = group["pool"] - group["mined"]
        values = gaps[budget].mean(axis=1)
        low, high = interval(values.to_numpy(), draws)
        for arm in ARMS:
            for family, value in group[arm].mean(axis=1).items():
                families_out.append(dict(encoder_seed=seed, budget=budget, arm=arm,
                                         family=family, AP=value))
        budgets.append(dict(encoder_seed=seed, budget=budget, n_rnas=len(panel),
                            n_families=panel.family.nunique(),
                            **{f"{arm}_AP": group[arm].to_numpy().mean() for arm in ARMS},
                            pool_minus_mined=values.mean(), low=low, high=high))
    status = "paired" if len(gaps) == 2 else "missing_budget"
    row = dict(encoder_seed=seed, budgets_available=",".join(gaps), status=status)
    if len(gaps) == 2:
        by_head = gaps["5.9B"] - gaps["2B"]
        values = by_head.mean(axis=1)
        low, high = interval(values.to_numpy(), draws)
        point = values.mean()
        leave = (point * len(values) - values) / (len(values) - 1)
        row.update(interaction=point, low=low, high=high,
                   leave_family_out_min=leave.min(), leave_family_out_max=leave.max(),
                   **{f"head_{s}": by_head[s].mean() for s in HEAD_SEEDS})
        for family, value in values.items():
            families_out.append(dict(encoder_seed=seed, budget="interaction",
                                     arm="pool_minus_mined", family=family, AP=value))
    interactions.append(row)
    return budgets, interactions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "reference", "panel-index", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    panel = pd.read_csv(args.panel_index).set_index("index").sort_index()
    n = panel.family.nunique()
    if (len(panel), n) != (49, 31):
        raise ValueError("expected the original 49-RNA, 31-family panel")

    reference = pd.read_csv(args.reference)
    cells = {}
    for budget in BUDGETS:
        cells[17, budget] = matrix(reference.loc[reference.budget == budget].reset_index(drop=True), panel)
    controls = []
    for file in sorted(args.results.glob("s*/*/per_sequence_new.csv")):
        seed, budget = int(file.parents[1].name[1:]), file.parent.name
        rows = pd.read_csv(file)
        if budget not in BUDGETS or not rows.budget.eq(budget).all() or not rows.encoder_seed.eq(seed).all():
            raise ValueError(f"{file}: unexpected encoder or budget")
        fitted = matrix(rows.reset_index(drop=True), panel)
        if seed == 17:
            ref = matrix(reference.loc[reference.budget == budget].reset_index(drop=True), panel)
            diff = fitted - ref
            controls.append(dict(encoder_seed=17, budget=budget, paired_scores=diff.size,
                                 max_abs_AP=float(diff.abs().to_numpy().max()),
                                 mean_abs_AP=float(diff.abs().to_numpy().mean())))
        else:
            cells[seed, budget] = fitted

    draws = np.random.default_rng(9202).multinomial(n, np.full(n, 1 / n), size=10000)
    budgets, interactions, family_rows = [], [], []
    for seed in sorted({key[0] for key in cells}):
        b, i = summarize(seed, cells, panel, draws, family_rows)
        budgets.extend(b)
        interactions.extend(i)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, records in (("budget_ap", budgets), ("interactions", interactions),
                          ("by_family", family_rows), ("implementation_control", controls)):
        if records:
            pd.DataFrame(records).to_csv(args.output / f"p2_95_{name}.csv", index=False)
    print(pd.DataFrame(budgets).to_string(index=False))
    print(pd.DataFrame(interactions).to_string(index=False))
    if controls:
        print(pd.DataFrame(controls).to_string(index=False))


if __name__ == "__main__":
    main()
