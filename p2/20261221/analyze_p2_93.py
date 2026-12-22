"""Compute family-paired AP contrasts for independent 100M pretraining seeds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ("mined", "pool")
HEAD_SEEDS = (2701, 2702, 2703)
BUDGETS = ("2B", "5.9B")
CELLS = pd.MultiIndex.from_product([ARMS, HEAD_SEEDS], names=["arm", "seed"])


def matrix(rows, panel):
    family_rows = rows[["index", "family"]].drop_duplicates().set_index("index").sort_index()
    if not family_rows.family.equals(panel.family):
        raise ValueError("family assignments or row indices differ from the P2.92 panel")
    wide = rows.pivot(index="index", columns=["arm", "seed"], values="AP").sort_index()
    if set(wide.columns) != set(CELLS):
        raise ValueError("expected mined and pool AP from each of three head seeds")
    wide = wide.loc[:, CELLS]
    if not (wide.ge(0) & wide.le(1)).all().all():
        raise ValueError("missing or invalid AP")
    return wide


def interval(values, draws):
    return np.quantile(draws @ values / len(values), [.025, .975])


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
    reference = reference[reference.arm.isin(ARMS)]
    cells = {(17, b): matrix(reference.loc[reference.budget == b], panel) for b in BUDGETS}
    controls = []
    for file in sorted(args.results.glob("s*/*/per_sequence_new.csv")):
        seed, budget = int(file.parents[1].name[1:]), file.parent.name
        rows = pd.read_csv(file)
        if budget not in BUDGETS or not rows.budget.eq(budget).all() or not rows.encoder_seed.eq(seed).all():
            raise ValueError(f"{file}: unexpected encoder or budget")
        fitted = matrix(rows, panel)
        if seed == 17:
            difference = fitted - cells[17, budget]
            controls.append(dict(encoder_seed=17, budget=budget, paired_scores=difference.size,
                                 max_abs_AP=float(difference.abs().to_numpy().max()),
                                 mean_abs_AP=float(difference.abs().to_numpy().mean())))
        else:
            cells[seed, budget] = fitted

    # Each bootstrap draw keeps the same families across both budgets, arms and head seeds.
    draws = np.random.default_rng(9202).multinomial(n, np.full(n, 1 / n), size=10000)
    budgets, interactions, family_rows = [], [], []
    for seed in sorted({key[0] for key in cells}):
        gaps = {}
        for budget in BUDGETS:
            if (seed, budget) not in cells:
                continue
            group = cells[seed, budget].groupby(panel.family, sort=True).mean()
            gap = group["pool"] - group["mined"]
            gaps[budget] = gap
            values = gap.mean(axis=1)
            low, high = interval(values.to_numpy(), draws)
            budgets.append(dict(encoder_seed=seed, budget=budget, n_rnas=len(panel), n_families=n,
                                mined_AP=group["mined"].to_numpy().mean(),
                                pool_AP=group["pool"].to_numpy().mean(),
                                pool_minus_mined=values.mean(), low=low, high=high))
            for family, value in values.items():
                family_rows.append(dict(encoder_seed=seed, budget=budget, family=family, pool_minus_mined=value))
        result = dict(encoder_seed=seed, budgets_available=",".join(gaps),
                      status="paired" if len(gaps) == 2 else "missing_budget")
        if len(gaps) == 2:
            by_head = gaps["5.9B"] - gaps["2B"]
            values = by_head.mean(axis=1)
            low, high = interval(values.to_numpy(), draws)
            result.update(interaction=values.mean(), low=low, high=high,
                          **{f"head_{s}": by_head[s].mean() for s in HEAD_SEEDS})
        interactions.append(result)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, records in (("budget_ap", budgets), ("interactions", interactions),
                          ("by_family", family_rows), ("implementation_control", controls)):
        if records:
            pd.DataFrame(records).to_csv(args.output / f"p2_93_{name}.csv", index=False)
    print(pd.DataFrame(budgets).to_string(index=False))
    print(pd.DataFrame(interactions).to_string(index=False))
    if controls:
        print(pd.DataFrame(controls).to_string(index=False))


if __name__ == "__main__":
    main()
