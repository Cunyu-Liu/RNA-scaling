"""Combine the original and added short-budget heads on the frozen 31-family panel."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ARMS = ["bilinear", "mined", "pool", "fullpool"]
SCALES = ["1M", "10M", "30M", "100M", "300M", "650M"]
SEEDS = [2701, 2702, 2703]
ROOT = Path(__file__).resolve().parents[1]


def summarize(previous, extension, out):
    panel = pd.read_csv(previous / "bprna_new/panel_index.csv").set_index("index")
    expected = pd.MultiIndex.from_product([panel.index, ARMS, SEEDS], names=["index", "arm", "seed"])
    if not panel.index.is_unique or (len(panel), panel.family.nunique()) != (49, 31):
        raise ValueError("expected the frozen 49-RNA family panel")

    family_scores = {}
    for size in SCALES:
        directory = extension / size / "s17/2B" if size in ("1M", "10M") else previous / size
        rows = pd.read_csv(directory / "per_sequence_new.csv")
        short = rows.loc[rows.budget.eq("2B")].set_index(["index", "arm", "seed"]).sort_index()
        if not short.index.equals(expected.sort_values()) or not np.isfinite(short.AP).all():
            raise ValueError(f"incomplete short-budget AP series at {size}")
        families = short.index.get_level_values("index").map(panel.family)
        if not np.array_equal(short.family, families):
            raise ValueError(f"family assignments disagree with the frozen index at {size}")
        per_rna = short.AP.groupby(["index", "arm"]).mean().unstack("arm")
        family_scores[size] = per_rna.groupby(panel.family).mean()[ARMS]

    cells = pd.DataFrame({size: frame.mean() for size, frame in family_scores.items()})
    cells = cells.T.rename_axis("scale").reset_index().melt("scale", var_name="arm", value_name="AP")
    gains = family_scores["100M"] - family_scores["10M"]
    interaction = gains.pool - gains.mined
    rng = np.random.default_rng(294)
    draws = rng.choice(interaction.to_numpy(), size=(10_000, len(interaction))).mean(axis=1)
    lower, upper = np.quantile(draws, [.025, .975])
    contrast = dict(n_rnas=len(panel), n_families=len(gains), mined_gain=gains.mined.mean(),
                    pool_gain=gains.pool.mean(), interaction=interaction.mean(), lo95=lower, hi95=upper)
    out.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out / "p2_94_scale_ap.csv", index=False)
    pd.DataFrame([contrast]).to_csv(out / "p2_94_scale_interaction.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=ROOT / "results/P2_92_matched_readout")
    parser.add_argument("--extension", type=Path, default=ROOT / "results/P2_94_scale_extension")
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    summarize(args.previous, args.extension, args.out)
