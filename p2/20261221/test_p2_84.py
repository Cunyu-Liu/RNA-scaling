import importlib.util
import random
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("p284", Path(__file__).with_name("p2_84_budget_readout.py"))
p284 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(p284)


class Normalize:
    @staticmethod
    def normalize_pairs(pairs):
        return {tuple(sorted(p)) for p in pairs}


class Mine:
    @staticmethod
    def mine_negs(rec, rng, k):
        return [p for p in [(0, 5), (1, 6), (0, 5), (2, 20)]]


class TestP284(unittest.TestCase):
    def test_ap_ties_and_range(self):
        truth = {(0, 4), (1, 5)}
        pool = {(0, 4), (1, 5), (0, 5), (2, 6)}
        self.assertAlmostEqual(p284.average_precision(truth, pool, {p: 1.0 for p in pool}), 0.5)
        self.assertAlmostEqual(p284.average_precision(truth, pool, {(0, 4): 1, (1, 5): 1, (0, 5): 1, (2, 6): 0}), 2 / 3)
        self.assertAlmostEqual(p284.average_precision(truth, pool, {(0, 4): 2, (1, 5): 2, (0, 5): 1, (2, 6): 0}), 1.0)
        self.assertIsNone(p284.average_precision(set(), pool, {p: 1 for p in pool}))

    def test_manifests_match_and_are_deterministic(self):
        records = {"train": [{"ids": [0, 1, 2, 3] * 8, "pairs": [(0, 20)]}]}
        pools = {"train": [{(0, 20), (0, 8), (1, 9), (2, 10)}]}
        args = (records, pools, 2701, Normalize, Mine)
        first = p284.make_manifests(*args)
        second = p284.make_manifests(records, pools, 2701, Normalize, Mine)
        self.assertEqual(first, second)
        row = first["train"][0]
        self.assertEqual(row["positive"], [(0, 20)])
        self.assertEqual(len(row["mined"]), len(row["pool"]))
        self.assertEqual(len(row["mined"]), len(set(row["mined"])))
        self.assertEqual(len(row["pool"]), len(set(row["pool"])))
        self.assertNotIn((0, 20), row["pool"])

    def test_interaction_sign(self):
        global p284
        old = p284.args_draws
        p284.args_draws = 50
        try:
            rows = []
            for index in range(4):
                for budget, arm, value in (("2B", "mined", 0), ("2B", "pool", 0.1),
                                           ("5.9B", "mined", 0.2), ("5.9B", "pool", 0.5)):
                    for seed in p284.SEEDS:
                        rows.append({"index": index, "budget": budget, "arm": arm, "seed": seed, "f1": value})
            result = p284.paired_contrast(rows, "f1", Normalize)
            self.assertAlmostEqual(result["mean"], 0.2)
            self.assertEqual(result["n_sequences"], 4)
        finally:
            p284.args_draws = old


    def test_independent_analyzer_recovers_known_interaction(self):
        import importlib.util
        import numpy as np
        import pandas as pd
        spec = importlib.util.spec_from_file_location("analyze284", Path(__file__).with_name("analyze_p2_84.py"))
        analyzer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(analyzer)
        rows = []
        for index in range(150):
            for budget, arm, value in (("2B", "mined", 0.1), ("2B", "pool", 0.2),
                                       ("5.9B", "mined", 0.2), ("5.9B", "pool", 0.6)):
                for seed in p284.SEEDS:
                    rows.append({"index": index, "budget": budget, "arm": arm, "seed": seed, "f1": value})
        result = analyzer.effect(pd.DataFrame(rows), "f1", 150, draws=50)
        self.assertAlmostEqual(result["interaction"]["mean"], 0.3)
        self.assertEqual(result["interaction"]["n_sequences"], 150)
        np.testing.assert_allclose(result["interaction"]["ci95"], [0.3, 0.3])


if __name__ == "__main__":
    unittest.main()
