"""2.0 合并和建模管线的快速测试，不写出模型结果。"""

import unittest

import numpy as np
import pandas as pd

from train_v2_model import (
    COLLEGE_FEATURES,
    LABEL,
    MODEL_FEATURES,
    ROLLING_TEST_SEASONS,
    calculate_metrics,
    load_and_merge,
    make_estimator,
)


class V2ModelTests(unittest.TestCase):
    def test_real_merge_snapshot_and_primary_window(self) -> None:
        merged = load_and_merge()
        primary = merged.loc[merged["primary_modeling_eligible"]]
        self.assertEqual(len(merged), 287)
        self.assertEqual(len(primary), 248)
        self.assertEqual(int(primary[LABEL].sum()), 90)
        self.assertEqual(primary["draft_season"].max(), 2021)
        self.assertEqual(merged["draft_season"].max(), 2023)
        self.assertFalse(merged.loc[~merged["primary_modeling_eligible"], "primary_modeling_eligible"].any())

    def test_rolling_seasons_are_forward_only(self) -> None:
        self.assertEqual(ROLLING_TEST_SEASONS, [2016, 2017, 2018, 2019, 2020, 2021])
        merged = load_and_merge()
        primary = merged.loc[merged["primary_modeling_eligible"]]
        for season in ROLLING_TEST_SEASONS:
            train = primary.loc[primary["draft_season"].lt(season)]
            test = primary.loc[primary["draft_season"].eq(season)]
            self.assertLess(train["draft_season"].max(), season)
            self.assertTrue(test["draft_season"].eq(season).all())
            self.assertEqual(train[LABEL].nunique(), 2)
            self.assertEqual(test[LABEL].nunique(), 2)

    def test_model_features_exclude_nfl_results_and_college_totals(self) -> None:
        used = {feature for features in MODEL_FEATURES.values() for feature in features}
        self.assertEqual(len(COLLEGE_FEATURES), 12)
        forbidden_exact = {
            "success_500",
            "success_500_original",
            LABEL,
            "college_last_receiving_yards",
            "college_career_receiving_yards",
            "college_last_receptions",
            "college_career_receptions",
            "college_last_receiving_tds",
            "college_career_receiving_tds",
        }
        self.assertTrue(forbidden_exact.isdisjoint(used))
        self.assertFalse(any(feature.startswith("nfl_") for feature in used))

    def test_metrics_on_perfect_probabilities(self) -> None:
        metrics = calculate_metrics(pd.Series([0, 1]), np.array([0.1, 0.9]))
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["average_precision"], 1.0)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["brier"], 0.01)

    def test_imputer_is_fit_on_training_values_only(self) -> None:
        train = pd.DataFrame({"draft_pick": [1.0, 3.0, 2.0, 4.0]})
        labels = pd.Series([0, 0, 1, 1])
        estimator = make_estimator("draft_only")
        estimator.fit(train, labels)
        self.assertEqual(estimator.named_steps["imputer"].statistics_[0], 2.5)


if __name__ == "__main__":
    unittest.main()
