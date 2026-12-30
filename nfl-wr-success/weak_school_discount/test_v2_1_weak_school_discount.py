"""弱校重折扣的快速回归测试；测试本身不训练模型。"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from build_v2_1_weak_school_discount import (
    EXPECTED_PLAYERS,
    FACTOR_FEATURES,
    HEAVY_FEATURES,
    OUTPUT_DIR,
    weak_school_factor,
)
from evaluate_v2_1_weak_school_discount import MODELS, ROLLING_TEST_SEASONS, load_samples
from train_v2_model import LABEL


class WeakSchoolDiscountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.features = pd.read_csv(OUTPUT_DIR / "v2_1_weak_school_model_features.csv")
        cls.audit = pd.read_csv(OUTPUT_DIR / "v2_1_weak_school_player_season_audit.csv")

    def test_fixed_discount_anchor_points_and_monotonicity(self) -> None:
        srs = np.array([-30.0, -20.0, -10.0, 0.0, 10.0, 20.0])
        actual = weak_school_factor(srs)
        np.testing.assert_allclose(actual, [0.2, 0.2, 0.4, 0.7, 1.0, 1.0])
        self.assertTrue(np.all(np.diff(actual) >= 0))

    def test_snapshot_is_complete_and_old_features_remain(self) -> None:
        self.assertEqual(len(self.features), EXPECTED_PLAYERS)
        self.assertFalse(self.features.duplicated(["draft_season", "draft_pick"]).any())
        self.assertTrue(self.features["college_features_ready_v2"].all())
        self.assertFalse(self.features[HEAVY_FEATURES + FACTOR_FEATURES].isna().any().any())
        self.assertIn("college_last_ypr_strength_adjusted", self.features.columns)
        self.assertIn("college_last_team_yards_share", self.features.columns)

    def test_andy_isabella_receives_strong_umass_discount(self) -> None:
        row = self.features.loc[
            self.features["draft_season"].eq(2019) & self.features["draft_pick"].eq(62)
        ].iloc[0]
        self.assertEqual(row["player_name"], "Andy Isabella")
        self.assertAlmostEqual(row["college_last_weak_school_factor"], 0.295)
        self.assertAlmostEqual(
            row["college_last_ypr_weak_school_adjusted"],
            row["college_last_ypr_strength_adjusted"] * 0.295,
        )
        self.assertAlmostEqual(
            row["college_last_team_yards_share_weak_school_adjusted"],
            row["college_last_team_yards_share"] * 0.295,
        )

    def test_manual_td_confirmations_are_not_silently_reversed(self) -> None:
        manual = self.audit.loc[self.audit["td_manual_override"].astype(bool)]
        self.assertEqual(len(manual), 2)
        expected = manual["adjusted_tds"] * manual["weak_school_factor"]
        np.testing.assert_allclose(manual["weak_school_adjusted_tds"], expected)

    def test_model_sample_and_forward_window_match_v2(self) -> None:
        merged, primary = load_samples()
        self.assertEqual(len(merged), 287)
        self.assertEqual(len(primary), 248)
        self.assertEqual(int(primary[LABEL].sum()), 90)
        for season in ROLLING_TEST_SEASONS:
            train = primary.loc[primary["draft_season"].lt(season)]
            test = primary.loc[primary["draft_season"].eq(season)]
            self.assertLess(train["draft_season"].max(), season)
            self.assertTrue(test["draft_season"].eq(season).all())

    def test_models_do_not_add_college_totals_or_nfl_features(self) -> None:
        used = {feature for features in MODELS.values() for feature in features}
        self.assertFalse(any(feature.startswith("nfl_") for feature in used))
        forbidden = {
            "college_last_receiving_yards",
            "college_career_receiving_yards",
            "college_last_receptions",
            "college_career_receptions",
            "college_last_receiving_tds",
            "college_career_receiving_tds",
            LABEL,
        }
        self.assertTrue(forbidden.isdisjoint(used))


if __name__ == "__main__":
    unittest.main()
