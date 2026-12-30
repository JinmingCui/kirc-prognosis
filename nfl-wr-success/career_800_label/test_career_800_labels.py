"""生涯单季>800码标签及建模输入的回归测试。"""

import sys
import unittest
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from build_career_800_labels import LABEL, OBSERVED_THROUGH_SEASON, OUTPUT_DIR, summarize_labels
from evaluate_career_800_models import MODELS, ROLLING_TEST_SEASONS, load_samples


class Career800LabelTests(unittest.TestCase):
    def test_strict_boundary_late_breakout_and_no_nfl_record(self) -> None:
        base = pd.DataFrame(
            {
                "draft_season": [2020, 2020, 2020],
                "draft_pick": [1, 2, 3],
                "success_500_snap_adjusted": [0, 0, 0],
            }
        )
        seasons = pd.DataFrame(
            {
                "draft_season": [2020, 2020, 2020],
                "draft_pick": [1, 1, 2],
                "nfl_season": [2020, 2022, 2020],
                "career_season": [1, 3, 1],
                "receiving_yards": [800, 801, 800],
                "low_participation": [False, True, False],
            }
        )
        labels, _ = summarize_labels(base, seasons)
        indexed = labels.set_index("draft_pick")
        self.assertEqual(indexed.loc[1, LABEL], 1)
        self.assertEqual(indexed.loc[1, "success_800_career_season"], 3)
        self.assertEqual(indexed.loc[2, LABEL], 0)
        self.assertEqual(indexed.loc[2, "max_career_season_yards_observed"], 800)
        self.assertEqual(indexed.loc[3, LABEL], 0)
        self.assertEqual(indexed.loc[3, "label_status_800"], "no_nfl_yard_record_through_2025")

    def test_real_snapshot_and_hopkins_802_boundary_example(self) -> None:
        labels = pd.read_csv(OUTPUT_DIR / "career_800_model_sample.csv")
        self.assertEqual(len(labels), 296)
        self.assertFalse(labels.duplicated(["draft_season", "draft_pick"]).any())
        self.assertTrue(set(labels[LABEL].unique()).issubset({0, 1}))
        self.assertTrue(labels["observed_through_season"].eq(OBSERVED_THROUGH_SEASON).all())
        hopkins = labels.loc[labels["player_name"].eq("DeAndre Hopkins")].iloc[0]
        self.assertEqual(hopkins[LABEL], 1)
        self.assertEqual(hopkins["success_800_season"], 2013)
        self.assertEqual(hopkins["success_800_yards"], 802)

    def test_all_player_labels_include_waddle_and_devonta(self) -> None:
        labels = pd.read_csv(OUTPUT_DIR / "career_800_labels_all.csv")
        self.assertEqual(len(labels), 609)
        for name in ["Jaylen Waddle", "DeVonta Smith"]:
            row = labels.loc[labels["player_name"].eq(name)].iloc[0]
            self.assertEqual(row[LABEL], 1)
            self.assertEqual(row["success_800_season"], 2021)

    def test_old_label_is_retained_and_change_flag_is_exact(self) -> None:
        labels = pd.read_csv(OUTPUT_DIR / "career_800_model_sample.csv")
        self.assertIn("success_500_snap_adjusted", labels.columns)
        expected = labels[LABEL].ne(labels["success_500_snap_adjusted"])
        self.assertTrue(labels["label_changed_vs_snap_500"].eq(expected).all())

    def test_model_sample_and_forward_window(self) -> None:
        merged, primary = load_samples()
        self.assertEqual(len(merged), 287)
        self.assertEqual(len(primary), 248)
        self.assertEqual(primary["draft_season"].max(), 2021)
        for season in ROLLING_TEST_SEASONS:
            train = primary.loc[primary["draft_season"].lt(season)]
            test = primary.loc[primary["draft_season"].eq(season)]
            self.assertLess(train["draft_season"].max(), season)
            self.assertTrue(test["draft_season"].eq(season).all())
            self.assertEqual(train[LABEL].nunique(), 2)
            self.assertEqual(test[LABEL].nunique(), 2)

    def test_models_do_not_use_old_or_new_labels_as_features(self) -> None:
        used = {feature for features in MODELS.values() for feature in features}
        self.assertNotIn(LABEL, used)
        self.assertNotIn("success_500_snap_adjusted", used)
        self.assertNotIn("success_500_original", used)
        self.assertFalse(any(feature.startswith("nfl_") for feature in used))


if __name__ == "__main__":
    unittest.main()
