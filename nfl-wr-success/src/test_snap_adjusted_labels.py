"""新标签核心规则的合成数据测试，不读取或修改任何真实项目数据。

运行方式：在 PyCharm 中右键本文件并选择 Run。
也可以在项目虚拟环境中运行：python -m unittest test_snap_adjusted_labels.py
"""

from __future__ import annotations

import unittest

import pandas as pd

from build_snap_adjusted_labels import evaluate_player, lookup_snap_and_reconcile


def fake_seasons(draft_season: int, rows: list[tuple[float, float, float]]) -> pd.DataFrame:
    """每行依次是进攻档数、同届 P25、接球码数。"""
    return pd.DataFrame(
        [
            {
                "draft_season": draft_season,
                "nfl_season": draft_season + offset,
                "offense_snaps": snaps,
                "snap_p25": p25,
                "low_participation": snaps < p25,
                "receiving_yards": yards,
                "evaluation": "not_needed_after_label",
                "counts_toward_three": 0,
                "qualifying_after_season": pd.NA,
                "deferred_after_season": pd.NA,
                "label_after_season": pd.NA,
            }
            for offset, (snaps, p25, yards) in enumerate(rows)
        ]
    )


class SnapAdjustedLabelTests(unittest.TestCase):
    def test_low_snap_600_yards_is_deferred_not_success(self) -> None:
        records = fake_seasons(2020, [(50, 100, 600), (200, 100, 400), (200, 100, 500)])
        result, audited = evaluate_player(records)
        self.assertEqual(result["success_500_snap_adjusted"], 1)
        self.assertEqual(result["success_season"], 2022)
        self.assertEqual(result["deferred_seasons"], 1)
        self.assertEqual(result["qualifying_seasons_observed"], 2)
        self.assertEqual(audited.iloc[0]["evaluation"], "deferred_low_participation")

    def test_snaps_equal_to_p25_count_as_qualifying(self) -> None:
        records = fake_seasons(2020, [(100, 100, 400)] * 3)
        result, audited = evaluate_player(records)
        self.assertEqual(result["success_500_snap_adjusted"], 0)
        self.assertEqual(result["qualifying_seasons_observed"], 3)
        self.assertEqual(result["deferred_seasons"], 0)
        self.assertTrue(audited["counts_toward_three"].eq(1).all())

    def test_incomplete_followup_is_not_failure(self) -> None:
        records = fake_seasons(2023, [(50, 100, 100), (200, 100, 400), (200, 100, 450)])
        result, _ = evaluate_player(records)
        self.assertTrue(pd.isna(result["success_500_snap_adjusted"]))
        self.assertEqual(result["label_status"], "insufficient_followup_through_2025")
        self.assertEqual(result["qualifying_seasons_observed"], 2)
        self.assertEqual(result["deferred_seasons"], 1)

    def test_success_can_move_to_fourth_career_season(self) -> None:
        records = fake_seasons(
            2020,
            [(50, 100, 100), (200, 100, 400), (200, 100, 450), (200, 100, 700)],
        )
        result, _ = evaluate_player(records)
        self.assertEqual(result["success_500_snap_adjusted"], 1)
        self.assertEqual(result["success_career_season"], 4)
        self.assertEqual(result["deferred_seasons"], 1)
        self.assertEqual(result["qualifying_seasons_observed"], 3)

    def test_three_qualifying_failures_can_end_in_fourth_career_season(self) -> None:
        records = fake_seasons(
            2020,
            [(50, 100, 900), (200, 100, 100), (200, 100, 200), (200, 100, 300)],
        )
        result, _ = evaluate_player(records)
        self.assertEqual(result["success_500_snap_adjusted"], 0)
        self.assertEqual(result["last_evaluated_season"], 2023)
        self.assertEqual(result["qualifying_seasons_observed"], 3)
        self.assertEqual(result["deferred_seasons"], 1)

    def test_offense_snaps_without_receiving_record_means_zero_yards(self) -> None:
        player = pd.Series({"pfr_player_id": "Test01"})
        stats_info = {
            "stats_status": "no_record_zero",
            "games": 0,
            "receiving_yards": 0,
        }
        snaps = pd.DataFrame(
            [
                {
                    "pfr_player_id": "Test01",
                    "offense_snaps": 9.0,
                    "snap_games": 1,
                    "snap_source_rows": 1,
                    "snap_player_name": "Test Player",
                    "snap_positions": "WR",
                }
            ]
        ).set_index("pfr_player_id", drop=False)
        result = lookup_snap_and_reconcile(player, stats_info, snaps)
        self.assertEqual(result["offense_snaps"], 9.0)
        self.assertEqual(result["receiving_yards"], 0)
        self.assertEqual(result["yards_status"], "no_receiving_record_zero")

    def test_missing_threshold_pauses_label(self) -> None:
        records = fake_seasons(2020, [(100, 100, 400)])
        records.loc[0, "snap_p25"] = float("nan")
        records["low_participation"] = records["low_participation"].astype("object")
        records.loc[0, "low_participation"] = pd.NA
        result, audited = evaluate_player(records)
        self.assertTrue(pd.isna(result["success_500_snap_adjusted"]))
        self.assertEqual(result["label_status"], "snap_data_review")
        self.assertEqual(audited.iloc[0]["evaluation"], "unresolved_snap_data_review")


if __name__ == "__main__":
    unittest.main()
