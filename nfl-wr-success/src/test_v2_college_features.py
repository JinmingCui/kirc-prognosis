"""2.0 大学效率折算规则的合成数据测试，不读取或修改真实项目数据。

运行方式：在 PyCharm 中右键本文件并选择 Run。
也可以在项目虚拟环境中运行：python -m unittest test_v2_college_features.py
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from build_v2_college_features import (
    MODEL_FEATURES,
    add_previous_season_strength_fallback,
    add_strength_adjustments,
    apply_manual_td_adjustments,
    division_flags,
    pooled_ratio,
    reception_weighted_average,
    srs_path_for_season,
)
from download_college_strength import source_settings, validate_payload


def fake_inputs(
    fbs_ypr: float = 10.0,
    fcs_ypr: float = 20.0,
    target_fcs_ypr: float | None = None,
    target_fcs_td: float = 2.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """构造两个联赛；A 为 FBS，B 为 FCS，B1 是被检查的目标球员。"""
    target_ypr = fcs_ypr if target_fcs_ypr is None else target_fcs_ypr
    specifications = [
        ("A1", "Power", "Alpha One", "fbs", fbs_ypr, 1.0),
        ("A2", "Power", "Alpha Two", "fbs", fbs_ypr, 1.0),
        ("B1", "Small", "Beta One", "fcs", target_ypr, target_fcs_td),
        ("B2", "Small", "Beta Two", "fcs", fcs_ypr, 2.0),
        ("B3", "Small", "Beta Three", "fcs", fcs_ypr, 2.0),
    ]
    seasons = pd.DataFrame(
        [
            {
                "season": 2022,
                "playerId": player_id,
                "player": school,
                "team": school,
                "conference": conference,
                "position": "WR",
                "REC": 10.0,
                "YDS": ypr * 10.0,
                "TD": td,
                "team_key": player_id.lower(),
                "conference_key": conference.lower(),
            }
            for player_id, conference, school, _, ypr, td in specifications
        ]
    )
    ratings = pd.DataFrame(
        [
            {
                "season": 2022,
                "team_key": player_id.lower(),
                "srs_classification": division,
                "srs_source": "expanded",
                "srs_source_season": 2022,
                "srs_fallback_used": False,
                "srs_rating": 10.0 if division == "fbs" else 0.0,
                "srs_conference": conference,
                "srs_conference_key": conference.lower(),
                "conference_srs_mean": 10.0 if division == "fbs" else 0.0,
                "conference_srs_teams": 3,
            }
            for player_id, conference, _, division, _, _ in specifications
        ]
    )
    return seasons, ratings


def fake_srs_record(team: str = "Alpha") -> dict:
    """classification 是级别；division 故意使用联盟内部分区，防止再混用。"""
    return {
        "year": 2004,
        "team": team,
        "classification": "fbs",
        "conference": "Power",
        "division": "East",
        "ranking": 1,
        "rating": 10.0,
    }


class V2CollegeFeatureTests(unittest.TestCase):
    def test_inflated_fcs_efficiency_is_discounted_by_real_peer_data(self) -> None:
        seasons, ratings = fake_inputs(fbs_ypr=10.0, fcs_ypr=20.0)
        result = add_strength_adjustments(seasons, ratings).set_index("playerId")
        # FCS 其他球员为 20 码／次，FBS 为 10 码／次，所以系数是 0.5。
        self.assertAlmostEqual(result.loc["B1", "ypr_adjustment_factor"], 0.5)
        self.assertAlmostEqual(result.loc["B1", "adjusted_yards"], 100.0)
        self.assertAlmostEqual(result.loc["B1", "td_adjustment_factor"], 0.5)

    def test_lower_efficiency_league_is_not_forced_to_fixed_discount(self) -> None:
        seasons, ratings = fake_inputs(fbs_ypr=10.0, fcs_ypr=5.0)
        result = add_strength_adjustments(seasons, ratings).set_index("playerId")
        # 数据决定系数；不是“低级别一律乘 0.8”。这里应为 10／5=2。
        self.assertAlmostEqual(result.loc["B1", "ypr_adjustment_factor"], 2.0)

    def test_player_is_removed_from_own_conference_baseline(self) -> None:
        seasons, ratings = fake_inputs(
            fbs_ypr=10.0, fcs_ypr=20.0, target_fcs_ypr=40.0
        )
        result = add_strength_adjustments(seasons, ratings).set_index("playerId")
        # B1 本人 40，其他两名 FCS 球员都是 20；正确分母是 20，不是含本人的 26.67。
        self.assertAlmostEqual(result.loc["B1", "peer_ypr_other"], 20.0)
        self.assertAlmostEqual(result.loc["B1", "ypr_adjustment_factor"], 0.5)

    def test_sample_non_wr_gets_adjustment_without_entering_peer_pool(self) -> None:
        seasons, ratings = fake_inputs(
            fbs_ypr=10.0, fcs_ypr=20.0, target_fcs_ypr=40.0
        )
        seasons.loc[seasons["playerId"].eq("B1"), "position"] = "RB"
        without_target = add_strength_adjustments(seasons, ratings).set_index("playerId")
        self.assertTrue(np.isnan(without_target.loc["B1", "adjusted_yards"]))

        result = add_strength_adjustments(
            seasons, ratings, target_player_ids={"B1"}
        ).set_index("playerId")
        self.assertFalse(bool(result.loc["B1", "peer_pool_wr"]))
        self.assertTrue(bool(result.loc["B1", "adjustment_eligible"]))
        self.assertAlmostEqual(result.loc["B1", "peer_ypr_other"], 20.0)
        self.assertAlmostEqual(result.loc["B1", "ypr_adjustment_factor"], 0.5)
        self.assertAlmostEqual(result.loc["B1", "adjusted_yards"], 200.0)

    def test_zero_peer_td_rate_returns_missing_not_infinity(self) -> None:
        seasons, ratings = fake_inputs(target_fcs_td=2.0)
        seasons.loc[seasons["playerId"].isin(["B2", "B3"]), "TD"] = 0.0
        result = add_strength_adjustments(seasons, ratings).set_index("playerId")
        self.assertTrue(np.isnan(result.loc["B1", "td_adjustment_factor"]))
        self.assertTrue(np.isnan(result.loc["B1", "adjusted_tds"]))

    def test_strength_fallback_only_fills_missing_team_and_marks_source(self) -> None:
        ratings = pd.DataFrame(
            [
                {"season": 2019, "team_key": "alpha", "srs_source": "expanded", "srs_rating": 10.0},
                {"season": 2019, "team_key": "beta", "srs_source": "expanded", "srs_rating": -5.0},
                {"season": 2020, "team_key": "alpha", "srs_source": "standard_fbs", "srs_rating": 12.0},
            ]
        )
        result = add_previous_season_strength_fallback(
            ratings, {2020: 2019}
        ).set_index(["season", "team_key"])
        alpha = result.loc[(2020, "alpha")]
        beta = result.loc[(2020, "beta")]
        self.assertEqual(alpha["srs_rating"], 12.0)
        self.assertEqual(alpha["srs_source_season"], 2020)
        self.assertFalse(bool(alpha["srs_fallback_used"]))
        self.assertEqual(beta["srs_rating"], -5.0)
        self.assertEqual(beta["srs_source_season"], 2019)
        self.assertTrue(bool(beta["srs_fallback_used"]))
        self.assertEqual(beta["srs_source"], "previous_season_expanded")

    def test_strength_fallback_target_does_not_enter_peer_pool(self) -> None:
        seasons, ratings = fake_inputs(fbs_ypr=10.0, fcs_ypr=20.0)
        ratings.loc[ratings["team_key"].eq("b1"), "srs_fallback_used"] = True
        result = add_strength_adjustments(
            seasons, ratings, target_player_ids={"B1"}
        ).set_index("playerId")
        self.assertFalse(bool(result.loc["B1", "peer_pool_wr"]))
        self.assertTrue(bool(result.loc["B1", "adjustment_eligible"]))
        self.assertAlmostEqual(result.loc["B1", "peer_ypr_other"], 20.0)
        self.assertAlmostEqual(result.loc["B1", "ypr_adjustment_factor"], 0.5)

    def test_missing_current_conference_pool_uses_previous_ypr_and_td(self) -> None:
        current_seasons, current_ratings = fake_inputs()
        previous_seasons, previous_ratings = fake_inputs()
        previous_seasons["season"] = 2021
        previous_ratings["season"] = 2021
        previous_ratings["srs_source_season"] = 2021
        current_ratings.loc[
            current_ratings["srs_conference_key"].eq("small"),
            ["srs_fallback_used", "srs_source_season"],
        ] = [True, 2021]
        seasons = pd.concat([previous_seasons, current_seasons], ignore_index=True)
        ratings = pd.concat([previous_ratings, current_ratings], ignore_index=True)
        result = add_strength_adjustments(
            seasons, ratings, target_player_ids={"B1"}
        )
        target = result.loc[
            result["season"].eq(2022) & result["playerId"].eq("B1")
        ].iloc[0]
        self.assertAlmostEqual(target["ypr_adjustment_factor"], 0.5)
        self.assertAlmostEqual(target["td_adjustment_factor"], 0.5)
        self.assertEqual(target["ypr_baseline_source_season"], 2021)
        self.assertEqual(target["td_baseline_source_season"], 2021)
        self.assertTrue(bool(target["ypr_baseline_fallback_used"]))
        self.assertTrue(bool(target["td_baseline_fallback_used"]))

    def test_zero_peer_td_uses_immediate_previous_season_baseline(self) -> None:
        current_seasons, current_ratings = fake_inputs()
        previous_seasons, previous_ratings = fake_inputs()
        previous_seasons["season"] = 2021
        previous_ratings["season"] = 2021
        previous_ratings["srs_source_season"] = 2021
        current_seasons.loc[
            current_seasons["playerId"].isin(["B2", "B3"]), "TD"
        ] = 0.0
        seasons = pd.concat([previous_seasons, current_seasons], ignore_index=True)
        ratings = pd.concat([previous_ratings, current_ratings], ignore_index=True)
        result = add_strength_adjustments(seasons, ratings)
        target = result.loc[
            result["season"].eq(2022) & result["playerId"].eq("B1")
        ].iloc[0]
        self.assertAlmostEqual(target["peer_td_per_reception_other"], 0.2)
        self.assertAlmostEqual(target["fbs_td_per_reception_other"], 0.1)
        self.assertAlmostEqual(target["td_adjustment_factor"], 0.5)
        self.assertAlmostEqual(target["adjusted_tds"], 1.0)
        self.assertEqual(target["td_baseline_source_season"], 2021)
        self.assertTrue(bool(target["td_baseline_fallback_used"]))

    def test_td_fallback_does_not_search_two_years_back(self) -> None:
        current_seasons, current_ratings = fake_inputs()
        previous_seasons, previous_ratings = fake_inputs()
        for frame in [current_seasons, previous_seasons]:
            frame.loc[frame["playerId"].isin(["B2", "B3"]), "TD"] = 0.0
        previous_seasons["season"] = 2021
        previous_ratings["season"] = 2021
        previous_ratings["srs_source_season"] = 2021
        seasons = pd.concat([previous_seasons, current_seasons], ignore_index=True)
        ratings = pd.concat([previous_ratings, current_ratings], ignore_index=True)
        result = add_strength_adjustments(seasons, ratings)
        target = result.loc[
            result["season"].eq(2022) & result["playerId"].eq("B1")
        ].iloc[0]
        self.assertTrue(np.isnan(target["td_adjustment_factor"]))
        self.assertTrue(pd.isna(target["td_baseline_source_season"]))
        self.assertFalse(bool(target["td_baseline_fallback_used"]))

    def test_user_approved_td_values_are_applied_and_audited(self) -> None:
        rows = pd.DataFrame(
            [
                {"playerId": "169855", "season": 2005, "TD": 1.0, "adjusted_tds": np.nan},
                {"playerId": "498387", "season": 2011, "TD": 0.0, "adjusted_tds": np.nan},
                {"playerId": "other", "season": 2022, "TD": 2.0, "adjusted_tds": 1.5},
            ]
        )
        result = apply_manual_td_adjustments(rows).set_index("playerId")
        self.assertEqual(result.loc["169855", "adjusted_tds"], 1.0)
        self.assertEqual(result.loc["498387", "adjusted_tds"], 0.0)
        self.assertTrue(bool(result.loc["169855", "td_manual_override"]))
        self.assertTrue(bool(result.loc["498387", "td_manual_override"]))
        self.assertIn("用户确认", result.loc["169855", "td_override_note"])
        self.assertEqual(result.loc["other", "adjusted_tds"], 1.5)
        self.assertFalse(bool(result.loc["other", "td_manual_override"]))

        wrong_raw = rows.copy()
        wrong_raw.loc[wrong_raw["playerId"].eq("169855"), "TD"] = 2.0
        with self.assertRaisesRegex(ValueError, "原始数据不符"):
            apply_manual_td_adjustments(wrong_raw)

    def test_pooled_efficiency_is_weighted_by_receptions(self) -> None:
        rows = pd.DataFrame(
            {
                "REC": [10.0, 30.0],
                "adjusted_yards": [100.0, 600.0],
            }
        )
        # 两季简单平均会得到 15；正确的总分子／总分母结果是 17.5。
        self.assertAlmostEqual(pooled_ratio(rows, "adjusted_yards"), 17.5)

    def test_missing_adjustment_is_not_silently_ignored(self) -> None:
        rows = pd.DataFrame(
            {"REC": [10.0, 20.0], "adjusted_yards": [100.0, np.nan]}
        )
        self.assertTrue(np.isnan(pooled_ratio(rows, "adjusted_yards")))

    def test_school_strength_uses_reception_weights(self) -> None:
        rows = pd.DataFrame(
            {"REC": [10.0, 30.0], "srs_rating": [0.0, 10.0]}
        )
        self.assertAlmostEqual(reception_weighted_average(rows, "srs_rating"), 7.5)

    def test_division_flags_and_model_columns(self) -> None:
        rows = pd.DataFrame({"srs_classification": ["ii"]})
        division, is_fbs, is_fcs, is_below = division_flags(rows)
        self.assertEqual((division, is_fbs, is_fcs, is_below), ("ii", 0.0, 0.0, 1.0))
        forbidden = {
            "college_last_receiving_yards",
            "college_career_receiving_yards",
            "college_last_receptions",
            "college_career_receptions",
            "college_last_receiving_tds",
            "college_career_receiving_tds",
        }
        self.assertTrue(forbidden.isdisjoint(MODEL_FEATURES))

    def test_download_validation_keeps_official_missing_classification(self) -> None:
        alpha = fake_srs_record("Alpha")
        beta = fake_srs_record("Beta")
        beta.update({"classification": None, "conference": None, "division": None})
        gamma = fake_srs_record("Gamma")
        gamma.update({"classification": "  ", "conference": "Small"})
        result = validate_payload([alpha, beta, gamma], 2004)
        self.assertEqual(len(result), 3)
        self.assertEqual(result.loc[0, "classification"], "fbs")
        self.assertEqual(result.loc[0, "division"], "East")
        self.assertTrue(pd.isna(result.loc[1, "classification"]))
        self.assertEqual(result.loc[2, "classification"], "  ")

    def test_exact_duplicate_is_removed_but_conflicting_duplicate_fails(self) -> None:
        row = fake_srs_record()
        result = validate_payload([row, row.copy()], 2004)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.attrs["exact_duplicates_removed"], 1)

        conflicting = row.copy()
        conflicting["rating"] = 9.0
        with self.assertRaisesRegex(RuntimeError, "内容冲突的重复学校"):
            validate_payload([row, conflicting], 2004)

    def test_complementary_duplicate_uses_complete_metadata(self) -> None:
        incomplete = fake_srs_record("Charlotte")
        incomplete.update({
            "year": 2013,
            "classification": None,
            "conference": None,
            "division": None,
            "ranking": 213,
            "rating": -34.7,
        })
        complete = incomplete.copy()
        complete.update({
            "classification": "fcs",
            "conference": "FCS Independents",
        })
        result = validate_payload([incomplete, complete], 2013)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.loc[0, "classification"], "fcs")
        self.assertEqual(result.loc[0, "conference"], "FCS Independents")
        self.assertEqual(result.loc[0, "ranking"], 213)
        self.assertEqual(result.loc[0, "rating"], -34.7)
        self.assertEqual(result.attrs["complementary_duplicates_merged"], 1)

        conflicting = complete.copy()
        conflicting["classification"] = "fbs"
        with self.assertRaisesRegex(RuntimeError, "内容冲突的重复学校"):
            validate_payload([complete, conflicting], 2013)

    def test_2020_uses_standard_fbs_source_only(self) -> None:
        self.assertEqual(source_settings(2020)[1:3], (
            "https://api.collegefootballdata.com/ratings/srs",
            "cfbd_srs_standard",
        ))
        self.assertEqual(source_settings(2019)[2], "cfbd_srs_expanded")
        self.assertEqual(
            srs_path_for_season(2020).name, "cfbd_srs_standard_2020.csv"
        )
        self.assertEqual(
            srs_path_for_season(2021).name, "cfbd_srs_expanded_2021.csv"
        )

    def test_standard_fbs_scope_supplies_classification_with_source(self) -> None:
        row = fake_srs_record()
        row["year"] = 2020
        del row["classification"]
        result = validate_payload([row], 2020, default_classification="fbs")
        self.assertEqual(result.loc[0, "classification"], "fbs")
        self.assertEqual(
            result.loc[0, "classification_source"], "endpoint_scope_standard_fbs"
        )

        row["classification"] = "fcs"
        with self.assertRaisesRegex(RuntimeError, "FBS 专用接口混入其他级别"):
            validate_payload([row], 2020, default_classification="fbs")

    def test_blank_classification_is_unknown_not_below_fcs(self) -> None:
        for missing_value in [pd.NA, ""]:
            division, is_fbs, is_fcs, is_below = division_flags(
                pd.DataFrame({"srs_classification": [missing_value]})
            )
            self.assertEqual(division, "")
            self.assertTrue(np.isnan(is_fbs))
            self.assertTrue(np.isnan(is_fcs))
            self.assertTrue(np.isnan(is_below))

        seasons, ratings = fake_inputs()
        ratings.loc[ratings["team_key"].eq("b1"), "srs_classification"] = ""
        result = add_strength_adjustments(seasons, ratings).set_index("playerId")
        self.assertTrue(np.isnan(result.loc["B1", "ypr_adjustment_factor"]))
        self.assertTrue(np.isnan(result.loc["B1", "adjusted_yards"]))


if __name__ == "__main__":
    unittest.main()
