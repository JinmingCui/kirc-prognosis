"""在定稿 2.0 特征上增加弱校重折扣，不读取 NFL 标签、不覆盖旧结果。

学校质量系数只使用 CFBD 学校 SRS：
clip(0.70 + 0.03 * SRS, 0.20, 1.00)。
SRS>=10 保留 100%，SRS=0 保留 70%，SRS=-10 保留 40%，SRS<=-20 保留 20%。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parents[1]
INPUT_DIR = WORKSPACE / "data" / "processed" / "v2_college_features"
OUTPUT_DIR = WORKSPACE / "data" / "processed" / "v2_1_weak_school_discount"
MODEL_INPUT = INPUT_DIR / "v2_college_model_features.csv"
AUDIT_INPUT = INPUT_DIR / "v2_college_player_season_audit.csv"
KEYS = ["draft_season", "draft_pick"]
EXPECTED_PLAYERS = 378
EXPECTED_AUDIT_ROWS = 1294

HEAVY_FEATURES = [
    "college_last_ypr_weak_school_adjusted",
    "college_last_td_per_reception_weak_school_adjusted",
    "college_last_team_yards_share_weak_school_adjusted",
    "college_career_ypr_weak_school_adjusted",
    "college_career_td_per_reception_weak_school_adjusted",
]
FACTOR_FEATURES = [
    "college_last_weak_school_factor",
    "college_career_weak_school_factor_rec_weighted",
]


def weak_school_factor(srs: pd.Series | np.ndarray | float) -> pd.Series | np.ndarray:
    """弱校非线性前的固定线性折算，并限制在 20%—100%。"""
    return np.clip(0.70 + 0.03 * np.asarray(srs, dtype=float), 0.20, 1.00)


def pooled_ratio(rows: pd.DataFrame, numerator: str) -> float:
    positive = rows["REC"].gt(0)
    if not positive.any():
        return float("nan")
    selected = rows.loc[positive]
    if selected[["REC", numerator]].isna().any().any():
        return float("nan")
    receptions = selected["REC"].sum()
    return float(selected[numerator].sum() / receptions) if receptions > 0 else float("nan")


def reception_weighted_factor(rows: pd.DataFrame) -> float:
    positive = rows["REC"].gt(0)
    if not positive.any():
        return float("nan")
    selected = rows.loc[positive]
    if selected[["REC", "weak_school_factor"]].isna().any().any():
        return float("nan")
    return float(np.average(selected["weak_school_factor"], weights=selected["REC"]))


def build_features() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = pd.read_csv(MODEL_INPUT)
    audit = pd.read_csv(AUDIT_INPUT)
    if len(base) != EXPECTED_PLAYERS or len(audit) != EXPECTED_AUDIT_ROWS:
        raise ValueError("2.0 输入人数或逐季审计行数与定稿快照不一致")
    if base.duplicated(KEYS).any():
        raise ValueError("2.0 球员特征存在重复主键")
    if not base["college_features_ready_v2"].all():
        raise ValueError("2.0 输入仍有未就绪球员")
    if audit.duplicated(KEYS + ["season", "playerId", "team"]).any():
        raise ValueError("2.0 逐季审计存在重复记录")

    audit["weak_school_factor"] = weak_school_factor(audit["srs_rating"])
    audit["weak_school_adjusted_yards"] = audit["adjusted_yards"] * audit["weak_school_factor"]
    audit["weak_school_adjusted_tds"] = audit["adjusted_tds"] * audit["weak_school_factor"]

    rows: list[dict] = []
    for key, player_rows in audit.groupby(KEYS, sort=False):
        draft_season, draft_pick = key
        final = player_rows.loc[player_rows["is_last_college_season"].astype(bool)]
        if final.empty:
            raise ValueError(f"缺少最后大学赛季：{key}")
        last_factor = reception_weighted_factor(final)
        career_factor = reception_weighted_factor(player_rows)
        rows.append(
            {
                "draft_season": int(draft_season),
                "draft_pick": int(draft_pick),
                "college_last_ypr_weak_school_adjusted": pooled_ratio(
                    final, "weak_school_adjusted_yards"
                ),
                "college_last_td_per_reception_weak_school_adjusted": pooled_ratio(
                    final, "weak_school_adjusted_tds"
                ),
                "college_career_ypr_weak_school_adjusted": pooled_ratio(
                    player_rows, "weak_school_adjusted_yards"
                ),
                "college_career_td_per_reception_weak_school_adjusted": pooled_ratio(
                    player_rows, "weak_school_adjusted_tds"
                ),
                "college_last_weak_school_factor": last_factor,
                "college_career_weak_school_factor_rec_weighted": career_factor,
            }
        )
    heavy = pd.DataFrame(rows)
    merged = base.merge(heavy, on=KEYS, how="left", validate="one_to_one")
    merged["college_last_team_yards_share_weak_school_adjusted"] = (
        merged["college_last_team_yards_share"] * merged["college_last_weak_school_factor"]
    )
    if merged[HEAVY_FEATURES + FACTOR_FEATURES].isna().any().any():
        raise ValueError("弱校重折扣特征出现缺失，不能用零冒充")

    for original, discounted in [
        ("college_last_ypr_strength_adjusted", "college_last_ypr_weak_school_adjusted"),
        ("college_last_td_per_reception_strength_adjusted", "college_last_td_per_reception_weak_school_adjusted"),
        ("college_last_team_yards_share", "college_last_team_yards_share_weak_school_adjusted"),
        ("college_career_ypr_strength_adjusted", "college_career_ypr_weak_school_adjusted"),
        ("college_career_td_per_reception_strength_adjusted", "college_career_td_per_reception_weak_school_adjusted"),
    ]:
        if (merged[discounted] > merged[original] + 1e-10).any():
            raise AssertionError(f"重折扣后数值反而增大：{discounted}")

    summary = pd.DataFrame(
        [
            ("players", len(merged)),
            ("audit_rows", len(audit)),
            ("formula", "clip(0.70 + 0.03 * school_SRS, 0.20, 1.00)"),
            ("srs_10_or_above_retained", "100%"),
            ("srs_0_retained", "70%"),
            ("srs_minus_10_retained", "40%"),
            ("srs_minus_20_or_below_retained", "20%"),
            ("last_factor_min", merged["college_last_weak_school_factor"].min()),
            ("last_factor_median", merged["college_last_weak_school_factor"].median()),
            ("last_factor_max", merged["college_last_weak_school_factor"].max()),
            ("last_factor_below_0_5_players", int(merged["college_last_weak_school_factor"].lt(0.5).sum())),
            ("last_factor_below_0_7_players", int(merged["college_last_weak_school_factor"].lt(0.7).sum())),
            ("last_factor_full_players", int(merged["college_last_weak_school_factor"].eq(1.0).sum())),
            ("nfl_labels_used", "no"),
            ("old_files_overwritten", "no"),
            ("manual_td_rule", "Sampson/Hazel 已确认 adjusted_tds 继续乘本版学校系数"),
        ],
        columns=["rule", "value"],
    )
    return merged, audit, summary


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    features, audit, summary = build_features()
    features.to_csv(OUTPUT_DIR / "v2_1_weak_school_model_features.csv", index=False)
    audit.to_csv(OUTPUT_DIR / "v2_1_weak_school_player_season_audit.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "v2_1_weak_school_discount_summary.csv", index=False)
    pd.DataFrame(
        [
            ("college_last_ypr_weak_school_adjusted", "2.0 最后赛季折算 YPR 再乘学校 SRS 重折扣"),
            ("college_last_td_per_reception_weak_school_adjusted", "2.0 最后赛季折算 TD/REC 再乘学校 SRS 重折扣"),
            ("college_last_team_yards_share_weak_school_adjusted", "2.0 最后赛季球队码数占比再乘最后赛季学校 SRS 重折扣"),
            ("college_career_ypr_weak_school_adjusted", "各季 2.0 折算码数乘当季学校系数后求和，再除以生涯接球数"),
            ("college_career_td_per_reception_weak_school_adjusted", "各季 2.0 折算达阵乘当季学校系数后求和，再除以生涯接球数"),
        ],
        columns=["feature", "meaning"],
    ).to_csv(OUTPUT_DIR / "v2_1_weak_school_feature_dictionary.csv", index=False)
    print("2.1 弱校重折扣特征已生成；未覆盖 2.0，未读取 NFL 标签")
    print(summary.to_string(index=False))
    print(f"输出目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
