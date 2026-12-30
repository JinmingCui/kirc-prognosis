"""准备 800 码标签下的大学／体测残差建模输入，不读取 NFL 逐季结果作特征。"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parents[1]
PROCESSED = WORKSPACE / "data" / "processed"
LABEL_PATH = PROCESSED / "career_800_labels" / "career_800_model_sample.csv"
COLLEGE_PATH = PROCESSED / "v2_college_features" / "v2_college_model_features.csv"
OUTPUT_DIR = WORKSPACE / "residual_modeling" / "data"
KEYS = ["draft_season", "draft_pick"]
LABEL = "success_800_ever_observed"

COMBINE_RAW = [
    "combine_height_inches",
    "combine_weight",
    "forty_yard_dash",
    "bench_press",
    "vertical_jump",
    "broad_jump",
    "three_cone",
    "shuttle",
]
COMBINE_COMPACT = [
    "combine_height_inches",
    "combine_weight",
    "forty_yard_dash",
    "speed_score_weight_adjusted",
    "explosive_vertical_times_broad",
    "agility_cone_plus_shuttle",
]
COLLEGE_COMPACT = [
    "college_last_ypr_strength_adjusted",
    "college_last_team_yards_share",
    "college_career_ypr_strength_adjusted",
    "college_last_team_srs",
    "college_ypr_times_team_srs",
    "college_share_times_team_srs",
]
INTERACTION_FEATURES = ["college_ypr_times_speed_score"]


def height_to_inches(value: object) -> float:
    if value is None or pd.isna(value):
        return float("nan")
    match = re.fullmatch(r"\s*(\d+)-(\d+)\s*", str(value))
    if not match:
        return float("nan")
    feet, inches = (int(part) for part in match.groups())
    return float(feet * 12 + inches) if inches < 12 else float("nan")


def prepare() -> pd.DataFrame:
    labels = pd.read_csv(LABEL_PATH)
    college = pd.read_csv(COLLEGE_PATH)
    if len(labels) != 296 or len(college) != 378 or labels.duplicated(KEYS).any():
        raise ValueError("标签或大学输入与定稿快照不一致")
    college_columns = KEYS + ["player_name"] + [
        "college_last_ypr_strength_adjusted",
        "college_last_td_per_reception_strength_adjusted",
        "college_last_team_yards_share",
        "college_last_team_srs",
        "college_last_conference_srs_mean",
        "college_career_ypr_strength_adjusted",
        "college_career_td_per_reception_strength_adjusted",
        "college_career_team_srs_rec_weighted",
        "college_career_conference_srs_rec_weighted",
    ]
    identity = KEYS + [
        "player_name",
        "college",
        "age_at_draft",
        "pfr_player_id",
        "combine_height",
        *COMBINE_RAW[1:],
        LABEL,
    ]
    merged = labels[identity].merge(
        college[college_columns], on=KEYS, how="inner", suffixes=("", "_feature"), validate="one_to_one"
    )
    if len(merged) != 287 or not merged["player_name"].eq(merged["player_name_feature"]).all():
        raise ValueError("标签与大学特征合并异常")
    merged = merged.drop(columns="player_name_feature")
    merged["combine_height_inches"] = merged["combine_height"].map(height_to_inches)
    merged["speed_score_weight_adjusted"] = (
        200 * merged["combine_weight"] / merged["forty_yard_dash"].pow(4)
    )
    merged["explosive_vertical_times_broad"] = merged["vertical_jump"] * merged["broad_jump"]
    merged["agility_cone_plus_shuttle"] = merged["three_cone"] + merged["shuttle"]
    merged["college_ypr_times_team_srs"] = (
        merged["college_last_ypr_strength_adjusted"] * merged["college_last_team_srs"]
    )
    merged["college_share_times_team_srs"] = (
        merged["college_last_team_yards_share"] * merged["college_last_team_srs"]
    )
    merged["college_ypr_times_speed_score"] = (
        merged["college_last_ypr_strength_adjusted"] * merged["speed_score_weight_adjusted"]
    )
    merged["primary_modeling_eligible"] = merged["draft_season"].le(2021)

    numeric = set(COMBINE_RAW + COMBINE_COMPACT + COLLEGE_COMPACT + INTERACTION_FEATURES + ["age_at_draft", "draft_pick"])
    for column in numeric:
        merged[column] = pd.to_numeric(merged[column], errors="raise")
        values = merged[column].to_numpy(dtype=float)
        if not (np.isfinite(values) | np.isnan(values)).all():
            raise ValueError(f"{column} 含正负无穷")
    if merged[LABEL].isna().any() or not merged[LABEL].isin([0, 1]).all():
        raise ValueError("800 码标签异常")
    forbidden = [column for column in merged.columns if column.startswith("nfl_y") or column.startswith("success_500")]
    if forbidden:
        raise AssertionError(f"建模输入混入旧结果字段：{forbidden}")
    return merged.sort_values(KEYS).reset_index(drop=True)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sample = prepare()
    primary = sample.loc[sample["primary_modeling_eligible"]]
    sample.to_csv(OUTPUT_DIR / "residual_modeling_sample.csv", index=False)
    missing_rows = []
    for feature in COMBINE_RAW + COMBINE_COMPACT + INTERACTION_FEATURES:
        missing_rows.append(
            {
                "feature": feature,
                "primary_players": len(primary),
                "available": int(primary[feature].notna().sum()),
                "missing": int(primary[feature].isna().sum()),
                "missing_rate": float(primary[feature].isna().mean()),
            }
        )
    missing = pd.DataFrame(missing_rows)
    missing.to_csv(OUTPUT_DIR / "residual_combine_missingness.csv", index=False)
    print("残差建模输入已生成；未使用 NFL 结果作特征")
    print(f"合并 {len(sample)} 人；主样本 {len(primary)} 人；成功 {primary[LABEL].sum()} 人")
    print("\n体测及派生特征缺失：")
    print(missing.to_string(index=False))
    print(f"\n输出目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
