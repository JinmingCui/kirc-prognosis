"""在相同样本和滚动年份上评估“生涯单季>800码”标签下的候选模型。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE = SCRIPT_DIR.parent
sys.path.insert(0, str(WORKSPACE / "model_v2"))
sys.path.insert(0, str(WORKSPACE / "weak_school_discount"))

from train_v2_model import (  # noqa: E402
    COLLEGE_FEATURES,
    ROLLING_TEST_SEASONS,
    calculate_metrics,
    make_estimator,
)
from build_career_800_labels import LABEL, OBSERVED_THROUGH_SEASON  # noqa: E402
from build_v2_1_weak_school_discount import HEAVY_FEATURES  # noqa: E402

PROCESSED = WORKSPACE / "data" / "processed"
LABEL_PATH = PROCESSED / "career_800_labels" / "career_800_model_sample.csv"
COLLEGE_PATH = PROCESSED / "v2_college_features" / "v2_college_model_features.csv"
HEAVY_PATH = PROCESSED / "v2_1_weak_school_discount" / "v2_1_weak_school_model_features.csv"
OUTPUT_DIR = SCRIPT_DIR / "outputs"
KEYS = ["draft_season", "draft_pick"]
PRIMARY_LAST_SEASON = 2021
EFFICIENCY_ORIGINAL = [
    "college_last_ypr_strength_adjusted",
    "college_last_td_per_reception_strength_adjusted",
    "college_last_team_yards_share",
    "college_career_ypr_strength_adjusted",
    "college_career_td_per_reception_strength_adjusted",
]
STRENGTH_FEATURES = [feature for feature in COLLEGE_FEATURES if feature not in EFFICIENCY_ORIGINAL]
MODELS = {
    "draft_only": ["draft_pick"],
    "draft_age": ["draft_pick", "age_at_draft"],
    "v2_original_efficiency": ["draft_pick", "age_at_draft"] + EFFICIENCY_ORIGINAL,
    "v2_1_heavy_efficiency": ["draft_pick", "age_at_draft"] + HEAVY_FEATURES,
    "v2_original_all": ["draft_pick", "age_at_draft"] + COLLEGE_FEATURES,
    "v2_1_heavy_all": ["draft_pick", "age_at_draft"] + HEAVY_FEATURES + STRENGTH_FEATURES,
}


def load_samples() -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = pd.read_csv(LABEL_PATH)
    college = pd.read_csv(COLLEGE_PATH)
    heavy = pd.read_csv(HEAVY_PATH)
    if len(labels) != 296 or len(college) != 378 or labels.duplicated(KEYS).any():
        raise ValueError("新标签或大学特征输入与定稿快照不一致")
    if not set(labels[LABEL].unique()).issubset({0, 1}) or labels[LABEL].isna().any():
        raise ValueError("800 码标签不是完整严格的 0／1")
    identity = KEYS + ["player_name", "college", "age_at_draft", "pfr_player_id"]
    label_columns = [
        LABEL,
        "label_status_800",
        "observed_through_season",
        "nfl_yard_seasons_observed",
        "success_800_season",
        "success_800_career_season",
        "max_career_season_yards_observed",
        "label_changed_vs_snap_500",
    ]
    college_columns = KEYS + ["player_name"] + COLLEGE_FEATURES + ["college_features_ready_v2"]
    merged = labels[identity + label_columns].merge(
        college[college_columns], on=KEYS, how="inner", suffixes=("", "_feature"), validate="one_to_one"
    )
    if len(merged) != 287 or not merged["player_name"].eq(merged["player_name_feature"]).all():
        raise ValueError("新标签与大学特征合并人数或姓名异常")
    merged = merged.drop(columns="player_name_feature")
    merged = merged.merge(
        heavy[KEYS + HEAVY_FEATURES], on=KEYS, how="left", validate="one_to_one"
    )
    if merged[COLLEGE_FEATURES + HEAVY_FEATURES].isna().any().any():
        raise ValueError("模型输入存在缺失大学特征")
    merged["primary_modeling_eligible"] = merged["draft_season"].le(PRIMARY_LAST_SEASON)
    merged["primary_exclusion_reason"] = np.where(
        merged["primary_modeling_eligible"], "", "partial_career_followup_not_used_for_training_or_testing"
    )
    primary = merged.loc[merged["primary_modeling_eligible"]].copy()
    if len(primary) != 248 or primary["age_at_draft"].isna().any():
        raise ValueError("主建模样本人数或年龄异常")
    if not merged["observed_through_season"].eq(OBSERVED_THROUGH_SEASON).all():
        raise ValueError("生涯标签观察截止赛季不一致")
    return merged.sort_values(KEYS).reset_index(drop=True), primary


def rolling_backtest(primary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []
    for test_season in ROLLING_TEST_SEASONS:
        train = primary.loc[primary["draft_season"].lt(test_season)]
        test = primary.loc[primary["draft_season"].eq(test_season)]
        if train["draft_season"].max() >= test_season:
            raise AssertionError("滚动训练混入未来年份")
        if train[LABEL].nunique() != 2 or test[LABEL].nunique() != 2:
            raise ValueError(f"{test_season} 年训练或测试只有一个类别")
        for model, features in MODELS.items():
            estimator = make_estimator(model)
            estimator.fit(train[features], train[LABEL])
            probabilities = estimator.predict_proba(test[features])[:, 1]
            fold_rows.append(
                {
                    "model": model,
                    "test_season": test_season,
                    "train_last_season": int(train["draft_season"].max()),
                    "train_players": len(train),
                    "train_successes": int(train[LABEL].sum()),
                    "test_players": len(test),
                    "test_successes": int(test[LABEL].sum()),
                    **calculate_metrics(test[LABEL], probabilities),
                }
            )
            prediction_frames.append(
                pd.DataFrame(
                    {
                        "model": model,
                        "draft_season": test_season,
                        "draft_pick": test["draft_pick"].to_numpy(),
                        "player_name": test["player_name"].to_numpy(),
                        "actual": test[LABEL].to_numpy(),
                        "probability": probabilities,
                    }
                )
            )
    folds = pd.DataFrame(fold_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    summaries = []
    for model in MODELS:
        selected = predictions.loc[predictions["model"].eq(model)]
        summaries.append(
            {
                "model": model,
                "oof_players": len(selected),
                "oof_successes": int(selected["actual"].sum()),
                **calculate_metrics(selected["actual"], selected["probability"]),
            }
        )
    return folds, predictions, pd.DataFrame(summaries)


def comparisons(summary: pd.DataFrame) -> pd.DataFrame:
    indexed = summary.set_index("model")
    pairs = [
        ("v2_original_efficiency", "draft_age"),
        ("v2_1_heavy_efficiency", "draft_age"),
        ("v2_1_heavy_efficiency", "v2_original_efficiency"),
        ("v2_original_all", "draft_age"),
        ("v2_1_heavy_all", "draft_age"),
        ("v2_1_heavy_all", "v2_original_all"),
        ("v2_original_all", "draft_only"),
        ("v2_1_heavy_all", "draft_only"),
    ]
    rows = []
    for candidate, baseline in pairs:
        row = {"comparison": f"{candidate} - {baseline}"}
        for metric in ["roc_auc", "average_precision", "brier", "recall", "f1"]:
            row[f"delta_{metric}"] = indexed.loc[candidate, metric] - indexed.loc[baseline, metric]
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    merged, primary = load_samples()
    folds, predictions, summary = rolling_backtest(primary)
    differences = comparisons(summary)
    merged.to_csv(OUTPUT_DIR / "career_800_merged_evaluation_sample.csv", index=False)
    folds.to_csv(OUTPUT_DIR / "career_800_rolling_fold_metrics.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / "career_800_rolling_oof_predictions.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "career_800_rolling_oof_metrics.csv", index=False)
    differences.to_csv(OUTPUT_DIR / "career_800_model_comparisons.csv", index=False)
    pd.DataFrame(
        [
            ("label", LABEL),
            ("rule", "any NFL season receiving yards strictly greater than 800 through 2025"),
            ("evaluation", "same rolling origin 2016-2021 and same 248-player primary sample as 2.0"),
            ("primary_successes_observed", int(primary[LABEL].sum())),
            ("zero_caveat", "not yet successful through 2025; recent careers are unfinished"),
            ("cross_label_metric_warning", "AUC under different label definitions is not a model-improvement comparison"),
            ("final_model_trained", "no; development comparison only"),
        ],
        columns=["rule", "value"],
    ).to_csv(OUTPUT_DIR / "career_800_evaluation_protocol.csv", index=False)

    display = ["model", "roc_auc", "average_precision", "brier", "recall", "f1"]
    print("生涯单季>800码标签的滚动验证完成；没有训练最终模型")
    print(f"主样本：{len(primary)} 人；观察到成功 {primary[LABEL].sum()} 人；截至 2025 尚未成功 {(1-primary[LABEL]).sum()} 人")
    print("\n2016—2021 滚动 OOF 汇总：")
    print(summary[display].to_string(index=False))
    print("\n关键差值：")
    print(differences.to_string(index=False))
    print("\n逐届 ROC AUC：")
    print(folds.pivot(index="test_season", columns="model", values="roc_auc").to_string())
    print("\n逐届测试成功人数：")
    print(folds.loc[folds["model"].eq("draft_only"), ["test_season", "test_players", "test_successes"]].to_string(index=False))
    print(f"\n输出目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
