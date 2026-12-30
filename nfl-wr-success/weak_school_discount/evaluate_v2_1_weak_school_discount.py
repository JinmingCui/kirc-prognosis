"""用与 2.0 完全相同的滚动年份、标签和模型设置评估弱校重折扣。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE = SCRIPT_DIR.parent
sys.path.insert(0, str(WORKSPACE / "model_v2"))

from train_v2_model import (  # noqa: E402
    COLLEGE_FEATURES,
    LABEL,
    ROLLING_TEST_SEASONS,
    calculate_metrics,
    load_and_merge,
    make_estimator,
)
from build_v2_1_weak_school_discount import HEAVY_FEATURES  # noqa: E402

HEAVY_PATH = (
    WORKSPACE
    / "data"
    / "processed"
    / "v2_1_weak_school_discount"
    / "v2_1_weak_school_model_features.csv"
)
OUTPUT_DIR = SCRIPT_DIR / "outputs"
KEYS = ["draft_season", "draft_pick"]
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
    merged = load_and_merge()
    heavy = pd.read_csv(HEAVY_PATH)
    extra = ["college_last_weak_school_factor", "college_career_weak_school_factor_rec_weighted"]
    merged = merged.merge(
        heavy[KEYS + HEAVY_FEATURES + extra],
        on=KEYS,
        how="left",
        validate="one_to_one",
    )
    if merged[HEAVY_FEATURES].isna().any().any():
        raise ValueError("建模样本的弱校重折扣特征存在缺失")
    primary = merged.loc[merged["primary_modeling_eligible"]].copy()
    if len(merged) != 287 or len(primary) != 248:
        raise ValueError("合并人数与 2.0 定稿快照不一致")
    return merged, primary


def rolling_backtest(primary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []
    coefficient_rows: list[dict] = []
    for test_season in ROLLING_TEST_SEASONS:
        train = primary.loc[primary["draft_season"].lt(test_season)]
        test = primary.loc[primary["draft_season"].eq(test_season)]
        if train["draft_season"].max() >= test_season:
            raise AssertionError("滚动训练混入未来年份")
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
                    "test_players": len(test),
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
            if model == "v2_1_heavy_all":
                imputer = estimator.named_steps["imputer"]
                classifier = estimator.named_steps["classifier"]
                names = imputer.get_feature_names_out(features)
                for feature, coefficient in zip(names, classifier.coef_[0]):
                    coefficient_rows.append(
                        {
                            "test_season": test_season,
                            "feature": feature,
                            "standardized_coefficient": coefficient,
                        }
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
    return folds, predictions, pd.DataFrame(summaries), pd.DataFrame(coefficient_rows)


def comparisons(summary: pd.DataFrame) -> pd.DataFrame:
    indexed = summary.set_index("model")
    pairs = [
        ("v2_original_efficiency", "draft_age"),
        ("v2_1_heavy_efficiency", "draft_age"),
        ("v2_1_heavy_efficiency", "v2_original_efficiency"),
        ("v2_original_all", "draft_age"),
        ("v2_1_heavy_all", "draft_age"),
        ("v2_1_heavy_all", "v2_original_all"),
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
    folds, predictions, summary, coefficients = rolling_backtest(primary)
    differences = comparisons(summary)
    merged.to_csv(OUTPUT_DIR / "v2_1_merged_evaluation_sample.csv", index=False)
    folds.to_csv(OUTPUT_DIR / "v2_1_rolling_fold_metrics.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / "v2_1_rolling_oof_predictions.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "v2_1_rolling_oof_metrics.csv", index=False)
    differences.to_csv(OUTPUT_DIR / "v2_1_model_comparisons.csv", index=False)
    coefficients.to_csv(OUTPUT_DIR / "v2_1_heavy_all_fold_coefficients.csv", index=False)
    pd.DataFrame(
        [
            ("evaluation", "same rolling origin 2016-2021 as 2.0"),
            ("label", LABEL),
            ("primary_players", len(primary)),
            ("primary_successes", int(primary[LABEL].sum())),
            ("weak_school_formula_fixed_before_backtest", "clip(0.70+0.03*SRS,0.20,1.00)"),
            ("heavy_discount_applied_to", "last/career YPR, last/career TD per reception, last team yards share"),
            ("raw_college_totals_used", "no"),
            ("nfl_labels_used_for_discount", "no"),
            ("final_model_trained", "no; development comparison only"),
            ("unseen_test_claim", "no"),
        ],
        columns=["rule", "value"],
    ).to_csv(OUTPUT_DIR / "v2_1_evaluation_protocol.csv", index=False)

    display = ["model", "roc_auc", "average_precision", "brier", "recall", "f1"]
    print("2.1 弱校重折扣滚动验证完成；没有训练最终模型")
    print("\n2016—2021 滚动 OOF 汇总：")
    print(summary[display].to_string(index=False))
    print("\n关键差值：")
    print(differences.to_string(index=False))
    print("\n逐届 ROC AUC：")
    print(folds.pivot(index="test_season", columns="model", values="roc_auc").to_string())
    print("\n2019 届详细指标：")
    print(folds.loc[folds["test_season"].eq(2019), display].to_string(index=False))
    print(f"\n输出目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
