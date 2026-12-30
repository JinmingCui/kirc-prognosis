"""诊断 2.0 大学特征为何没有稳定增量；只做开发期分组回测，不训练最终模型。

由原项目 src 目录运行。输入与 train_v2_model.py 相同，输出到独立诊断目录。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from train_v2_model import (
    COLLEGE_FEATURES,
    LABEL,
    ROLLING_TEST_SEASONS,
    calculate_metrics,
    load_and_merge,
    make_estimator,
)

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = (
    SCRIPT_DIR.parent / "reports" / "full_models" / "v2_diagnostics"
    if SCRIPT_DIR.name == "src"
    else SCRIPT_DIR / "diagnostic_outputs"
)

EFFICIENCY_FEATURES = [
    "college_last_ypr_strength_adjusted",
    "college_last_td_per_reception_strength_adjusted",
    "college_last_team_yards_share",
    "college_career_ypr_strength_adjusted",
    "college_career_td_per_reception_strength_adjusted",
]
STRENGTH_FEATURES = [
    feature for feature in COLLEGE_FEATURES if feature not in EFFICIENCY_FEATURES
]
COMPACT_STRENGTH_FEATURES = [
    feature
    for feature in STRENGTH_FEATURES
    if feature not in {"college_last_is_fbs", "college_last_is_below_fcs"}
]
DIAGNOSTIC_MODELS = {
    "draft_only": ["draft_pick"],
    "draft_age": ["draft_pick", "age_at_draft"],
    "draft_age_efficiency": ["draft_pick", "age_at_draft"] + EFFICIENCY_FEATURES,
    "draft_age_strength": ["draft_pick", "age_at_draft"] + STRENGTH_FEATURES,
    "draft_age_strength_compact": ["draft_pick", "age_at_draft"] + COMPACT_STRENGTH_FEATURES,
    "draft_age_college_all": ["draft_pick", "age_at_draft"] + COLLEGE_FEATURES,
}


def summarize_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in DIAGNOSTIC_MODELS:
        selected = predictions.loc[predictions["model"].eq(model)]
        rows.append(
            {
                "model": model,
                "oof_players": len(selected),
                **calculate_metrics(selected["actual"], selected["probability"]),
            }
        )
    return pd.DataFrame(rows)


def run_diagnostic_backtest(primary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []
    coefficient_rows: list[dict] = []
    for test_season in ROLLING_TEST_SEASONS:
        train = primary.loc[primary["draft_season"].lt(test_season)]
        test = primary.loc[primary["draft_season"].eq(test_season)]
        for model, features in DIAGNOSTIC_MODELS.items():
            estimator = make_estimator(model)
            estimator.fit(train[features], train[LABEL])
            probabilities = estimator.predict_proba(test[features])[:, 1]
            fold_rows.append(
                {
                    "model": model,
                    "test_season": test_season,
                    "train_last_season": test_season - 1,
                    "train_players": len(train),
                    "test_players": len(test),
                    **calculate_metrics(test[LABEL], probabilities),
                }
            )
            prediction_frames.append(
                pd.DataFrame(
                    {
                        "model": model,
                        "test_season": test_season,
                        "draft_pick": test["draft_pick"].to_numpy(),
                        "player_name": test["player_name"].to_numpy(),
                        "actual": test[LABEL].to_numpy(),
                        "probability": probabilities,
                    }
                )
            )
            if model == "draft_age_college_all":
                imputer = estimator.named_steps["imputer"]
                classifier = estimator.named_steps["classifier"]
                names = imputer.get_feature_names_out(features)
                for feature, coefficient in zip(names, classifier.coef_[0]):
                    coefficient_rows.append(
                        {
                            "test_season": test_season,
                            "train_last_season": test_season - 1,
                            "feature": feature,
                            "standardized_coefficient": coefficient,
                        }
                    )
    folds = pd.DataFrame(fold_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    summary = summarize_predictions(predictions)
    coefficients = pd.DataFrame(coefficient_rows)
    return folds, predictions, summary, coefficients


def coefficient_stability(coefficients: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature, group in coefficients.groupby("feature"):
        values = group["standardized_coefficient"]
        positive = int(values.gt(0).sum())
        negative = int(values.lt(0).sum())
        rows.append(
            {
                "feature": feature,
                "folds": len(group),
                "mean": values.mean(),
                "std": values.std(ddof=1),
                "min": values.min(),
                "max": values.max(),
                "positive_folds": positive,
                "negative_folds": negative,
                "sign_changes_across_folds": positive > 0 and negative > 0,
                "abs_mean_over_std": abs(values.mean()) / values.std(ddof=1) if values.std(ddof=1) > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("abs_mean_over_std")


def correlation_tables(primary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    correlation = primary[COLLEGE_FEATURES].corr(method="spearman")
    pairs = []
    for left_index, left in enumerate(COLLEGE_FEATURES):
        for right in COLLEGE_FEATURES[left_index + 1 :]:
            value = correlation.loc[left, right]
            if abs(value) >= 0.8:
                pairs.append(
                    {
                        "feature_1": left,
                        "feature_2": right,
                        "spearman": value,
                        "absolute_spearman": abs(value),
                    }
                )
    return correlation, pd.DataFrame(pairs).sort_values("absolute_spearman", ascending=False)


def make_differences(summary: pd.DataFrame) -> pd.DataFrame:
    indexed = summary.set_index("model")
    rows = []
    for model in DIAGNOSTIC_MODELS:
        if model in {"draft_only", "draft_age"}:
            continue
        for baseline in ["draft_only", "draft_age"]:
            rows.append(
                {
                    "model": model,
                    "baseline": baseline,
                    "delta_roc_auc": indexed.loc[model, "roc_auc"] - indexed.loc[baseline, "roc_auc"],
                    "delta_average_precision": indexed.loc[model, "average_precision"] - indexed.loc[baseline, "average_precision"],
                    "delta_brier": indexed.loc[model, "brier"] - indexed.loc[baseline, "brier"],
                    "delta_recall": indexed.loc[model, "recall"] - indexed.loc[baseline, "recall"],
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    merged = load_and_merge()
    primary = merged.loc[merged["primary_modeling_eligible"]].copy()
    folds, predictions, summary, coefficients = run_diagnostic_backtest(primary)
    stability = coefficient_stability(coefficients)
    correlation, high_correlations = correlation_tables(primary)
    differences = make_differences(summary)

    folds.to_csv(OUTPUT_DIR / "v2_diagnostic_fold_metrics.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / "v2_diagnostic_oof_predictions.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "v2_diagnostic_oof_metrics.csv", index=False)
    differences.to_csv(OUTPUT_DIR / "v2_diagnostic_differences.csv", index=False)
    coefficients.to_csv(OUTPUT_DIR / "v2_diagnostic_fold_coefficients.csv", index=False)
    stability.to_csv(OUTPUT_DIR / "v2_diagnostic_coefficient_stability.csv", index=False)
    correlation.to_csv(OUTPUT_DIR / "v2_diagnostic_spearman_correlation.csv")
    high_correlations.to_csv(OUTPUT_DIR / "v2_diagnostic_high_correlations.csv", index=False)
    pd.DataFrame(
        [
            ("evaluation", "development rolling-origin 2016-2021 only"),
            ("purpose", "diagnose feature groups, collinearity and coefficient sign stability"),
            ("not_final_model_selection", True),
            ("excluded_seasons", "2022-2023 partial follow-up"),
            ("efficiency_features", len(EFFICIENCY_FEATURES)),
            ("strength_features", len(STRENGTH_FEATURES)),
            ("compact_strength_removes", "college_last_is_fbs and constant college_last_is_below_fcs"),
        ],
        columns=["rule", "value"],
    ).to_csv(OUTPUT_DIR / "v2_diagnostic_protocol.csv", index=False)

    print("2.0 开发期原因诊断完成；没有训练最终模型")
    print("\n分组滚动 OOF 结果：")
    print(summary[["model", "roc_auc", "average_precision", "brier", "recall"]].to_string(index=False))
    print("\n高相关特征对（|Spearman| ≥ 0.8）：")
    print(high_correlations.to_string(index=False))
    print("\n跨折系数变号的特征：")
    print(stability.loc[stability["sign_changes_across_folds"], ["feature", "mean", "std", "min", "max", "positive_folds", "negative_folds"]].to_string(index=False))
    print(f"\n输出目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
