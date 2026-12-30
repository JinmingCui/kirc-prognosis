"""训练并保存 800 码标签下的顺位＋身高＋灵活度开发期升级候选模型。"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import experiment_residual_models as experiment
from experiment_missing_handling import make_estimator as make_robust_estimator
from prepare_residual_modeling import LABEL

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "final_model"
MODEL_PATH = OUTPUT_DIR / "career_800_draft_height_agility.joblib"
FEATURES = ["draft_pick", "combine_height_inches", "agility_cone_plus_shuttle"]
MODEL_NAME = "height_agility_no_indicators"
MISSING_MODE = "none"


def coefficients(estimator: Pipeline, features: list[str]) -> pd.DataFrame:
    imputer = estimator.named_steps["imputer"]
    classifier = estimator.named_steps["classifier"]
    names = imputer.get_feature_names_out(features)
    return pd.DataFrame(
        {
            "feature": names,
            "standardized_coefficient": classifier.coef_[0],
            "odds_ratio_per_one_sd": np.exp(classifier.coef_[0]),
        }
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    primary = experiment.load_primary()
    features = FEATURES
    estimator = make_robust_estimator(features, MISSING_MODE)
    estimator.fit(primary[features], primary[LABEL])

    fixed_metrics = pd.read_csv(experiment.OUTPUT_DIR / "missing_handling_oof_metrics.csv")
    selected_metrics = fixed_metrics.loc[fixed_metrics["model"].isin(["draft_only", MODEL_NAME])].copy()
    indexed = selected_metrics.set_index("model")
    metric_names = ["roc_auc", "average_precision", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "brier"]
    comparison = pd.DataFrame(
        [
            {
                "metric": metric,
                "draft_only": indexed.loc["draft_only", metric],
                MODEL_NAME: indexed.loc[MODEL_NAME, metric],
                "delta_upgrade_minus_baseline": indexed.loc[MODEL_NAME, metric] - indexed.loc["draft_only", metric],
            }
            for metric in metric_names
        ]
    )
    expected_improvements = {
        "roc_auc": 1,
        "average_precision": 1,
        "accuracy": 1,
        "balanced_accuracy": 1,
        "precision": 1,
        "recall": 1,
        "f1": 1,
        "brier": -1,
    }
    for metric, direction in expected_improvements.items():
        delta = indexed.loc[MODEL_NAME, metric] - indexed.loc["draft_only", metric]
        if not delta * direction > 0:
            raise AssertionError(f"升级候选的 {metric} 未超过顺位基线")

    coefficient = coefficients(estimator, features)
    fold_coefficient_frames = []
    for test_season in experiment.TEST_SEASONS:
        train = primary.loc[primary["draft_season"].lt(test_season)]
        fold_features = FEATURES
        fold_estimator = make_robust_estimator(fold_features, MISSING_MODE)
        fold_estimator.fit(train[fold_features], train[LABEL])
        fold_coefficient = coefficients(fold_estimator, fold_features)
        fold_coefficient.insert(0, "test_season", test_season)
        fold_coefficient_frames.append(fold_coefficient)
    fold_coefficients = pd.concat(fold_coefficient_frames, ignore_index=True)

    artifact = {
        "estimator": estimator,
        "features": FEATURES,
        "label": LABEL,
        "label_rule": "any NFL season receiving yards strictly greater than 800 through 2025",
        "model_role": "development_upgrade_candidate_over_draft_only_baseline",
        "training_first_season": int(primary["draft_season"].min()),
        "training_last_season": int(primary["draft_season"].max()),
        "training_players": len(primary),
        "training_successes": int(primary[LABEL].sum()),
        "training_not_yet_successes": int((1 - primary[LABEL]).sum()),
        "prediction_threshold": 0.5,
        "estimator_description": "train-fold median imputation without missing indicators, standardization, L2 logistic regression C=1.0",
        "agility_feature": "three_cone + shuttle; missing values use train-fold median without an extra missingness penalty",
        "college_features_used": False,
        "selection_caveat": "selected after development comparisons; no untouched independent test remains",
        "recent_career_caveat": "zero means not yet successful through 2025, not completed-career failure",
        "unseen_test_claim": False,
        "rolling_oof_metrics": indexed.loc[MODEL_NAME].to_dict(),
        "baseline_rolling_oof_metrics": indexed.loc["draft_only"].to_dict(),
    }
    joblib.dump(artifact, MODEL_PATH)
    metadata = {key: value for key, value in artifact.items() if key != "estimator"}
    (OUTPUT_DIR / "career_800_draft_height_agility_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    selected_metrics.to_csv(OUTPUT_DIR / "career_800_upgrade_vs_baseline_metrics.csv", index=False)
    comparison.to_csv(OUTPUT_DIR / "career_800_upgrade_metric_deltas.csv", index=False)
    coefficient.to_csv(OUTPUT_DIR / "career_800_upgrade_final_coefficients.csv", index=False)
    fold_coefficients.to_csv(OUTPUT_DIR / "career_800_upgrade_fold_coefficients.csv", index=False)
    pd.read_csv(experiment.OUTPUT_DIR / "missing_handling_oof_predictions.csv").loc[
        lambda frame: frame["model"].isin(["draft_only", MODEL_NAME])
    ].to_csv(OUTPUT_DIR / "career_800_upgrade_oof_predictions.csv", index=False)
    pd.read_csv(experiment.OUTPUT_DIR / "missing_handling_fold_metrics.csv").loc[
        lambda frame: frame["model"].isin(["draft_only", MODEL_NAME])
    ].to_csv(OUTPUT_DIR / "career_800_upgrade_fold_metrics.csv", index=False)

    reloaded = joblib.load(MODEL_PATH)
    probabilities = reloaded["estimator"].predict_proba(primary[FEATURES])[:, 1]
    median_height = float(primary["combine_height_inches"].median())
    median_agility = float(primary["agility_cone_plus_shuttle"].median())
    missing_probe = pd.DataFrame(
        {
            "draft_pick": [32, 32],
            "combine_height_inches": [np.nan, 73.0],
            "agility_cone_plus_shuttle": [11.2, np.nan],
        }
    )
    median_probe = pd.DataFrame(
        {
            "draft_pick": [32, 32],
            "combine_height_inches": [median_height, 73.0],
            "agility_cone_plus_shuttle": [11.2, median_agility],
        }
    )
    missing_probability = reloaded["estimator"].predict_proba(missing_probe)[:, 1]
    median_probability = reloaded["estimator"].predict_proba(median_probe)[:, 1]
    checks = [
        ("artifact_reloads", True),
        ("exact_three_features", reloaded["features"] == FEATURES),
        ("correct_800_label", reloaded["label"] == LABEL),
        ("training_snapshot", len(primary) == 248 and reloaded["training_players"] == 248),
        ("success_snapshot", int(primary[LABEL].sum()) == 64 and reloaded["training_successes"] == 64),
        ("probabilities_finite_in_range", bool(np.isfinite(probabilities).all() and (probabilities >= 0).all() and (probabilities <= 1).all())),
        ("missing_height_uses_median_without_penalty", bool(np.isclose(missing_probability[0], median_probability[0]))),
        ("missing_agility_uses_median_without_penalty", bool(np.isclose(missing_probability[1], median_probability[1]))),
        ("all_eight_metrics_improved", len(metric_names) == 8),
        ("no_college_features_in_final_model", reloaded["college_features_used"] is False),
        ("no_unseen_test_claim", reloaded["unseen_test_claim"] is False),
        ("selection_caveat_retained", "no untouched independent test" in reloaded["selection_caveat"]),
    ]
    verification = pd.DataFrame(checks, columns=["check", "passed"])
    verification.to_csv(OUTPUT_DIR / "career_800_upgrade_verification.csv", index=False)
    if not verification["passed"].all():
        raise AssertionError("模型保存后验证未全部通过")

    print("顺位＋身高＋灵活度升级候选已训练、保存并重新加载")
    print("\n与只看顺位的滚动 OOF 对比：")
    print(selected_metrics[["model", "roc_auc", "average_precision", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "brier"]].to_string(index=False))
    print("\n最终模型系数：")
    print(coefficient.to_string(index=False))
    print("\n各折原始特征系数方向：")
    print(fold_coefficients.loc[fold_coefficients["feature"].isin(FEATURES)].pivot(index="feature", columns="test_season", values="standardized_coefficient").to_string())
    print(f"\n{len(verification)} 项验证通过；模型文件：{MODEL_PATH}")


if __name__ == "__main__":
    main()
