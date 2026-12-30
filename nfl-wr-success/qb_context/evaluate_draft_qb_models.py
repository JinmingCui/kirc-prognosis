"""在完全相同的滚动年份上检验选秀前 QB 特征的增量，不使用新秀后信息。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE = SCRIPT_DIR.parent
RESIDUAL_DIR = WORKSPACE / "residual_modeling"
sys.path.insert(0, str(RESIDUAL_DIR))
import experiment_residual_models as experiment
from experiment_missing_handling import make_estimator
from prepare_residual_modeling import LABEL

DATA_PATH = SCRIPT_DIR / "data" / "residual_modeling_with_draft_qb.csv"
OUTPUT_DIR = SCRIPT_DIR / "outputs"
CURRENT_FEATURES = ["draft_pick", "combine_height_inches", "agility_cone_plus_shuttle"]
TEAM_QB = "draft_qb_team_epa_per_dropback_era_adjusted"
PRIMARY_QB = "draft_qb_primary_epa_per_dropback_era_adjusted"
SPECS = {
    "draft_only": ["draft_pick"],
    "height_agility": CURRENT_FEATURES,
    "draft_plus_team_qb": ["draft_pick", TEAM_QB],
    "height_agility_plus_team_qb": CURRENT_FEATURES + [TEAM_QB],
    "height_agility_plus_primary_qb": CURRENT_FEATURES + [PRIMARY_QB],
}
UPGRADE_CANDIDATES = ["height_agility_plus_team_qb", "height_agility_plus_primary_qb"]
METRICS = ["roc_auc", "average_precision", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "brier"]


def coefficient_frame(estimator, features: list[str], test_season: int, model: str) -> pd.DataFrame:
    coefficients = estimator.named_steps["classifier"].coef_[0]
    return pd.DataFrame({
        "model": model,
        "test_season": test_season,
        "feature": features,
        "standardized_coefficient": coefficients,
    })


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(DATA_PATH)
    primary = sample.loc[sample["primary_modeling_eligible"]].sort_values(["draft_season", "draft_pick"]).reset_index(drop=True)
    if len(primary) != 248 or int(primary[LABEL].sum()) != 64:
        raise ValueError("主样本快照改变")
    if primary[["draft_pick", TEAM_QB, PRIMARY_QB]].isna().any().any():
        raise ValueError("QB 或顺位特征出现意外缺失；体测缺失仍按训练折中位数处理")

    fold_rows = []
    prediction_frames = []
    coefficient_frames = []
    for test_season in experiment.TEST_SEASONS:
        train = primary.loc[primary["draft_season"].lt(test_season)]
        test = primary.loc[primary["draft_season"].eq(test_season)]
        if train["draft_season"].max() >= test_season:
            raise AssertionError("滚动训练混入未来届")
        for model, features in SPECS.items():
            estimator = make_estimator(features, "none")
            estimator.fit(train[features], train[LABEL])
            probabilities = estimator.predict_proba(test[features])[:, 1]
            fold_rows.append({
                "model": model,
                "test_season": test_season,
                "train_last_season": test_season - 1,
                "train_players": len(train),
                "test_players": len(test),
                "test_successes": int(test[LABEL].sum()),
                **experiment.metrics(test[LABEL], probabilities),
            })
            prediction_frames.append(pd.DataFrame({
                "model": model,
                "draft_season": test_season,
                "draft_pick": test["draft_pick"].to_numpy(),
                "player_name": test["player_name"].to_numpy(),
                "draft_team_qb_strength": test[TEAM_QB].to_numpy(),
                "draft_primary_qb_strength": test[PRIMARY_QB].to_numpy(),
                "actual": test[LABEL].to_numpy(),
                "probability": probabilities,
            }))
            coefficient_frames.append(coefficient_frame(estimator, features, test_season, model))

    folds = pd.DataFrame(fold_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    coefficients = pd.concat(coefficient_frames, ignore_index=True)
    summaries = []
    for model in SPECS:
        selected = predictions.loc[predictions["model"].eq(model)]
        summaries.append({
            "model": model,
            "oof_players": len(selected),
            "oof_successes": int(selected["actual"].sum()),
            **experiment.metrics(selected["actual"], selected["probability"]),
        })
    summary = pd.DataFrame(summaries).set_index("model", drop=False)
    if len(predictions.loc[predictions["model"].eq("height_agility")]) != 169:
        raise ValueError("滚动 OOF 人数异常")
    if int(predictions.loc[predictions["model"].eq("height_agility"), "actual"].sum()) != 39:
        raise ValueError("滚动 OOF 成功人数异常")

    previous = pd.read_csv(RESIDUAL_DIR / "outputs" / "missing_handling_oof_metrics.csv").set_index("model")
    replication_rows = []
    for new_name, old_name in [("draft_only", "draft_only"), ("height_agility", "height_agility_no_indicators")]:
        for metric in METRICS:
            difference = float(summary.loc[new_name, metric] - previous.loc[old_name, metric])
            replication_rows.append({"model": new_name, "metric": metric, "difference_from_previous": difference, "passed": abs(difference) < 1e-10})
    replication = pd.DataFrame(replication_rows)
    if not replication["passed"].all():
        raise AssertionError("未能复现原滚动结果，不能比较 QB 增量")

    comparison_rows = []
    for model in SPECS:
        for metric in METRICS:
            comparison_rows.append({
                "model": model,
                "metric": metric,
                "value": summary.loc[model, metric],
                "delta_vs_draft_only": summary.loc[model, metric] - summary.loc["draft_only", metric],
                "delta_vs_height_agility": summary.loc[model, metric] - summary.loc["height_agility", metric],
            })
    comparison = pd.DataFrame(comparison_rows)

    eligible = []
    for candidate in UPGRADE_CANDIDATES:
        if (
            summary.loc[candidate, "average_precision"] > summary.loc["height_agility", "average_precision"]
            and summary.loc[candidate, "roc_auc"] > summary.loc["height_agility", "roc_auc"]
            and summary.loc[candidate, "brier"] < summary.loc["height_agility", "brier"]
        ):
            eligible.append(candidate)
    selected = max(eligible, key=lambda model: summary.loc[model, "average_precision"]) if eligible else None
    selection = {
        "selection_rule": "AP and ROC AUC must increase and Brier must decrease versus height_agility; among eligible choose highest AP",
        "eligible_candidates": eligible,
        "selected_candidate": selected,
        "promote_to_final_model": selected is not None,
        "selection_caveat": "QB candidates are development comparisons on the previously used rolling seasons; no untouched independent test remains",
        "no_post_draft_qb_features_used": True,
        "qb_feature_timing": "draft season minus one, drafted team's prior regular season",
    }

    folds.to_csv(OUTPUT_DIR / "draft_qb_fold_metrics.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / "draft_qb_oof_predictions.csv", index=False)
    summary.reset_index(drop=True).to_csv(OUTPUT_DIR / "draft_qb_oof_metrics.csv", index=False)
    comparison.to_csv(OUTPUT_DIR / "draft_qb_metric_deltas.csv", index=False)
    coefficients.to_csv(OUTPUT_DIR / "draft_qb_fold_coefficients.csv", index=False)
    replication.to_csv(OUTPUT_DIR / "baseline_replication_checks.csv", index=False)
    (OUTPUT_DIR / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")

    print("选秀前 QB 增量滚动检验完成；原模型结果已逐项复现")
    print("\n总体滚动 OOF：")
    print(summary.reset_index(drop=True)[["model", *METRICS]].to_string(index=False))
    print("\n各届 AUC：")
    print(folds.pivot(index="test_season", columns="model", values="roc_auc").round(4).to_string())
    print("\nQB 系数方向（正数代表越强越有利）：")
    print(coefficients.loc[coefficients["feature"].isin([TEAM_QB, PRIMARY_QB])].pivot_table(index=["model", "feature"], columns="test_season", values="standardized_coefficient").round(4).to_string())
    print(f"\n选择结果：{json.dumps(selection, ensure_ascii=False)}")
    print(f"输出目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
