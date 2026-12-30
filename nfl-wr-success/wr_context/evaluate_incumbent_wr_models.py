"""滚动检验入队前外接手竞争是否提高选秀时 800 码预测。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE = SCRIPT_DIR.parent
sys.path.insert(0, str(WORKSPACE / "residual_modeling"))
import experiment_residual_models as experiment
from experiment_missing_handling import make_estimator
from prepare_residual_modeling import LABEL

OUTPUT_DIR = SCRIPT_DIR / "outputs"
CURRENT = ["draft_pick", "combine_height_inches", "agility_cone_plus_shuttle"]
WR1_YARDS = "draft_incumbent_wr1_yards_era_adjusted"
GOOD_COUNT = "draft_incumbent_good_wr_count_800"
WR1_SHARE = "draft_incumbent_wr1_target_share"
SPECS = {
    "draft_only": ["draft_pick"],
    "height_agility": CURRENT,
    "current_plus_incumbent_wr1_yards": CURRENT + [WR1_YARDS],
    "current_plus_incumbent_good_wr_count": CURRENT + [GOOD_COUNT],
    "current_plus_incumbent_wr1_target_share": CURRENT + [WR1_SHARE],
}
CANDIDATES = [name for name in SPECS if name.startswith("current_plus_")]
METRICS = ["roc_auc", "average_precision", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "brier"]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(SCRIPT_DIR / "data" / "residual_modeling_with_incumbent_wr.csv")
    primary = sample.loc[sample["primary_modeling_eligible"]].sort_values(["draft_season", "draft_pick"]).reset_index(drop=True)
    if len(primary) != 248 or int(primary[LABEL].sum()) != 64:
        raise ValueError("主样本快照改变")
    if primary[[WR1_YARDS, GOOD_COUNT, WR1_SHARE]].isna().any().any():
        raise ValueError("入队前竞争特征存在缺失")

    folds = []
    predictions = []
    coefficients = []
    for test_season in experiment.TEST_SEASONS:
        train = primary.loc[primary["draft_season"].lt(test_season)]
        test = primary.loc[primary["draft_season"].eq(test_season)]
        for model, features in SPECS.items():
            estimator = make_estimator(features, "none")
            estimator.fit(train[features], train[LABEL])
            probability = estimator.predict_proba(test[features])[:, 1]
            folds.append({"model": model, "test_season": test_season, **experiment.metrics(test[LABEL], probability)})
            predictions.append(pd.DataFrame({
                "model": model, "draft_season": test_season, "draft_pick": test["draft_pick"].to_numpy(),
                "player_name": test["player_name"].to_numpy(), "actual": test[LABEL].to_numpy(),
                "incumbent_wr1_yards": test[WR1_YARDS].to_numpy(),
                "incumbent_good_wr_count": test[GOOD_COUNT].to_numpy(),
                "incumbent_wr1_target_share": test[WR1_SHARE].to_numpy(), "probability": probability,
            }))
            coefficients.append(pd.DataFrame({
                "model": model, "test_season": test_season, "feature": features,
                "standardized_coefficient": estimator.named_steps["classifier"].coef_[0],
            }))
    folds = pd.DataFrame(folds)
    predictions = pd.concat(predictions, ignore_index=True)
    coefficients = pd.concat(coefficients, ignore_index=True)
    summaries = []
    for model in SPECS:
        selected = predictions.loc[predictions["model"].eq(model)]
        summaries.append({
            "model": model, "oof_players": len(selected), "oof_successes": int(selected["actual"].sum()),
            **experiment.metrics(selected["actual"], selected["probability"]),
        })
    summary = pd.DataFrame(summaries).set_index("model", drop=False)

    previous = pd.read_csv(WORKSPACE / "residual_modeling" / "outputs" / "missing_handling_oof_metrics.csv").set_index("model")
    replication = []
    for new_name, old_name in [("draft_only", "draft_only"), ("height_agility", "height_agility_no_indicators")]:
        for metric in METRICS:
            difference = float(summary.loc[new_name, metric] - previous.loc[old_name, metric])
            replication.append({"model": new_name, "metric": metric, "difference": difference, "passed": abs(difference) < 1e-10})
    replication = pd.DataFrame(replication)
    if not replication["passed"].all():
        raise AssertionError("原模型复现失败")

    eligible = [
        candidate for candidate in CANDIDATES
        if summary.loc[candidate, "average_precision"] > summary.loc["height_agility", "average_precision"]
        and summary.loc[candidate, "roc_auc"] > summary.loc["height_agility", "roc_auc"]
        and summary.loc[candidate, "brier"] < summary.loc["height_agility", "brier"]
    ]
    selected = max(eligible, key=lambda name: summary.loc[name, "average_precision"]) if eligible else None
    selection = {
        "selection_rule": "AP and ROC AUC increase and Brier decreases versus current height_agility model",
        "eligible_candidates": eligible, "selected_candidate": selected,
        "promote_to_final_model": selected is not None,
        "feature_timing": "drafted team's previous regular season; no rookie outcomes used",
        "good_wr_definition": "previous season receiving yards >= 800",
        "selection_caveat": "development rolling evaluation; no untouched independent test remains",
    }
    folds.to_csv(OUTPUT_DIR / "incumbent_wr_fold_metrics.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / "incumbent_wr_oof_predictions.csv", index=False)
    summary.reset_index(drop=True).to_csv(OUTPUT_DIR / "incumbent_wr_oof_metrics.csv", index=False)
    coefficients.to_csv(OUTPUT_DIR / "incumbent_wr_fold_coefficients.csv", index=False)
    replication.to_csv(OUTPUT_DIR / "incumbent_wr_baseline_replication.csv", index=False)
    (OUTPUT_DIR / "incumbent_wr_selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")

    print("入队前外接手竞争增量检验完成")
    print(summary.reset_index(drop=True)[["model", *METRICS]].to_string(index=False))
    print("\n各届 AUC：")
    print(folds.pivot(index="test_season", columns="model", values="roc_auc").round(4).to_string())
    print("\n竞争特征系数：")
    print(coefficients.loc[coefficients["feature"].isin([WR1_YARDS, GOOD_COUNT, WR1_SHARE])].pivot_table(index=["model", "feature"], columns="test_season", values="standardized_coefficient").round(4).to_string())
    print(f"\n选择结果：{json.dumps(selection, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
