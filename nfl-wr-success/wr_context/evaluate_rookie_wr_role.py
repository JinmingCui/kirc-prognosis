"""检验新秀实际队内目标地位对之后首次超过 800 码的动态增量。"""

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

OUTPUT_DIR = SCRIPT_DIR / "outputs"
CURRENT = ["draft_pick", "combine_height_inches", "agility_cone_plus_shuttle"]
ROOKIE_WR = "rookie_wr_receiving_yards_log1p"
TARGET_SHARE = "rookie_wr_target_share"
TARGET_RANK = "rookie_wr_target_rank"
TOP2 = "rookie_wr_is_top2_targets"
INCUMBENT_COUNT = "draft_incumbent_good_wr_count_800"
TARGET = "success_800_after_rookie_observed"
BASELINE_FEATURES = CURRENT + [ROOKIE_WR]
SPECS = {
    "dynamic_current_rookie_wr": BASELINE_FEATURES,
    "dynamic_plus_target_share": BASELINE_FEATURES + [TARGET_SHARE],
    "dynamic_plus_target_rank": BASELINE_FEATURES + [TARGET_RANK],
    "dynamic_plus_top2_role": BASELINE_FEATURES + [TOP2],
    "dynamic_plus_share_and_incumbent_competition": BASELINE_FEATURES + [TARGET_SHARE, INCUMBENT_COUNT],
}
METRICS = ["roc_auc", "average_precision", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "brier"]


def main() -> None:
    sample = pd.read_csv(SCRIPT_DIR / "data" / "rookie_wr_role_modeling_sample.csv")
    primary = sample.loc[sample["primary_modeling_eligible"]].sort_values(["draft_season", "draft_pick"]).reset_index(drop=True)
    if len(primary) != 225 or int(primary[TARGET].sum()) != 41:
        raise ValueError(f"动态主样本与 QB 检验不一致：{len(primary)} 人，{primary[TARGET].sum()} 成功")
    folds = []
    predictions = []
    coefficients = []
    for test_season in experiment.TEST_SEASONS:
        train = primary.loc[primary["draft_season"].lt(test_season)]
        test = primary.loc[primary["draft_season"].eq(test_season)]
        for model, features in SPECS.items():
            estimator = make_estimator(features, "none")
            estimator.fit(train[features], train[TARGET])
            probability = estimator.predict_proba(test[features])[:, 1]
            folds.append({"model": model, "test_season": test_season, **experiment.metrics(test[TARGET], probability)})
            predictions.append(pd.DataFrame({
                "model": model, "draft_season": test_season, "draft_pick": test["draft_pick"].to_numpy(),
                "player_name": test["player_name"].to_numpy(), "actual": test[TARGET].to_numpy(),
                "rookie_wr_yards": test["nfl_y1_receiving_yards"].to_numpy(),
                "rookie_target_share": test[TARGET_SHARE].to_numpy(),
                "rookie_target_rank": test[TARGET_RANK].to_numpy(), "probability": probability,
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
    baseline = "dynamic_current_rookie_wr"
    candidates = [name for name in SPECS if name != baseline]
    eligible = [
        candidate for candidate in candidates
        if summary.loc[candidate, "average_precision"] > summary.loc[baseline, "average_precision"]
        and summary.loc[candidate, "roc_auc"] > summary.loc[baseline, "roc_auc"]
        and summary.loc[candidate, "brier"] < summary.loc[baseline, "brier"]
    ]
    selected = max(eligible, key=lambda name: summary.loc[name, "average_precision"]) if eligible else None
    selection = {
        "prediction_time": "end of rookie NFL season",
        "task": "among players not yet over 800 yards as a rookie, predict first later season strictly over 800 through 2025",
        "eligible_candidates": eligible, "selected_candidate": selected,
        "promote_to_dynamic_model": selected is not None,
        "selection_rule": "AP and ROC AUC increase and Brier decreases versus current plus rookie receiving yards",
        "target_rank_universe": "WR, TE and RB on the same team using season-specific roster positions",
        "selection_caveat": "development rolling evaluation; no untouched independent test remains",
    }
    folds.to_csv(OUTPUT_DIR / "rookie_wr_role_fold_metrics.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / "rookie_wr_role_oof_predictions.csv", index=False)
    summary.reset_index(drop=True).to_csv(OUTPUT_DIR / "rookie_wr_role_oof_metrics.csv", index=False)
    coefficients.to_csv(OUTPUT_DIR / "rookie_wr_role_fold_coefficients.csv", index=False)
    (OUTPUT_DIR / "rookie_wr_role_selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")

    print("新秀实际战术地位动态增量检验完成")
    print(summary.reset_index(drop=True)[["model", *METRICS]].to_string(index=False))
    print("\n各届 AUC：")
    print(folds.pivot(index="test_season", columns="model", values="roc_auc").round(4).to_string())
    print("\n战术地位系数：")
    print(coefficients.loc[coefficients["feature"].isin([TARGET_SHARE, TARGET_RANK, TOP2, INCUMBENT_COUNT])].pivot_table(index=["model", "feature"], columns="test_season", values="standardized_coefficient").round(4).to_string())
    print(f"\n选择结果：{json.dumps(selection, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
