"""新秀赛季结束后的动态预测：用真实 QB 环境预测之后首次单季超过 800 码。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE = SCRIPT_DIR.parent
sys.path.insert(0, str(WORKSPACE / "residual_modeling"))
import experiment_residual_models as experiment
from experiment_missing_handling import make_estimator

OUTPUT_DIR = SCRIPT_DIR / "outputs"
KEYS = ["draft_season", "draft_pick"]
CURRENT = ["draft_pick", "combine_height_inches", "agility_cone_plus_shuttle"]
ROOKIE_WR = "rookie_wr_receiving_yards_log1p"
TEAM_QB = "rookie_qb_team_epa_per_dropback_era_adjusted"
PRIMARY_QB = "rookie_qb_primary_epa_per_dropback_era_adjusted"
TARGET = "success_800_after_rookie_observed"
SPECS = {
    "dynamic_draft_only": ["draft_pick"],
    "dynamic_draft_rookie_wr": ["draft_pick", ROOKIE_WR],
    "dynamic_draft_rookie_wr_team_qb": ["draft_pick", ROOKIE_WR, TEAM_QB],
    "dynamic_current_rookie_wr": CURRENT + [ROOKIE_WR],
    "dynamic_current_rookie_wr_team_qb": CURRENT + [ROOKIE_WR, TEAM_QB],
    "dynamic_current_rookie_wr_primary_qb": CURRENT + [ROOKIE_WR, PRIMARY_QB],
}
METRICS = ["roc_auc", "average_precision", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "brier"]


def prepare_dynamic_sample() -> pd.DataFrame:
    residual = pd.read_csv(SCRIPT_DIR / "data" / "residual_modeling_with_draft_qb.csv")
    rookie = pd.read_csv(WORKSPACE / "data" / "processed" / "full_college_model_sample.csv")
    labels = pd.read_csv(WORKSPACE / "data" / "processed" / "career_800_labels" / "career_800_model_sample.csv")
    audit = pd.read_csv(SCRIPT_DIR / "data" / "processed" / "rookie_qb_context_audit_only.csv")
    columns = KEYS + ["nfl_y1_season", "nfl_y1_games", "nfl_y1_receiving_yards", "nfl_y1_status"]
    merged = residual.merge(rookie[columns], on=KEYS, how="left", validate="one_to_one")
    merged = merged.merge(labels[KEYS + ["success_800_season"]], on=KEYS, how="left", validate="one_to_one")
    merged = merged.merge(audit[KEYS + [TEAM_QB, PRIMARY_QB, "rookie_qb_primary_player_name"]], on=KEYS, how="left", validate="one_to_one")
    if len(merged) != len(residual) or merged["success_800_ever_observed"].isna().any():
        raise ValueError("动态样本合并异常")
    merged["dynamic_context_season"] = merged["nfl_y1_season"].fillna(merged["draft_season"])
    rookie_success = merged["success_800_season"].notna() & merged["success_800_season"].le(merged["dynamic_context_season"])
    dynamic = merged.loc[~rookie_success].copy()
    dynamic[TARGET] = (
        dynamic["success_800_season"].notna() & dynamic["success_800_season"].gt(dynamic["dynamic_context_season"])
    ).astype(int)
    dynamic["nfl_y1_games"] = dynamic["nfl_y1_games"].fillna(0)
    dynamic["nfl_y1_receiving_yards"] = dynamic["nfl_y1_receiving_yards"].fillna(0)
    if dynamic["nfl_y1_receiving_yards"].lt(0).any():
        raise ValueError("新秀接球码数为负")
    dynamic[ROOKIE_WR] = np.log1p(dynamic["nfl_y1_receiving_yards"])
    return dynamic


def main() -> None:
    dynamic = prepare_dynamic_sample()
    primary = dynamic.loc[dynamic["primary_modeling_eligible"]].sort_values(KEYS).reset_index(drop=True)
    if primary[TARGET].nunique() != 2 or len(primary) < 150:
        raise ValueError(f"动态主样本异常：{len(primary)} 人，{primary[TARGET].sum()} 个后续成功")
    dynamic.to_csv(SCRIPT_DIR / "data" / "rookie_dynamic_modeling_sample.csv", index=False)

    fold_rows = []
    prediction_frames = []
    coefficient_frames = []
    for test_season in experiment.TEST_SEASONS:
        train = primary.loc[primary["draft_season"].lt(test_season)]
        test = primary.loc[primary["draft_season"].eq(test_season)]
        for model, features in SPECS.items():
            estimator = make_estimator(features, "none")
            estimator.fit(train[features], train[TARGET])
            probabilities = estimator.predict_proba(test[features])[:, 1]
            fold_rows.append({"model": model, "test_season": test_season, **experiment.metrics(test[TARGET], probabilities)})
            prediction_frames.append(pd.DataFrame({
                "model": model, "draft_season": test_season, "draft_pick": test["draft_pick"].to_numpy(),
                "player_name": test["player_name"].to_numpy(), "actual": test[TARGET].to_numpy(),
                "rookie_wr_yards": test["nfl_y1_receiving_yards"].to_numpy(),
                "rookie_team_qb": test[TEAM_QB].to_numpy(), "probability": probabilities,
            }))
            coefficients = estimator.named_steps["classifier"].coef_[0]
            coefficient_frames.append(pd.DataFrame({
                "model": model, "test_season": test_season, "feature": features, "standardized_coefficient": coefficients,
            }))
    folds = pd.DataFrame(fold_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    coefficients = pd.concat(coefficient_frames, ignore_index=True)
    summaries = []
    for model in SPECS:
        selected = predictions.loc[predictions["model"].eq(model)]
        summaries.append({
            "model": model, "oof_players": len(selected), "oof_successes": int(selected["actual"].sum()),
            **experiment.metrics(selected["actual"], selected["probability"]),
        })
    summary = pd.DataFrame(summaries).set_index("model", drop=False)
    baseline = "dynamic_current_rookie_wr"
    candidates = ["dynamic_current_rookie_wr_team_qb", "dynamic_current_rookie_wr_primary_qb"]
    eligible = [
        candidate for candidate in candidates
        if summary.loc[candidate, "average_precision"] > summary.loc[baseline, "average_precision"]
        and summary.loc[candidate, "roc_auc"] > summary.loc[baseline, "roc_auc"]
        and summary.loc[candidate, "brier"] < summary.loc[baseline, "brier"]
    ]
    selected = max(eligible, key=lambda model: summary.loc[model, "average_precision"]) if eligible else None
    selection = {
        "prediction_time": "end of rookie NFL season",
        "task": "among players not yet over 800 receiving yards in rookie season, predict first later season strictly over 800 through 2025",
        "baseline": baseline,
        "eligible_candidates": eligible,
        "selected_candidate": selected,
        "promote_to_dynamic_model": selected is not None,
        "selection_rule": "AP and ROC AUC increase and Brier decreases versus the same model without QB",
        "not_comparable_to_draft_only_oof": True,
        "selection_caveat": "development rolling evaluation; no untouched independent test remains",
    }
    folds.to_csv(OUTPUT_DIR / "rookie_dynamic_fold_metrics.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / "rookie_dynamic_oof_predictions.csv", index=False)
    summary.reset_index(drop=True).to_csv(OUTPUT_DIR / "rookie_dynamic_oof_metrics.csv", index=False)
    coefficients.to_csv(OUTPUT_DIR / "rookie_dynamic_fold_coefficients.csv", index=False)
    (OUTPUT_DIR / "rookie_dynamic_selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")

    print("新秀赛季结束后的动态 QB 检验完成")
    print(f"动态主样本：{len(primary)} 人；之后首次超过 800 码：{int(primary[TARGET].sum())} 人")
    print("\n滚动 OOF（注意：任务与选秀时模型不同，不能横向混报）：")
    print(summary.reset_index(drop=True)[["model", *METRICS]].to_string(index=False))
    print("\n各届 AUC：")
    print(folds.pivot(index="test_season", columns="model", values="roc_auc").round(4).to_string())
    print("\n真实新秀 QB 系数：")
    print(coefficients.loc[coefficients["feature"].isin([TEAM_QB, PRIMARY_QB])].pivot_table(index=["model", "feature"], columns="test_season", values="standardized_coefficient").round(4).to_string())
    print(f"\n选择结果：{json.dumps(selection, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
