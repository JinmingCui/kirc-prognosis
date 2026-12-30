"""仅当滚动检验达到预设增量标准时，训练并保存 QB 升级模型。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE = SCRIPT_DIR.parent
sys.path.insert(0, str(WORKSPACE / "residual_modeling"))
from experiment_missing_handling import make_estimator
from prepare_residual_modeling import LABEL
from evaluate_draft_qb_models import DATA_PATH, METRICS, SPECS, UPGRADE_CANDIDATES

OUTPUT_DIR = SCRIPT_DIR / "final_model"


def main() -> None:
    selection = json.loads((SCRIPT_DIR / "outputs" / "selection.json").read_text(encoding="utf-8"))
    selected = selection["selected_candidate"]
    if selected not in UPGRADE_CANDIDATES:
        print("没有达到预设增量标准的 QB 候选；不覆盖现有最终模型。")
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(DATA_PATH)
    primary = sample.loc[sample["primary_modeling_eligible"]].sort_values(["draft_season", "draft_pick"]).reset_index(drop=True)
    features = SPECS[selected]
    estimator = make_estimator(features, "none")
    estimator.fit(primary[features], primary[LABEL])
    probabilities = estimator.predict_proba(primary[features])[:, 1]
    coefficients = pd.DataFrame({
        "feature": features,
        "standardized_coefficient": estimator.named_steps["classifier"].coef_[0],
        "odds_ratio_per_one_sd": np.exp(estimator.named_steps["classifier"].coef_[0]),
    })
    metrics = pd.read_csv(SCRIPT_DIR / "outputs" / "draft_qb_oof_metrics.csv").set_index("model")
    artifact = {
        "estimator": estimator,
        "features": features,
        "label": LABEL,
        "label_rule": "any NFL season receiving yards strictly greater than 800 through 2025",
        "model_name": selected,
        "model_role": "development_qb_upgrade_candidate_over_draft_height_agility",
        "training_first_season": int(primary["draft_season"].min()),
        "training_last_season": int(primary["draft_season"].max()),
        "training_players": len(primary),
        "training_successes": int(primary[LABEL].sum()),
        "prediction_threshold": 0.5,
        "estimator_description": "train-fold median imputation without missing indicators, standardization, L2 logistic regression C=1.0",
        "qb_feature_timing": "drafted team's regular season immediately before the draft; no post-draft QB information",
        "qb_strength_definition": "nflverse QB passing EPA / (pass attempts + sacks suffered), subtracting that season's league QB EPA per dropback",
        "rookie_actual_qb_context_used": False,
        "rolling_oof_metrics": metrics.loc[selected].to_dict(),
        "height_agility_rolling_oof_metrics": metrics.loc["height_agility"].to_dict(),
        "selection_rule": selection["selection_rule"],
        "selection_caveat": selection["selection_caveat"],
        "recent_career_caveat": "zero means not yet successful through 2025, not completed-career failure",
        "unseen_test_claim": False,
    }
    model_path = OUTPUT_DIR / f"career_800_{selected}.joblib"
    joblib.dump(artifact, model_path)
    metadata = {key: value for key, value in artifact.items() if key != "estimator"}
    (OUTPUT_DIR / f"career_800_{selected}_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    coefficients.to_csv(OUTPUT_DIR / f"career_800_{selected}_coefficients.csv", index=False)
    comparison = metrics.loc[["draft_only", "height_agility", selected]].reset_index()
    comparison.to_csv(OUTPUT_DIR / f"career_800_{selected}_metrics.csv", index=False)

    reloaded = joblib.load(model_path)
    reloaded_probabilities = reloaded["estimator"].predict_proba(primary[features])[:, 1]
    checks = pd.DataFrame([
        ("artifact_reloads", True),
        ("features_match", reloaded["features"] == features),
        ("exact_training_snapshot", len(primary) == 248 and reloaded["training_players"] == 248),
        ("exact_success_snapshot", int(primary[LABEL].sum()) == 64 and reloaded["training_successes"] == 64),
        ("probabilities_finite_in_range", bool(np.isfinite(reloaded_probabilities).all() and (reloaded_probabilities >= 0).all() and (reloaded_probabilities <= 1).all())),
        ("probabilities_reproduce", bool(np.allclose(probabilities, reloaded_probabilities))),
        ("no_rookie_qb_leakage", reloaded["rookie_actual_qb_context_used"] is False),
        ("no_unseen_test_claim", reloaded["unseen_test_claim"] is False),
        ("selection_caveat_retained", "no untouched independent test" in reloaded["selection_caveat"]),
    ], columns=["check", "passed"])
    checks.to_csv(OUTPUT_DIR / f"career_800_{selected}_verification.csv", index=False)
    if not checks["passed"].all():
        raise AssertionError("QB 模型保存后验证未全部通过")
    print(f"QB 升级模型已保存并验证：{selected}")
    print(comparison[["model", *METRICS]].to_string(index=False))
    print("\n最终系数：")
    print(coefficients.to_string(index=False))
    print(f"\n{len(checks)} 项验证通过；模型文件：{model_path}")


if __name__ == "__main__":
    main()
