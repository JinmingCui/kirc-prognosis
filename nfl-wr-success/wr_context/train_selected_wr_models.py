"""仅保存通过预设滚动增量标准的外接手竞争／战术地位模型。"""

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
import evaluate_incumbent_wr_models as incumbent
import evaluate_rookie_wr_role as role
from prepare_residual_modeling import LABEL


def verify_probabilities(estimator, frame, features, target) -> None:
    probabilities = estimator.predict_proba(frame[features])[:, 1]
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise AssertionError("模型概率异常")


def save_draft_if_selected() -> None:
    selection = json.loads((incumbent.OUTPUT_DIR / "incumbent_wr_selection.json").read_text(encoding="utf-8"))
    selected = selection["selected_candidate"]
    if selected not in incumbent.CANDIDATES:
        print("入队前竞争没有达到整体增量标准；不覆盖选秀时最终模型。")
        return
    sample = pd.read_csv(SCRIPT_DIR / "data" / "residual_modeling_with_incumbent_wr.csv")
    primary = sample.loc[sample["primary_modeling_eligible"]].sort_values(["draft_season", "draft_pick"]).reset_index(drop=True)
    features = incumbent.SPECS[selected]
    estimator = make_estimator(features, "none")
    estimator.fit(primary[features], primary[LABEL])
    verify_probabilities(estimator, primary, features, LABEL)
    output = SCRIPT_DIR / "final_model"
    output.mkdir(parents=True, exist_ok=True)
    artifact = {
        "estimator": estimator, "features": features, "label": LABEL, "model_name": selected,
        "model_role": "development_incumbent_wr_competition_upgrade_candidate",
        "label_rule": "any NFL season receiving yards strictly greater than 800 through 2025",
        "training_players": len(primary), "training_successes": int(primary[LABEL].sum()),
        "training_first_season": 2013, "training_last_season": 2021, "prediction_threshold": 0.5,
        "feature_timing": "drafted team's previous regular season only",
        "good_wr_definition": "previous season receiving yards >= 800",
        "rookie_wr_role_used": False, "unseen_test_claim": False,
        "selection_rule": selection["selection_rule"], "selection_caveat": selection["selection_caveat"],
    }
    path = output / f"career_800_{selected}.joblib"
    joblib.dump(artifact, path)
    reloaded = joblib.load(path)
    verify_probabilities(reloaded["estimator"], primary, features, LABEL)
    assert reloaded["features"] == features and reloaded["rookie_wr_role_used"] is False
    metadata = {key: value for key, value in artifact.items() if key != "estimator"}
    (output / f"career_800_{selected}_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame({"feature": features, "standardized_coefficient": estimator.named_steps["classifier"].coef_[0]}).to_csv(output / f"career_800_{selected}_coefficients.csv", index=False)
    print(f"已保存并重新加载选秀时竞争升级模型：{path}")


def save_dynamic_if_selected() -> None:
    selection = json.loads((role.OUTPUT_DIR / "rookie_wr_role_selection.json").read_text(encoding="utf-8"))
    selected = selection["selected_candidate"]
    if selected is None:
        print("新秀战术地位没有达到整体增量标准；不保存动态升级模型。")
        return
    sample = pd.read_csv(SCRIPT_DIR / "data" / "rookie_wr_role_modeling_sample.csv")
    primary = sample.loc[sample["primary_modeling_eligible"]].sort_values(["draft_season", "draft_pick"]).reset_index(drop=True)
    features = role.SPECS[selected]
    estimator = make_estimator(features, "none")
    estimator.fit(primary[features], primary[role.TARGET])
    verify_probabilities(estimator, primary, features, role.TARGET)
    output = SCRIPT_DIR / "final_model"
    output.mkdir(parents=True, exist_ok=True)
    artifact = {
        "estimator": estimator, "features": features, "label": role.TARGET, "model_name": selected,
        "model_role": "development_rookie_role_dynamic_update_candidate",
        "prediction_time": "end of rookie NFL season",
        "label_rule": "first post-rookie NFL season receiving yards strictly greater than 800 through 2025; rookie successes excluded",
        "training_players": len(primary), "training_successes": int(primary[role.TARGET].sum()),
        "training_first_season": 2013, "training_last_season": 2021, "prediction_threshold": 0.5,
        "target_rank_universe": "WR, TE and RB using season-specific roster positions",
        "unseen_test_claim": False, "selection_rule": selection["selection_rule"],
        "selection_caveat": selection["selection_caveat"],
    }
    path = output / f"career_800_{selected}.joblib"
    joblib.dump(artifact, path)
    reloaded = joblib.load(path)
    verify_probabilities(reloaded["estimator"], primary, features, role.TARGET)
    assert reloaded["features"] == features and len(primary) == 225 and int(primary[role.TARGET].sum()) == 41
    metadata = {key: value for key, value in artifact.items() if key != "estimator"}
    (output / f"career_800_{selected}_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame({"feature": features, "standardized_coefficient": estimator.named_steps["classifier"].coef_[0]}).to_csv(output / f"career_800_{selected}_coefficients.csv", index=False)
    print(f"已保存并重新加载新秀战术地位动态模型：{path}")


def main() -> None:
    save_draft_if_selected()
    save_dynamic_if_selected()


if __name__ == "__main__":
    main()
