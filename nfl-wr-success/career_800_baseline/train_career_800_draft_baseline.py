"""训练并保存生涯单季>800码标签下的只看顺位正式基线模型。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE = SCRIPT_DIR.parent
sys.path.insert(0, str(WORKSPACE / "career_800_label"))
sys.path.insert(0, str(WORKSPACE / "model_v2"))

from build_career_800_labels import LABEL, OBSERVED_THROUGH_SEASON  # noqa: E402
from evaluate_career_800_models import load_samples  # noqa: E402
from train_v2_model import make_estimator  # noqa: E402

OUTPUT_DIR = SCRIPT_DIR / "outputs"
OOF_PATH = WORKSPACE / "career_800_label" / "outputs" / "career_800_rolling_oof_metrics.csv"
MODEL_PATH = OUTPUT_DIR / "career_800_draft_baseline.joblib"
FEATURES = ["draft_pick"]
EXAMPLE_PICKS = [1, 10, 32, 64, 100, 150, 200, 262]


def train_and_save() -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _, primary = load_samples()
    estimator = make_estimator("draft_only")
    estimator.fit(primary[FEATURES], primary[LABEL])

    oof_all = pd.read_csv(OOF_PATH)
    oof = oof_all.loc[oof_all["model"].eq("draft_only")].copy()
    if len(oof) != 1:
        raise ValueError("缺少唯一的只看顺位滚动 OOF 指标")
    oof_metrics = oof.iloc[0].to_dict()
    coefficient = float(estimator.named_steps["classifier"].coef_[0][0])
    intercept = float(estimator.named_steps["classifier"].intercept_[0])

    artifact = {
        "estimator": estimator,
        "features": FEATURES,
        "label": LABEL,
        "label_rule": "any NFL season receiving yards strictly greater than 800 through 2025",
        "model_role": "formal_draft_pick_baseline_college_models_remain_experimental",
        "training_first_season": int(primary["draft_season"].min()),
        "training_last_season": int(primary["draft_season"].max()),
        "training_players": len(primary),
        "training_successes": int(primary[LABEL].sum()),
        "training_not_yet_successes": int((1 - primary[LABEL]).sum()),
        "label_observed_through_season": OBSERVED_THROUGH_SEASON,
        "prediction_threshold": 0.5,
        "estimator_description": "median imputation with indicators, standardization, L2 logistic regression C=1.0",
        "development_evaluation": "rolling origin 2016-2021; same 169 OOF players as prior comparison",
        "unseen_test_claim": False,
        "recent_career_caveat": "zero means not yet successful through 2025, not a completed-career failure",
        "college_features_used": False,
    }
    joblib.dump(artifact, MODEL_PATH)

    metadata = {key: value for key, value in artifact.items() if key != "estimator"}
    metadata["standardized_draft_pick_coefficient"] = coefficient
    metadata["intercept"] = intercept
    metadata["rolling_oof_metrics"] = oof_metrics
    (OUTPUT_DIR / "career_800_draft_baseline_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        [
            {
                "feature": "draft_pick",
                "standardized_coefficient": coefficient,
                "odds_ratio_per_one_sd": float(np.exp(coefficient)),
                "interpretation": "negative means later draft picks have lower predicted success probability",
            }
        ]
    ).to_csv(OUTPUT_DIR / "career_800_draft_baseline_coefficient.csv", index=False)
    oof.to_csv(OUTPUT_DIR / "career_800_draft_baseline_oof_metrics.csv", index=False)
    pd.DataFrame(FEATURES, columns=["feature"]).to_csv(
        OUTPUT_DIR / "career_800_draft_baseline_features.csv", index=False
    )

    examples = pd.DataFrame({"draft_pick": EXAMPLE_PICKS})
    examples["predicted_success_800_probability"] = estimator.predict_proba(examples[FEATURES])[:, 1]
    examples.to_csv(OUTPUT_DIR / "career_800_draft_baseline_example_probabilities.csv", index=False)

    reloaded = joblib.load(MODEL_PATH)
    check_estimator = reloaded["estimator"]
    training_probabilities = check_estimator.predict_proba(primary[FEATURES])[:, 1]
    example_probabilities = examples["predicted_success_800_probability"].to_numpy()
    checks = [
        ("artifact_reloads", True),
        ("only_draft_pick_feature", reloaded["features"] == FEATURES),
        ("correct_label", reloaded["label"] == LABEL),
        ("training_snapshot_248_players", len(primary) == 248 and reloaded["training_players"] == 248),
        ("training_snapshot_64_successes", int(primary[LABEL].sum()) == 64 and reloaded["training_successes"] == 64),
        ("probabilities_finite_and_in_range", bool(np.isfinite(training_probabilities).all() and (training_probabilities >= 0).all() and (training_probabilities <= 1).all())),
        ("earlier_pick_higher_probability", coefficient < 0 and bool(np.all(np.diff(example_probabilities) < 0))),
        ("oof_auc_matches", bool(np.isclose(reloaded_metadata_auc(metadata), 0.8094674556213018))),
        ("no_unseen_test_claim", reloaded["unseen_test_claim"] is False),
        ("college_features_excluded", reloaded["college_features_used"] is False),
    ]
    verification = pd.DataFrame(checks, columns=["check", "passed"])
    verification.to_csv(OUTPUT_DIR / "career_800_draft_baseline_verification.csv", index=False)
    if not verification["passed"].all():
        raise AssertionError("保存后模型验证未全部通过")
    return {
        "artifact": reloaded,
        "primary": primary,
        "oof": oof,
        "examples": examples,
        "verification": verification,
        "coefficient": coefficient,
        "intercept": intercept,
    }


def reloaded_metadata_auc(metadata: dict) -> float:
    return float(metadata["rolling_oof_metrics"]["roc_auc"])


def main() -> None:
    result = train_and_save()
    primary = result["primary"]
    print("生涯单季>800码：只看顺位正式基线已训练、保存并重新加载验证")
    print(f"训练：{len(primary)} 人；成功 {primary[LABEL].sum()}；截至 2025 尚未成功 {(1-primary[LABEL]).sum()}")
    print(f"标准化顺位系数：{result['coefficient']:.6f}（负值表示顺位越靠后，预测成功概率越低）")
    print("\n滚动 OOF 指标：")
    print(result["oof"][["model", "roc_auc", "average_precision", "brier", "recall", "f1"]].to_string(index=False))
    print("\n不同顺位的示例概率：")
    print(result["examples"].to_string(index=False))
    print(f"\n{len(result['verification'])} 项保存后验证全部通过")
    print(f"模型文件：{MODEL_PATH}")
    print("注意：这是开发期正式基线，不是全新独立测试；近期球员生涯尚未结束。")


if __name__ == "__main__":
    main()
