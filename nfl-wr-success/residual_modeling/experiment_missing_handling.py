"""检查体测缺失指示的缩放问题，选择稳健且仍超过基线的处理。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import experiment_residual_models as experiment
from prepare_residual_modeling import LABEL

OUTPUT_DIR = experiment.OUTPUT_DIR
HEIGHT = ["draft_pick", "combine_height_inches"]
HEIGHT_AGILITY = ["draft_pick", "combine_height_inches", "agility_cone_plus_shuttle"]
SPECS = {
    "height_no_indicators": (HEIGHT, "none"),
    "height_unscaled_indicators": (HEIGHT, "unscaled"),
    "height_agility_no_indicators": (HEIGHT_AGILITY, "none"),
    "height_agility_unscaled_indicators": (HEIGHT_AGILITY, "unscaled"),
}


def make_estimator(features: list[str], missing_mode: str) -> Pipeline:
    add_indicator = missing_mode == "unscaled"
    steps = [("imputer", SimpleImputer(strategy="median", add_indicator=add_indicator))]
    if add_indicator:
        steps.append(
            (
                "scale_numeric_only",
                ColumnTransformer(
                    [("numeric", StandardScaler(), slice(0, len(features)))],
                    remainder="passthrough",
                ),
            )
        )
    else:
        steps.append(("scaler", StandardScaler()))
    steps.append(
        (
            "classifier",
            LogisticRegression(C=1.0, solver="lbfgs", max_iter=5000, random_state=42),
        )
    )
    return Pipeline(steps)


def main() -> None:
    primary = experiment.load_primary()
    fold_rows = []
    prediction_frames = []
    for test_season in experiment.TEST_SEASONS:
        train = primary.loc[primary["draft_season"].lt(test_season)]
        test = primary.loc[primary["draft_season"].eq(test_season)]
        for model_name, (features, missing_mode) in SPECS.items():
            estimator = make_estimator(features, missing_mode)
            estimator.fit(train[features], train[LABEL])
            probabilities = estimator.predict_proba(test[features])[:, 1]
            fold_rows.append(
                {
                    "model": model_name,
                    "test_season": test_season,
                    **experiment.metrics(test[LABEL], probabilities),
                }
            )
            prediction_frames.append(
                pd.DataFrame(
                    {
                        "model": model_name,
                        "draft_season": test_season,
                        "draft_pick": test["draft_pick"].to_numpy(),
                        "player_name": test["player_name"].to_numpy(),
                        "actual": test[LABEL].to_numpy(),
                        "probability": probabilities,
                    }
                )
            )
    folds = pd.DataFrame(fold_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    baseline = pd.read_csv(OUTPUT_DIR / "height_fixed_oof_predictions.csv").loc[
        lambda frame: frame["model"].eq("draft_only")
    ]
    predictions = pd.concat([baseline, predictions], ignore_index=True)
    summary_rows = []
    for model_name in ["draft_only", *SPECS]:
        selected = predictions.loc[predictions["model"].eq(model_name)]
        summary_rows.append(
            {
                "model": model_name,
                "oof_players": len(selected),
                "oof_successes": int(selected["actual"].sum()),
                **experiment.metrics(selected["actual"], selected["probability"]),
            }
        )
    summary = pd.DataFrame(summary_rows)
    folds.to_csv(OUTPUT_DIR / "missing_handling_fold_metrics.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / "missing_handling_oof_predictions.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "missing_handling_oof_metrics.csv", index=False)
    print("缺失处理稳健性实验完成")
    print(summary[["model", "roc_auc", "average_precision", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "brier"]].to_string(index=False))


if __name__ == "__main__":
    main()
