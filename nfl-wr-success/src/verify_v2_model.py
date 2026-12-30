"""只读复核 2.0 模型输出、滚动指标和最终模型文件。"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from train_v2_model import LABEL, MODEL_FEATURES, calculate_metrics

script_dir = Path(__file__).resolve().parent
root = (
    script_dir.parents[0] / "reports" / "full_models" / "v2_development"
    if script_dir.name == "src"
    else script_dir / "outputs"
)
merged = pd.read_csv(root / "v2_merged_sample.csv")
primary = pd.read_csv(root / "v2_primary_model_sample.csv")
folds = pd.read_csv(root / "v2_rolling_fold_metrics.csv")
predictions = pd.read_csv(root / "v2_rolling_oof_predictions.csv")
summary = pd.read_csv(root / "v2_rolling_oof_metrics.csv")
differences = pd.read_csv(root / "v2_model_differences.csv")

assert len(list(root.glob("*"))) == 13
assert len(merged) == 287
assert len(primary) == 248
assert int(primary[LABEL].sum()) == 90
assert int((1 - primary[LABEL]).sum()) == 158
assert primary["draft_season"].max() == 2021
assert len(merged.loc[~merged["primary_modeling_eligible"]]) == 39
assert len(folds) == 24
assert len(predictions) == 169 * 4
assert len(summary) == 4
assert set(predictions["test_season"]) == set(range(2016, 2022))
assert (folds["train_last_season"] < folds["test_season"]).all()
assert not predictions["test_season"].isin([2022, 2023]).any()

for row in summary.itertuples(index=False):
    rows = predictions.loc[predictions["model"].eq(row.model)]
    metrics = calculate_metrics(rows["actual"], rows["probability"])
    for metric, value in metrics.items():
        assert np.isclose(value, getattr(row, metric)), (row.model, metric, value, getattr(row, metric))

indexed = summary.set_index("model")
for row in differences.itertuples(index=False):
    baseline = row.comparison.split(" - ")[1]
    assert np.isclose(
        row.delta_roc_auc,
        indexed.loc["draft_age_college_v2", "roc_auc"] - indexed.loc[baseline, "roc_auc"],
    )
    assert np.isclose(
        row.delta_brier,
        indexed.loc["draft_age_college_v2", "brier"] - indexed.loc[baseline, "brier"],
    )

artifacts = joblib.load(root / "v2_final_models.joblib")
assert set(artifacts) == set(MODEL_FEATURES)
for model_name, artifact in artifacts.items():
    assert artifact["training_last_season"] == 2021
    assert artifact["training_players"] == 248
    assert artifact["development_only_no_unseen_test_claim"] is True
    estimator = artifact["estimator"]
    features = artifact["features"]
    probabilities = estimator.predict_proba(primary[features])[:, 1]
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

pivot = folds.pivot(index="test_season", columns="model", values="roc_auc")
print("复核通过：合并、样本、时间边界、预测、汇总指标和最终模型均一致。")
print("\n逐届 ROC AUC：")
print(pivot[["draft_only", "draft_age", "draft_age_college_v2"]].round(3).to_string())
print("\n大学模型只在部分年份领先，2019 年明显下降；不能宣称稳定增量。")
