"""800 码标签下的大学／体测残差实验：固定候选与嵌套年份选择。"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from prepare_residual_modeling import (
    COLLEGE_COMPACT,
    COMBINE_COMPACT,
    INTERACTION_FEATURES,
    LABEL,
)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent / "model_v2"))
DATA_PATH = SCRIPT_DIR / "data" / "residual_modeling_sample.csv"
OUTPUT_DIR = SCRIPT_DIR / "outputs"
TEST_SEASONS = list(range(2016, 2022))
COMBINE_CORE = [feature for feature in COMBINE_COMPACT if feature != "agility_cone_plus_shuttle"]
BASE = ["draft_pick", "age_at_draft"]


class DraftResidualTransformer(BaseEstimator, TransformerMixin):
    """把额外特征转换为相对同 log(顺位) 线性预期的残差，只在训练折拟合。"""

    def __init__(self, residual_features=None):
        self.residual_features = residual_features

    def fit(self, X: pd.DataFrame, y=None):
        self.residual_features_ = list(self.residual_features or [])
        self.base_features_ = [column for column in X.columns if column not in self.residual_features_]
        self.log_pick_ = np.log(pd.to_numeric(X["draft_pick"], errors="raise").to_numpy(dtype=float))
        self.regressions_ = {}
        self.fallbacks_ = {}
        for feature in self.residual_features_:
            values = pd.to_numeric(X[feature], errors="raise").to_numpy(dtype=float)
            mask = np.isfinite(values)
            self.fallbacks_[feature] = float(np.nanmedian(values)) if mask.any() else 0.0
            if mask.sum() >= 2 and np.nanstd(values[mask]) > 0:
                regression = LinearRegression()
                regression.fit(self.log_pick_[mask].reshape(-1, 1), values[mask])
                self.regressions_[feature] = regression
            else:
                self.regressions_[feature] = None
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        log_pick = np.log(pd.to_numeric(X["draft_pick"], errors="raise").to_numpy(dtype=float))
        output = X[self.base_features_].copy().reset_index(drop=True)
        for feature in self.residual_features_:
            values = pd.to_numeric(X[feature], errors="raise").to_numpy(dtype=float)
            regression = self.regressions_[feature]
            expected = (
                regression.predict(log_pick.reshape(-1, 1))
                if regression is not None
                else np.full(len(X), self.fallbacks_[feature])
            )
            output[f"{feature}_draft_residual"] = values - expected
        return output

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        names = self.base_features_ + [f"{feature}_draft_residual" for feature in self.residual_features_]
        return np.asarray(names, dtype=object)


def spec(features: list[str], kind: str = "logistic", residual: bool = False, c: float = 1.0, balanced: bool = False) -> dict:
    return {"features": features, "kind": kind, "residual": residual, "c": c, "balanced": balanced}


MODEL_SPECS = {
    "draft_only": spec(["draft_pick"]),
    "draft_age": spec(BASE),
    "combine_core": spec(BASE + COMBINE_CORE),
    "combine_core_residual": spec(BASE + COMBINE_CORE, residual=True),
    "combine_full": spec(BASE + COMBINE_COMPACT),
    "combine_full_residual": spec(BASE + COMBINE_COMPACT, residual=True),
    "college_compact": spec(BASE + COLLEGE_COMPACT),
    "college_compact_residual": spec(BASE + COLLEGE_COMPACT, residual=True),
    "all_core": spec(BASE + COMBINE_CORE + COLLEGE_COMPACT),
    "all_core_residual": spec(BASE + COMBINE_CORE + COLLEGE_COMPACT, residual=True),
    "all_core_residual_c01": spec(BASE + COMBINE_CORE + COLLEGE_COMPACT, residual=True, c=0.1),
    "all_core_residual_balanced": spec(BASE + COMBINE_CORE + COLLEGE_COMPACT, residual=True, balanced=True),
    "all_full": spec(BASE + COMBINE_COMPACT + COLLEGE_COMPACT + INTERACTION_FEATURES),
    "all_full_residual": spec(BASE + COMBINE_COMPACT + COLLEGE_COMPACT + INTERACTION_FEATURES, residual=True),
    "all_core_extra_trees": spec(BASE + COMBINE_CORE + COLLEGE_COMPACT, kind="extra_trees"),
    "all_core_residual_extra_trees": spec(BASE + COMBINE_CORE + COLLEGE_COMPACT, kind="extra_trees", residual=True),
    "all_core_histgb": spec(BASE + COMBINE_CORE + COLLEGE_COMPACT, kind="histgb"),
    "all_core_residual_histgb": spec(BASE + COMBINE_CORE + COLLEGE_COMPACT, kind="histgb", residual=True),
}


def make_estimator(model_name: str) -> tuple[Pipeline, list[str]]:
    config = MODEL_SPECS[model_name]
    features = config["features"]
    extra_features = [feature for feature in features if feature not in BASE]
    steps = []
    if config["residual"]:
        steps.append(("draft_residual", DraftResidualTransformer(extra_features)))
    steps.append(("imputer", SimpleImputer(strategy="median", add_indicator=True)))
    if config["kind"] == "logistic":
        steps.append(("scaler", StandardScaler()))
        steps.append(
            (
                "classifier",
                LogisticRegression(
                    C=config["c"],
                    solver="lbfgs",
                    max_iter=5000,
                    random_state=42,
                    class_weight="balanced" if config["balanced"] else None,
                ),
            )
        )
    elif config["kind"] == "extra_trees":
        steps.append(
            (
                "classifier",
                ExtraTreesClassifier(
                    n_estimators=200,
                    min_samples_leaf=5,
                    max_features=0.7,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=1,
                ),
            )
        )
    elif config["kind"] == "histgb":
        steps.append(
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_iter=150,
                    learning_rate=0.04,
                    max_leaf_nodes=7,
                    min_samples_leaf=20,
                    l2_regularization=5.0,
                    random_state=42,
                ),
            )
        )
    else:
        raise ValueError(config["kind"])
    return Pipeline(steps), features


def fit_predict(model_name: str, train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, Pipeline]:
    estimator, features = make_estimator(model_name)
    estimator.fit(train[features], train[LABEL])
    probabilities = estimator.predict_proba(test[features])[:, 1]
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError(f"{model_name} 概率异常")
    return probabilities, estimator


def metrics(actual: pd.Series, probabilities: np.ndarray) -> dict[str, float]:
    from train_v2_model import calculate_metrics

    return calculate_metrics(actual, probabilities)


def load_primary() -> pd.DataFrame:
    sample = pd.read_csv(DATA_PATH)
    primary = sample.loc[sample["primary_modeling_eligible"]].copy()
    if len(primary) != 248 or int(primary[LABEL].sum()) != 64:
        raise ValueError("主样本与定稿快照不一致")
    return primary.sort_values(["draft_season", "draft_pick"]).reset_index(drop=True)


def fixed_rolling(primary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_rows = []
    prediction_frames = []
    for test_season in TEST_SEASONS:
        train = primary.loc[primary["draft_season"].lt(test_season)]
        test = primary.loc[primary["draft_season"].eq(test_season)]
        if train["draft_season"].max() >= test_season:
            raise AssertionError("外层滚动混入未来年份")
        for model_name in MODEL_SPECS:
            probabilities, _ = fit_predict(model_name, train, test)
            fold_rows.append(
                {
                    "model": model_name,
                    "test_season": test_season,
                    "train_last_season": test_season - 1,
                    "train_players": len(train),
                    "test_players": len(test),
                    "test_successes": int(test[LABEL].sum()),
                    **metrics(test[LABEL], probabilities),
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
    summaries = []
    for model_name in MODEL_SPECS:
        selected = predictions.loc[predictions["model"].eq(model_name)]
        summaries.append(
            {
                "model": model_name,
                "oof_players": len(selected),
                "oof_successes": int(selected["actual"].sum()),
                **metrics(selected["actual"], selected["probability"]),
            }
        )
    return folds, predictions, pd.DataFrame(summaries)


def inner_loyo_predictions(model_name: str, train: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for validation_season in sorted(train["draft_season"].unique()):
        inner_train = train.loc[train["draft_season"].ne(validation_season)]
        validation = train.loc[train["draft_season"].eq(validation_season)]
        if inner_train[LABEL].nunique() != 2 or validation[LABEL].nunique() != 2:
            continue
        probabilities, _ = fit_predict(model_name, inner_train, validation)
        frames.append(
            pd.DataFrame(
                {
                    "draft_season": validation_season,
                    "actual": validation[LABEL].to_numpy(),
                    "probability": probabilities,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def nested_rolling(primary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prediction_frames = []
    selection_rows = []
    inner_summary_rows = []
    for test_season in TEST_SEASONS:
        train = primary.loc[primary["draft_season"].lt(test_season)]
        test = primary.loc[primary["draft_season"].eq(test_season)]
        candidate_metrics = {}
        for model_name in MODEL_SPECS:
            inner = inner_loyo_predictions(model_name, train)
            inner_metrics = metrics(inner["actual"], inner["probability"])
            candidate_metrics[model_name] = inner_metrics
            inner_summary_rows.append(
                {
                    "outer_test_season": test_season,
                    "model": model_name,
                    **inner_metrics,
                }
            )
        selected_models = {
            "nested_auc": max(MODEL_SPECS, key=lambda name: candidate_metrics[name]["roc_auc"]),
            "nested_ap": max(MODEL_SPECS, key=lambda name: candidate_metrics[name]["average_precision"]),
        }
        for selection_method, model_name in selected_models.items():
            probabilities, _ = fit_predict(model_name, train, test)
            selection_rows.append(
                {
                    "outer_test_season": test_season,
                    "selection_method": selection_method,
                    "selected_model": model_name,
                    "inner_roc_auc": candidate_metrics[model_name]["roc_auc"],
                    "inner_average_precision": candidate_metrics[model_name]["average_precision"],
                }
            )
            prediction_frames.append(
                pd.DataFrame(
                    {
                        "model": selection_method,
                        "selected_model": model_name,
                        "draft_season": test_season,
                        "draft_pick": test["draft_pick"].to_numpy(),
                        "player_name": test["player_name"].to_numpy(),
                        "actual": test[LABEL].to_numpy(),
                        "probability": probabilities,
                    }
                )
            )
    predictions = pd.concat(prediction_frames, ignore_index=True)
    summaries = []
    for model_name in ["nested_auc", "nested_ap"]:
        selected = predictions.loc[predictions["model"].eq(model_name)]
        summaries.append(
            {
                "model": model_name,
                "oof_players": len(selected),
                "oof_successes": int(selected["actual"].sum()),
                **metrics(selected["actual"], selected["probability"]),
            }
        )
    return predictions, pd.DataFrame(summaries), pd.DataFrame(selection_rows), pd.DataFrame(inner_summary_rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    primary = load_primary()
    folds, predictions, summary = fixed_rolling(primary)
    nested_predictions, nested_summary, selections, inner_summary = nested_rolling(primary)
    folds.to_csv(OUTPUT_DIR / "residual_fixed_fold_metrics.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / "residual_fixed_oof_predictions.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "residual_fixed_oof_metrics.csv", index=False)
    nested_predictions.to_csv(OUTPUT_DIR / "residual_nested_oof_predictions.csv", index=False)
    nested_summary.to_csv(OUTPUT_DIR / "residual_nested_oof_metrics.csv", index=False)
    selections.to_csv(OUTPUT_DIR / "residual_nested_selections.csv", index=False)
    inner_summary.to_csv(OUTPUT_DIR / "residual_nested_inner_metrics.csv", index=False)
    combined = pd.concat([summary, nested_summary], ignore_index=True)
    combined.to_csv(OUTPUT_DIR / "residual_all_oof_metrics.csv", index=False)
    print("大学／体测残差实验完成；固定候选与嵌套年份选择均已运行")
    print("\n固定候选滚动 OOF（按 AUC 排序）：")
    print(summary.sort_values("roc_auc", ascending=False)[["model", "roc_auc", "average_precision", "brier", "recall", "f1"]].to_string(index=False))
    print("\n嵌套年份选择 OOF：")
    print(nested_summary[["model", "roc_auc", "average_precision", "brier", "recall", "f1"]].to_string(index=False))
    print("\n嵌套选择记录：")
    print(selections.to_string(index=False))
    print(f"\n输出目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
