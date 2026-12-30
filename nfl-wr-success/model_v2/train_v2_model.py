"""合并 2.0 标签与大学特征，进行时间滚动开发期回测并训练最终候选模型。

重要限制：2019—2023 已在 1.0 分析中使用，本脚本不产生“全新独立测试”结论。
2022、2023 届只保留部分已判定球员，存在随访选择偏差，不进入主训练。
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

WORKSPACE = Path(__file__).resolve().parents[1]
PROCESSED = WORKSPACE / "data" / "processed"
SNAP_PATH = PROCESSED / "v2_snap_labels" / "v2_snap_model_sample.csv"
COLLEGE_PATH = PROCESSED / "v2_college_features" / "v2_college_model_features.csv"
OUTPUT_DIR = (
    WORKSPACE / "reports" / "full_models" / "v2_development"
    if Path(__file__).resolve().parent.name == "src"
    else Path(__file__).resolve().parent / "outputs"
)
KEYS = ["draft_season", "draft_pick"]
LABEL = "success_500_snap_adjusted"
PRIMARY_LAST_SEASON = 2021
ROLLING_TEST_SEASONS = list(range(2016, 2022))
EXPECTED_SNAP = 296
EXPECTED_COLLEGE = 378
EXPECTED_MERGED = 287
EXPECTED_PRIMARY = 248

COLLEGE_FEATURES = [
    "college_last_ypr_strength_adjusted",
    "college_last_td_per_reception_strength_adjusted",
    "college_last_team_yards_share",
    "college_last_team_srs",
    "college_last_conference_srs_mean",
    "college_last_is_fbs",
    "college_last_is_fcs",
    "college_last_is_below_fcs",
    "college_career_ypr_strength_adjusted",
    "college_career_td_per_reception_strength_adjusted",
    "college_career_team_srs_rec_weighted",
    "college_career_conference_srs_rec_weighted",
]
MODEL_FEATURES = {
    "majority": [],
    "draft_only": ["draft_pick"],
    "draft_age": ["draft_pick", "age_at_draft"],
    "draft_age_college_v2": ["draft_pick", "age_at_draft"] + COLLEGE_FEATURES,
}


def load_and_merge() -> pd.DataFrame:
    snap = pd.read_csv(SNAP_PATH)
    college = pd.read_csv(COLLEGE_PATH)
    if len(snap) != EXPECTED_SNAP or len(college) != EXPECTED_COLLEGE:
        raise ValueError("输入人数与定稿快照不一致")
    if snap.duplicated(KEYS).any() or college.duplicated(KEYS).any():
        raise ValueError("输入存在重复选秀年份和顺位")
    if not college["college_features_ready_v2"].all():
        raise ValueError("大学特征输入仍包含未就绪球员")
    if college[COLLEGE_FEATURES].isna().any().any():
        raise ValueError("大学模型特征仍存在缺失")
    if not set(snap[LABEL].unique()).issubset({0, 1}):
        raise ValueError("新标签不是严格的 0／1")

    identity_columns = KEYS + ["player_name", "college", "age_at_draft", "pfr_player_id"]
    label_columns = [
        "success_500_original",
        LABEL,
        "label_status",
        "qualifying_seasons_observed",
        "deferred_seasons",
        "label_changed",
    ]
    college_columns = (
        KEYS
        + ["player_name", "college_last_season", "college_cfbd_team", "college_cfbd_conference", "college_last_division"]
        + COLLEGE_FEATURES
        + ["college_features_ready_v2"]
    )
    merged = snap[identity_columns + label_columns].merge(
        college[college_columns],
        on=KEYS,
        how="inner",
        suffixes=("", "_feature"),
        validate="one_to_one",
    )
    if len(merged) != EXPECTED_MERGED:
        raise ValueError(f"合并人数应为 {EXPECTED_MERGED}，实际为 {len(merged)}")
    if not merged["player_name"].eq(merged["player_name_feature"]).all():
        raise ValueError("合并后球员姓名不一致")
    merged = merged.drop(columns="player_name_feature")
    merged["primary_modeling_eligible"] = merged["draft_season"].le(PRIMARY_LAST_SEASON)
    merged["primary_exclusion_reason"] = np.where(
        merged["primary_modeling_eligible"],
        "",
        "partial_followup_selection_not_used_for_training_or_testing",
    )
    primary = merged.loc[merged["primary_modeling_eligible"]]
    if len(primary) != EXPECTED_PRIMARY:
        raise ValueError(f"主建模样本应为 {EXPECTED_PRIMARY}，实际为 {len(primary)}")
    if primary["age_at_draft"].isna().any():
        raise ValueError("主建模样本年龄存在缺失")
    return merged.sort_values(KEYS).reset_index(drop=True)


def make_estimator(model_name: str) -> Pipeline | DummyClassifier:
    if model_name == "majority":
        return DummyClassifier(strategy="prior")
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    solver="lbfgs",
                    max_iter=5000,
                    random_state=42,
                ),
            ),
        ]
    )


def calculate_metrics(actual: pd.Series | np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    actual_array = np.asarray(actual, dtype=int)
    probability_array = np.asarray(probabilities, dtype=float)
    predicted = (probability_array >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(actual_array, predicted, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(actual_array, probability_array)),
        "average_precision": float(average_precision_score(actual_array, probability_array)),
        "accuracy": float(accuracy_score(actual_array, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual_array, predicted)),
        "precision": float(precision_score(actual_array, predicted, zero_division=0)),
        "recall": float(recall_score(actual_array, predicted, zero_division=0)),
        "f1": float(f1_score(actual_array, predicted, zero_division=0)),
        "brier": float(brier_score_loss(actual_array, probability_array)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def rolling_backtest(primary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []
    for test_season in ROLLING_TEST_SEASONS:
        train = primary.loc[primary["draft_season"].lt(test_season)]
        test = primary.loc[primary["draft_season"].eq(test_season)]
        if train.empty or test.empty:
            raise ValueError(f"{test_season} 年滚动划分为空")
        if train["draft_season"].max() >= test_season:
            raise AssertionError("滚动训练混入未来年份")
        if train[LABEL].nunique() != 2 or test[LABEL].nunique() != 2:
            raise ValueError(f"{test_season} 年训练或测试只有一个类别")
        for model_name, features in MODEL_FEATURES.items():
            estimator = make_estimator(model_name)
            estimator.fit(train[features], train[LABEL])
            probabilities = estimator.predict_proba(test[features])[:, 1]
            metrics = calculate_metrics(test[LABEL], probabilities)
            fold_rows.append(
                {
                    "model": model_name,
                    "test_season": test_season,
                    "train_first_season": int(train["draft_season"].min()),
                    "train_last_season": int(train["draft_season"].max()),
                    "train_players": len(train),
                    "train_successes": int(train[LABEL].sum()),
                    "test_players": len(test),
                    "test_successes": int(test[LABEL].sum()),
                    **metrics,
                }
            )
            prediction_frames.append(
                pd.DataFrame(
                    {
                        "model": model_name,
                        "test_season": test_season,
                        "train_last_season": int(train["draft_season"].max()),
                        "draft_pick": test["draft_pick"].to_numpy(),
                        "player_name": test["player_name"].to_numpy(),
                        "actual": test[LABEL].to_numpy(),
                        "probability": probabilities,
                        "prediction": (probabilities >= 0.5).astype(int),
                    }
                )
            )
    folds = pd.DataFrame(fold_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    summary_rows = []
    for model_name in MODEL_FEATURES:
        rows = predictions.loc[predictions["model"].eq(model_name)]
        summary_rows.append(
            {
                "model": model_name,
                "evaluation": "rolling_origin_2016_2021_development_only",
                "oof_players": len(rows),
                "oof_successes": int(rows["actual"].sum()),
                **calculate_metrics(rows["actual"], rows["probability"]),
            }
        )
    return folds, predictions, pd.DataFrame(summary_rows)


def make_differences(summary: pd.DataFrame) -> pd.DataFrame:
    indexed = summary.set_index("model")
    rows = []
    for baseline in ["draft_only", "draft_age"]:
        row = {"comparison": f"draft_age_college_v2 - {baseline}"}
        for metric in [
            "roc_auc",
            "average_precision",
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
            "brier",
        ]:
            row[f"delta_{metric}"] = (
                indexed.loc["draft_age_college_v2", metric] - indexed.loc[baseline, metric]
            )
        row["brier_improvement_positive_is_better"] = -row["delta_brier"]
        rows.append(row)
    return pd.DataFrame(rows)


def fit_final_models(primary: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    coefficient_rows: list[dict] = []
    artifacts: dict[str, object] = {}
    for model_name, features in MODEL_FEATURES.items():
        estimator = make_estimator(model_name)
        estimator.fit(primary[features], primary[LABEL])
        artifacts[model_name] = {
            "estimator": estimator,
            "features": features,
            "label": LABEL,
            "training_first_season": int(primary["draft_season"].min()),
            "training_last_season": int(primary["draft_season"].max()),
            "training_players": len(primary),
            "training_successes": int(primary[LABEL].sum()),
            "development_only_no_unseen_test_claim": True,
        }
        if model_name == "majority":
            continue
        imputer = estimator.named_steps["imputer"]
        classifier = estimator.named_steps["classifier"]
        transformed_names = imputer.get_feature_names_out(features)
        for feature, coefficient in zip(transformed_names, classifier.coef_[0]):
            coefficient_rows.append(
                {
                    "model": model_name,
                    "feature": feature,
                    "standardized_coefficient": coefficient,
                    "odds_ratio_per_one_sd": float(np.exp(coefficient)),
                }
            )
    return pd.DataFrame(coefficient_rows), artifacts


def make_protocol(merged: pd.DataFrame, primary: pd.DataFrame) -> pd.DataFrame:
    rows = [
        ("label", LABEL),
        ("merged_players", len(merged)),
        ("primary_players", len(primary)),
        ("primary_successes", int(primary[LABEL].sum())),
        ("primary_failures", int((1 - primary[LABEL]).sum())),
        ("primary_seasons", "2013-2021"),
        ("excluded_seasons", "2022-2023 partial follow-up selection; retained but not trained or tested"),
        ("evaluation", "rolling origin test seasons 2016-2021; development backtest only"),
        ("unseen_test", "not available; 2019-2023 were already used in 1.0 analysis"),
        ("estimator", "L2 logistic regression C=1.0; fixed threshold 0.5; majority reference"),
        ("preprocessing", "train-fold median imputation with indicators then standardization"),
        ("leakage_control", "each rolling train season strictly earlier than test season"),
        ("final_fit", "all eligible 2013-2021 primary rows; candidates saved for development use"),
        ("college_totals", "raw career yards receptions TDs excluded"),
        ("manual_feature_values", "Sampson 2005 adjusted_tds=1; Hazel 2011 adjusted_tds=0; user approved"),
        ("model_selection_warning", "no college increment claim without rolling metrics and future unseen validation"),
    ]
    return pd.DataFrame(rows, columns=["rule", "value"])


def plot_summary(summary: pd.DataFrame) -> None:
    ordered = summary.set_index("model").loc[list(MODEL_FEATURES)].reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for axis, metric, title in zip(
        axes,
        ["roc_auc", "average_precision", "brier"],
        ["ROC AUC (higher is better)", "Average precision (higher is better)", "Brier (lower is better)"],
    ):
        axis.bar(ordered["model"], ordered[metric], color=["#9aa0a6", "#4c78a8", "#72b7b2", "#f58518"])
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=25)
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle("2.0 rolling-origin development backtest, 2016-2021")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "v2_rolling_metrics_comparison.png", dpi=180)
    plt.close(fig)


def plot_yearly(folds: pd.DataFrame) -> None:
    fig, axis = plt.subplots(figsize=(9, 5))
    for model_name in MODEL_FEATURES:
        rows = folds.loc[folds["model"].eq(model_name)].sort_values("test_season")
        axis.plot(rows["test_season"], rows["roc_auc"], marker="o", label=model_name)
    axis.set_xticks(ROLLING_TEST_SEASONS)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Held-out draft season")
    axis.set_ylabel("ROC AUC")
    axis.set_title("Year-by-year development backtest")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "v2_yearly_roc_auc.png", dpi=180)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    merged = load_and_merge()
    primary = merged.loc[merged["primary_modeling_eligible"]].copy()
    folds, predictions, summary = rolling_backtest(primary)
    differences = make_differences(summary)
    coefficients, artifacts = fit_final_models(primary)
    protocol = make_protocol(merged, primary)

    merged.to_csv(OUTPUT_DIR / "v2_merged_sample.csv", index=False)
    primary.to_csv(OUTPUT_DIR / "v2_primary_model_sample.csv", index=False)
    folds.to_csv(OUTPUT_DIR / "v2_rolling_fold_metrics.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / "v2_rolling_oof_predictions.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "v2_rolling_oof_metrics.csv", index=False)
    differences.to_csv(OUTPUT_DIR / "v2_model_differences.csv", index=False)
    coefficients.to_csv(OUTPUT_DIR / "v2_final_coefficients.csv", index=False)
    protocol.to_csv(OUTPUT_DIR / "v2_modeling_protocol.csv", index=False)
    pd.DataFrame(
        [{"model": model, "feature": feature} for model, features in MODEL_FEATURES.items() for feature in features]
    ).to_csv(OUTPUT_DIR / "v2_model_feature_list.csv", index=False)
    joblib.dump(artifacts, OUTPUT_DIR / "v2_final_models.joblib")
    metadata = {
        model: {key: value for key, value in artifact.items() if key != "estimator"}
        for model, artifact in artifacts.items()
    }
    (OUTPUT_DIR / "v2_final_model_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_summary(summary)
    plot_yearly(folds)

    print("2.0 合并与时间滚动开发期训练完成；不是全新独立测试")
    print(f"合并：{len(merged)} 人；主训练：{len(primary)} 人")
    print(f"主训练标签：成功 {primary[LABEL].sum()}，未成功 {(1 - primary[LABEL]).sum()}")
    print("\n滚动 OOF 汇总（2016—2021）：")
    print(summary[["model", "oof_players", "roc_auc", "average_precision", "accuracy", "balanced_accuracy", "recall", "f1", "brier"]].to_string(index=False))
    print("\n大学模型相对基础的差值：")
    print(differences.to_string(index=False))
    print(f"\n输出目录：{OUTPUT_DIR}")
    print("最终候选模型仅拟合 2013—2021；2022—2023 未用于训练或测试。")


if __name__ == "__main__":
    main()
