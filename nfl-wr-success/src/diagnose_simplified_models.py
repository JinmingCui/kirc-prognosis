"""用精简特征和三届留一届验证诊断模型稳定性。

运行方式：在 PyCharm 中右键本文件，选择 Run 'diagnose_simplified_models'。
输入：data/processed/trial_college_model_sample.csv
输出目录：reports/model_diagnostics/

模型：
1. majority：多数类基准。
2. draft_only：只看选秀顺位。
3. draft_college_core：顺位＋3 项大学核心指标。
4. draft_college_combine_core：再加入 5 项缺失较少的 Combine 指标。

精简原则：
- 大学保留生涯接球码数、生涯接球达阵、最后赛季球队接球码占比。
- Combine 保留身高、体重、40 码、纵跳、立定跳远。
- 去掉高度重叠的其他大学产量指标，以及缺失最多的卧推、三锥和短折返。
- 所有模型仍固定逻辑回归 C=1.0，不在测试届上选择参数。

验证方法：
- 每次留下一个选秀届，另外两届训练，三届各留一次。
- 这是“留一届交叉验证”，用于检查结果是否依赖某一个年份。
- 2010、2015 折的训练会包含较晚年份，因此不能解释为真实的时间外推。
- 2020 届此前已经查看过，本轮全部结果属于诊断，不是新的独立最终证明。

重点案例：此前三个模型都漏掉的 5 名晚轮成功球员。
"""

from __future__ import annotations

import re
from pathlib import Path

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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "trial_college_model_sample.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "reports" / "model_diagnostics"
TRIAL_SEASONS = [2010, 2015, 2020]

COLLEGE_CORE = [
    "college_career_receiving_yards",
    "college_career_receiving_tds",
    "college_last_team_yards_share",
]
COMBINE_CORE = [
    "combine_height_inches",
    "combine_weight",
    "forty_yard_dash",
    "vertical_jump",
    "broad_jump",
]
MODEL_FEATURES = {
    "majority": [],
    "draft_only": ["draft_pick"],
    "draft_college_core": ["draft_pick"] + COLLEGE_CORE,
    "draft_college_combine_core": ["draft_pick"] + COLLEGE_CORE + COMBINE_CORE,
}
DISPLAY_NAMES = {
    "majority": "Majority",
    "draft_only": "Draft only",
    "draft_college_core": "Draft + college core",
    "draft_college_combine_core": "Draft + college + Combine core",
}
COLORS = {
    "majority": "#7F7F7F",
    "draft_only": "#4C78A8",
    "draft_college_core": "#59A14F",
    "draft_college_combine_core": "#E15759",
}
LATE_SUCCESS_IDS = ["DaviGa01", "MoonDa00", "OsboKJ00", "PeopDo00", "WatkQu00"]


def height_to_inches(value: object) -> float:
    """把 Combine 的 6-2 身高格式转换成 68 英寸。"""
    if value is None or pd.isna(value):
        return float("nan")
    match = re.fullmatch(r"\s*(\d+)-(\d+)\s*", str(value))
    if not match:
        return float("nan")
    feet, inches = (int(part) for part in match.groups())
    return float(feet * 12 + inches) if inches < 12 else float("nan")


def read_sample() -> pd.DataFrame:
    """读取并检查 87 人样本，转换身高和数值字段。"""
    sample = pd.read_csv(INPUT_PATH, low_memory=False)
    all_features = sorted(
        {feature for features in MODEL_FEATURES.values() for feature in features}
    )
    required = {
        "draft_season",
        "draft_pick",
        "player_name",
        "pfr_player_id",
        "success_500",
        "combine_height",
        *all_features,
    } - {"combine_height_inches"}
    missing = sorted(required - set(sample.columns))
    if missing:
        raise ValueError(f"输入样本缺少字段：{missing}")
    if sample.empty or sample.duplicated(["draft_season", "draft_pick"]).any():
        raise ValueError("输入样本为空，或存在重复的选秀年份和顺位")
    if set(sample["draft_season"].unique()) != set(TRIAL_SEASONS):
        raise ValueError("输入样本必须恰好包含 2010、2015、2020 三届")

    sample["success_500"] = pd.to_numeric(
        sample["success_500"], errors="raise"
    ).astype(int)
    if not sample["success_500"].isin([0, 1]).all():
        raise ValueError("success_500 只能取 0 或 1")
    sample["combine_height_inches"] = sample["combine_height"].map(height_to_inches)
    for feature in all_features:
        sample[feature] = pd.to_numeric(sample[feature], errors="coerce")
    return sample.sort_values(["draft_season", "draft_pick"]).reset_index(drop=True)


def make_estimator(model_name: str) -> Pipeline | DummyClassifier:
    """所有非基准模型使用相同的补值、标准化和 L2 逻辑回归。"""
    if model_name == "majority":
        return DummyClassifier(strategy="prior")
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    solver="liblinear",
                    penalty="l2",
                    max_iter=5000,
                    random_state=42,
                ),
            ),
        ]
    )


def model_input(frame: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """选择当前模型的输入列，多数类基准只需要一列占位数据。"""
    if model_name == "majority":
        return frame[["draft_pick"]]
    return frame[MODEL_FEATURES[model_name]]


def calculate_metrics(actual: np.ndarray, probabilities: np.ndarray) -> dict:
    """同时评估概率排序、0.5 阈值分类和概率误差。"""
    predicted = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(actual, probabilities),
        "average_precision": average_precision_score(actual, probabilities),
        "accuracy": accuracy_score(actual, predicted),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "brier_score": brier_score_loss(actual, probabilities),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def run_leave_one_class_out(
    sample: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """执行三届留一届验证，并保存每折系数以检查方向稳定性。"""
    fold_rows = []
    prediction_frames = []
    coefficient_rows = []

    for holdout in TRIAL_SEASONS:
        train = sample.loc[sample["draft_season"].ne(holdout)].copy()
        test = sample.loc[sample["draft_season"].eq(holdout)].copy()
        train_seasons = ";".join(str(year) for year in TRIAL_SEASONS if year != holdout)
        if train["success_500"].nunique() != 2 or test["success_500"].nunique() != 2:
            raise ValueError(f"{holdout} 折的训练集或测试集缺少某一类别")

        fold_predictions = test[
            ["draft_season", "draft_pick", "player_name", "pfr_player_id", "success_500"]
            + COLLEGE_CORE
            + COMBINE_CORE
        ].copy()
        fold_predictions["train_seasons"] = train_seasons

        for model_name in MODEL_FEATURES:
            model = make_estimator(model_name)
            model.fit(model_input(train, model_name), train["success_500"])
            probabilities = model.predict_proba(model_input(test, model_name))[:, 1]
            actual = test["success_500"].to_numpy()
            metrics = calculate_metrics(actual, probabilities)
            fold_rows.append(
                {
                    "holdout_season": holdout,
                    "train_seasons": train_seasons,
                    "model": model_name,
                    "train_players": len(train),
                    "test_players": len(test),
                    **metrics,
                }
            )
            fold_predictions[f"{model_name}_probability"] = probabilities
            fold_predictions[f"{model_name}_prediction"] = (probabilities >= 0.5).astype(int)

            if model_name != "majority":
                features = MODEL_FEATURES[model_name]
                transformed_names = model.named_steps["imputer"].get_feature_names_out(features)
                coefficients = model.named_steps["classifier"].coef_[0]
                for feature, coefficient in zip(transformed_names, coefficients):
                    coefficient_rows.append(
                        {
                            "holdout_season": holdout,
                            "model": model_name,
                            "feature": feature,
                            "coefficient_standardized": coefficient,
                        }
                    )
        prediction_frames.append(fold_predictions)

    fold_metrics = pd.DataFrame(fold_rows)
    oof_predictions = pd.concat(prediction_frames, ignore_index=True)
    oof_predictions = oof_predictions.sort_values(["draft_season", "draft_pick"])
    coefficients = pd.DataFrame(coefficient_rows)
    return fold_metrics, oof_predictions.reset_index(drop=True), coefficients


def make_oof_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """把三折的折外预测拼起来，计算 87 人的整体诊断指标。"""
    actual = predictions["success_500"].to_numpy()
    rows = []
    for model_name in MODEL_FEATURES:
        probabilities = predictions[f"{model_name}_probability"].to_numpy()
        rows.append({"model": model_name, **calculate_metrics(actual, probabilities)})
    return pd.DataFrame(rows)


def make_stability_summary(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    """汇总三个留一届折的均值和标准差，观察结果波动。"""
    return fold_metrics.groupby("model", sort=False).agg(
        folds=("holdout_season", "count"),
        roc_auc_mean=("roc_auc", "mean"),
        roc_auc_std=("roc_auc", "std"),
        average_precision_mean=("average_precision", "mean"),
        average_precision_std=("average_precision", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_std=("balanced_accuracy", "std"),
        f1_mean=("f1", "mean"),
        f1_std=("f1", "std"),
        brier_score_mean=("brier_score", "mean"),
        brier_score_std=("brier_score", "std"),
    ).reset_index()


def make_coefficient_stability(coefficients: pd.DataFrame) -> pd.DataFrame:
    """检查同一特征在三折中的系数方向是否一致。"""
    rows = []
    for (model_name, feature), group in coefficients.groupby(["model", "feature"], sort=False):
        values = group["coefficient_standardized"]
        rows.append(
            {
                "model": model_name,
                "feature": feature,
                "coefficient_mean": values.mean(),
                "coefficient_std": values.std(),
                "coefficient_min": values.min(),
                "coefficient_max": values.max(),
                "positive_folds": int(values.gt(0).sum()),
                "negative_folds": int(values.lt(0).sum()),
                "same_sign_all_folds": bool(values.gt(0).all() or values.lt(0).all()),
            }
        )
    return pd.DataFrame(rows)


def make_late_success_review(predictions: pd.DataFrame) -> pd.DataFrame:
    """提取 5 名晚轮成功球员的特征、概率和分类结果。"""
    review = predictions.loc[predictions["pfr_player_id"].isin(LATE_SUCCESS_IDS)].copy()
    found_ids = set(review["pfr_player_id"])
    if found_ids != set(LATE_SUCCESS_IDS):
        raise ValueError(f"晚轮成功复核名单不完整：{sorted(set(LATE_SUCCESS_IDS) - found_ids)}")
    if not review["success_500"].eq(1).all():
        raise ValueError("晚轮成功复核名单中出现 success_500≠1 的球员")
    return review.sort_values("draft_pick").reset_index(drop=True)


def plot_auc_by_holdout(fold_metrics: pd.DataFrame) -> None:
    """画出每个模型在三个留一届折上的 ROC-AUC。"""
    fig, axis = plt.subplots(figsize=(11, 6))
    x_positions = np.arange(len(TRIAL_SEASONS))
    width = 0.19
    for index, model_name in enumerate(MODEL_FEATURES):
        model_rows = fold_metrics.loc[fold_metrics["model"].eq(model_name)]
        model_rows = model_rows.set_index("holdout_season").loc[TRIAL_SEASONS]
        positions = x_positions + (index - 1.5) * width
        bars = axis.bar(
            positions,
            model_rows["roc_auc"],
            width,
            label=DISPLAY_NAMES[model_name],
            color=COLORS[model_name],
        )
        axis.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    axis.axhline(0.5, linestyle="--", linewidth=1, color="black")
    axis.set_xticks(x_positions, [str(year) for year in TRIAL_SEASONS])
    axis.set_ylim(0, 1.08)
    axis.set_xlabel("Held-out draft class")
    axis.set_ylabel("ROC-AUC")
    axis.set_title("Leave-one-draft-class-out: AUC stability")
    axis.legend(fontsize=9)
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_auc_by_holdout.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_oof_metrics(metrics: pd.DataFrame) -> None:
    """对比 87 人折外预测的整体指标。"""
    metric_names = ["roc_auc", "average_precision", "balanced_accuracy", "accuracy"]
    labels = ["ROC-AUC", "Average precision", "Balanced accuracy", "Accuracy"]
    x_positions = np.arange(len(metric_names))
    width = 0.19
    fig, axis = plt.subplots(figsize=(12, 6))
    for index, model_name in enumerate(MODEL_FEATURES):
        row = metrics.loc[metrics["model"].eq(model_name)].iloc[0]
        positions = x_positions + (index - 1.5) * width
        bars = axis.bar(
            positions,
            [row[metric] for metric in metric_names],
            width,
            label=DISPLAY_NAMES[model_name],
            color=COLORS[model_name],
        )
        axis.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    axis.set_xticks(x_positions, labels)
    axis.set_ylim(0, 1.12)
    axis.set_title("Combined out-of-fold predictions: 87 players")
    axis.legend(fontsize=9)
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_oof_metric_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_late_success_probabilities(review: pd.DataFrame) -> None:
    """检查精简模型能否提高 5 名晚轮成功球员的预测概率。"""
    models = ["draft_only", "draft_college_core", "draft_college_combine_core"]
    x_positions = np.arange(len(review))
    width = 0.25
    fig, axis = plt.subplots(figsize=(13, 6))
    for index, model_name in enumerate(models):
        positions = x_positions + (index - 1) * width
        bars = axis.bar(
            positions,
            review[f"{model_name}_probability"],
            width,
            label=DISPLAY_NAMES[model_name],
            color=COLORS[model_name],
        )
        axis.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    axis.axhline(0.5, linestyle="--", color="black", linewidth=1, label="Threshold 0.5")
    axis.set_xticks(x_positions, review["player_name"], rotation=15, ha="right")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Predicted success probability")
    axis.set_title("Five late-round successes missed by all original models")
    axis.legend(fontsize=9)
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "03_late_round_success_probabilities.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_csv(frame: pd.DataFrame, filename: str) -> None:
    """统一保存诊断结果表。"""
    frame.to_csv(OUTPUT_DIR / filename, index=False, float_format="%.6f")


def main() -> None:
    sample = read_sample()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fold_metrics, predictions, coefficients = run_leave_one_class_out(sample)
    oof_metrics = make_oof_metrics(predictions)
    stability = make_stability_summary(fold_metrics)
    coefficient_stability = make_coefficient_stability(coefficients)
    late_review = make_late_success_review(predictions)
    feature_table = pd.DataFrame(
        [
            {"model": model_name, "feature": feature}
            for model_name, features in MODEL_FEATURES.items()
            for feature in features
        ],
        columns=["model", "feature"],
    )

    save_csv(fold_metrics, "fold_metrics.csv")
    save_csv(oof_metrics, "oof_metrics.csv")
    save_csv(stability, "model_stability_summary.csv")
    save_csv(predictions, "oof_predictions.csv")
    save_csv(coefficients, "coefficients_by_fold.csv")
    save_csv(coefficient_stability, "coefficient_stability.csv")
    save_csv(late_review, "late_round_success_review.csv")
    save_csv(feature_table, "model_features.csv")

    plot_auc_by_holdout(fold_metrics)
    plot_oof_metrics(oof_metrics)
    plot_late_success_probabilities(late_review)

    print("精简模型与三届留一届诊断已完成")
    print("\n各留一届折的结果：")
    print(
        fold_metrics[
            ["holdout_season", "model", "roc_auc", "average_precision", "balanced_accuracy", "recall", "f1"]
        ].round(3).to_string(index=False)
    )
    print("\n87 人折外预测汇总：")
    print(
        oof_metrics[
            ["model", "roc_auc", "average_precision", "accuracy", "balanced_accuracy", "recall", "f1", "brier_score"]
        ].round(3).to_string(index=False)
    )
    print("\n5 名晚轮成功球员的预测概率：")
    print(
        late_review[
            [
                "player_name",
                "draft_pick",
                "draft_only_probability",
                "draft_college_core_probability",
                "draft_college_combine_core_probability",
            ]
        ].round(3).to_string(index=False)
    )
    print("\n注意：这是稳定性诊断，不是新的独立最终测试，也不应据此反复挑选最好看的模型。")
    print(f"结果表和图片目录：{OUTPUT_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
