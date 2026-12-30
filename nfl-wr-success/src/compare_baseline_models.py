"""比较三组外接手成功预测模型，并保留完整评估结果。

运行方式：在 PyCharm 中右键本文件，选择 Run 'compare_baseline_models'。
运行前：先成功运行 explore_model_data.py，确认输入样本没有变化。
首次运行需要安装 scikit-learn：
./.venv/bin/python -m pip install scikit-learn

数据划分：
- 训练集：2010、2015 届，只用于拟合补值、标准化、模型和交叉验证。
- 测试集：2020 届，只用于最后的独立评估，不参与调参。

三组逻辑回归模型：
1. draft_only：只使用选秀顺位。
2. draft_college：选秀顺位＋大学接球特征。
3. draft_college_combine：选秀顺位＋大学接球特征＋Combine。
另有多数类基准 majority：把所有测试球员都预测为未成功。
输出：reports/models/data_split_summary.csv
      reports/models/model_features.csv
      reports/models/cv_metrics.csv
      reports/models/test_metrics.csv
      reports/models/test_predictions.csv
      reports/models/model_coefficients.csv
      reports/models/01_roc_curves.png
      reports/models/02_precision_recall_curves.png
      reports/models/03_test_metric_comparison.png
      reports/models/04_confusion_matrices.png

注意：
- 所有逻辑回归固定 C=1.0，不根据测试集调参。
- 中位数补值和标准化都在每个训练折或完整训练集内部拟合。
- 缺失指示列由 SimpleImputer 自动添加，表示该值原来是否缺失。
- 测试集只有一届且人数较少，结果是初步试验，不是稳定的最终结论。
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError as error:
    raise SystemExit(
        "缺少绘图依赖。请在 src 目录的 PyCharm Terminal 中运行：\n"
        "./.venv/bin/python -m pip install matplotlib numpy"
    ) from error

try:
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
        make_scorer,
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_auc_score,
        roc_curve,
    )
    from sklearn.model_selection import StratifiedKFold, cross_validate
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError as error:
    raise SystemExit(
        "缺少建模库 scikit-learn。请在 src 目录的 PyCharm Terminal 中运行：\n"
        "./.venv/bin/python -m pip install scikit-learn\n"
        "安装完成后，再重新运行本脚本。"
    ) from error

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "trial_college_model_sample.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "reports" / "models"

COLLEGE_FEATURES = [
    "college_last_receptions",
    "college_last_receiving_yards",
    "college_last_receiving_tds",
    "college_last_yards_per_reception",
    "college_last_team_yards_share",
    "college_career_seasons",
    "college_career_receptions",
    "college_career_receiving_yards",
    "college_career_receiving_tds",
    "college_career_yards_per_reception",
]

COMBINE_FEATURES = [
    "combine_height_inches",
    "combine_weight",
    "forty_yard_dash",
    "bench_press",
    "vertical_jump",
    "broad_jump",
    "three_cone",
    "shuttle",
]

MODEL_FEATURES = {
    "majority": [],
    "draft_only": ["draft_pick"],
    "draft_college": ["draft_pick"] + COLLEGE_FEATURES,
    "draft_college_combine": ["draft_pick"] + COLLEGE_FEATURES + COMBINE_FEATURES,
}

DISPLAY_NAMES = {
    "majority": "Majority baseline",
    "draft_only": "Draft only",
    "draft_college": "Draft + college",
    "draft_college_combine": "Draft + college + Combine",
}

COLORS = {
    "majority": "#7F7F7F",
    "draft_only": "#4C78A8",
    "draft_college": "#59A14F",
    "draft_college_combine": "#E15759",
}

SCORING = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1": make_scorer(f1_score, zero_division=0),
}


def require_columns(frame: pd.DataFrame, required: set[str]) -> None:
    """输入缺少建模所需字段时立即停止。"""
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"最终大学建模样本缺少字段：{missing}")


def height_to_inches(value: object) -> float:
    """把 Combine 的 6-2 身高格式转换成 68 英寸。"""
    if value is None or pd.isna(value):
        return float("nan")
    match = re.fullmatch(r"\s*(\d+)-(\d+)\s*", str(value))
    if not match:
        return float("nan")
    feet, inches = (int(part) for part in match.groups())
    if inches >= 12:
        return float("nan")
    return float(feet * 12 + inches)


def read_and_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """读取样本，转换字段，并按选秀年份划分训练集和测试集。"""
    sample = pd.read_csv(INPUT_PATH, low_memory=False)
    all_features = sorted(
        {feature for features in MODEL_FEATURES.values() for feature in features}
    )
    require_columns(
        sample,
        {
            "draft_season",
            "draft_pick",
            "player_name",
            "pfr_player_id",
            "success_500",
            "combine_height",
            *all_features,
        }
        - {"combine_height_inches"},
    )
    if sample.empty:
        raise ValueError("最终大学建模样本为空")
    if sample.duplicated(["draft_season", "draft_pick"]).any():
        raise ValueError("样本中存在重复的选秀年份和顺位")
    if set(sample["draft_season"].unique()) != {2010, 2015, 2020}:
        raise ValueError("样本年份必须恰好是 2010、2015、2020")

    sample["success_500"] = pd.to_numeric(
        sample["success_500"], errors="raise"
    ).astype(int)
    if not sample["success_500"].isin([0, 1]).all():
        raise ValueError("success_500 只能取 0 或 1")

    sample["combine_height_inches"] = sample["combine_height"].map(
        height_to_inches
    )
    for feature in all_features:
        sample[feature] = pd.to_numeric(sample[feature], errors="coerce")

    train = sample.loc[sample["draft_season"].isin([2010, 2015])].copy()
    test = sample.loc[sample["draft_season"].eq(2020)].copy()
    train = train.sort_values(["draft_season", "draft_pick"]).reset_index(drop=True)
    test = test.sort_values("draft_pick").reset_index(drop=True)

    if train.empty or test.empty:
        raise ValueError("训练集或测试集为空")
    if train["success_500"].nunique() != 2 or test["success_500"].nunique() != 2:
        raise ValueError("训练集和测试集都必须同时包含成功与未成功球员")
    return train, test


def make_logistic_pipeline() -> Pipeline:
    """建立只在训练数据内部补值、标准化和拟合的逻辑回归流水线。"""
    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median", add_indicator=True),
            ),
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


def make_estimator(model_name: str) -> Pipeline | DummyClassifier:
    """多数类基准不需要特征，其余模型使用同一条逻辑回归流水线。"""
    if model_name == "majority":
        return DummyClassifier(strategy="prior")
    return make_logistic_pipeline()


def estimator_input(frame: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """为模型选择特征；多数类基准只需一列占位输入。"""
    if model_name == "majority":
        return frame[["draft_pick"]]
    return frame[MODEL_FEATURES[model_name]]


def make_split_summary(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """记录训练集和测试集的人数与类别构成。"""
    rows = []
    for name, seasons, frame in [
        ("train", "2010;2015", train),
        ("test", "2020", test),
    ]:
        successes = int(frame["success_500"].sum())
        rows.append(
            {
                "split": name,
                "draft_seasons": seasons,
                "players": len(frame),
                "success_500": successes,
                "not_success_500": len(frame) - successes,
                "success_rate": successes / len(frame),
            }
        )
    return pd.DataFrame(rows)


def cross_validate_models(train: pd.DataFrame) -> pd.DataFrame:
    """在 52 名训练球员内部做五折分层交叉验证。"""
    cross_validation = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=42
    )
    rows = []
    for model_name in MODEL_FEATURES:
        scores = cross_validate(
            make_estimator(model_name),
            estimator_input(train, model_name),
            train["success_500"],
            cv=cross_validation,
            scoring=SCORING,
            error_score="raise",
        )
        row = {"model": model_name, "cv_folds": 5}
        for metric in SCORING:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_std"] = values.std()
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_on_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], dict[str, object]]:
    """在完整训练集上拟合一次，再对 2020 届进行独立测试。"""
    metric_rows = []
    predictions = test[
        ["draft_season", "draft_pick", "player_name", "pfr_player_id", "success_500"]
    ].copy()
    probability_by_model = {}
    fitted_models = {}

    for model_name in MODEL_FEATURES:
        model = make_estimator(model_name)
        model.fit(
            estimator_input(train, model_name), train["success_500"]
        )
        probabilities = model.predict_proba(
            estimator_input(test, model_name)
        )[:, 1]
        predicted = (probabilities >= 0.5).astype(int)
        actual = test["success_500"].to_numpy()

        tn, fp, fn, tp = confusion_matrix(
            actual, predicted, labels=[0, 1]
        ).ravel()
        metric_rows.append(
            {
                "model": model_name,
                "input_feature_count": len(MODEL_FEATURES[model_name]),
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
        )
        predictions[f"{model_name}_probability"] = probabilities
        predictions[f"{model_name}_prediction"] = predicted
        probability_by_model[model_name] = probabilities
        fitted_models[model_name] = model

    return (
        pd.DataFrame(metric_rows),
        predictions,
        probability_by_model,
        fitted_models,
    )


def make_coefficient_table(fitted_models: dict[str, object]) -> pd.DataFrame:
    """导出标准化后的逻辑回归系数；缺失指示列也保留。"""
    rows = []
    for model_name, model in fitted_models.items():
        if model_name == "majority":
            continue
        features = MODEL_FEATURES[model_name]
        transformed_names = model.named_steps["imputer"].get_feature_names_out(
            features
        )
        coefficients = model.named_steps["classifier"].coef_[0]
        for feature, coefficient in zip(transformed_names, coefficients):
            rows.append(
                {
                    "model": model_name,
                    "feature": feature,
                    "coefficient_standardized": coefficient,
                    "odds_ratio_per_1sd": np.exp(coefficient),
                    "is_missing_indicator": feature.startswith("missingindicator_"),
                }
            )
    return pd.DataFrame(rows)


def plot_roc_curves(
    actual: np.ndarray, probabilities: dict[str, np.ndarray]
) -> None:
    """画出四个模型的测试集 ROC 曲线。"""
    fig, axis = plt.subplots(figsize=(7.5, 6.5))
    for model_name, values in probabilities.items():
        false_positive_rate, true_positive_rate, _ = roc_curve(actual, values)
        score = roc_auc_score(actual, values)
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            label=f"{DISPLAY_NAMES[model_name]} (AUC={score:.3f})",
            color=COLORS[model_name],
            linewidth=2,
        )
    axis.plot([0, 1], [0, 1], "--", color="black", linewidth=1, label="Random")
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title="2020 test set: ROC curves")
    axis.legend(loc="lower right", fontsize=9)
    axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_roc_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_precision_recall_curves(
    actual: np.ndarray, probabilities: dict[str, np.ndarray]
) -> None:
    """画出精确率－召回率曲线，横线为测试集成功率。"""
    fig, axis = plt.subplots(figsize=(7.5, 6.5))
    for model_name, values in probabilities.items():
        precision, recall, _ = precision_recall_curve(actual, values)
        score = average_precision_score(actual, values)
        axis.plot(
            recall,
            precision,
            label=f"{DISPLAY_NAMES[model_name]} (AP={score:.3f})",
            color=COLORS[model_name],
            linewidth=2,
        )
    axis.axhline(
        actual.mean(), linestyle="--", color="black", linewidth=1,
        label=f"Test success rate={actual.mean():.3f}",
    )
    axis.set(xlabel="Recall", ylabel="Precision", title="2020 test set: precision-recall curves")
    axis.legend(loc="best", fontsize=9)
    axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "02_precision_recall_curves.png", dpi=160, bbox_inches="tight"
    )
    plt.close(fig)


def plot_metric_comparison(metrics: pd.DataFrame) -> None:
    """对比测试集 AUC、平均精确率、平衡准确率和普通准确率。"""
    metric_names = ["roc_auc", "average_precision", "balanced_accuracy", "accuracy"]
    display_metrics = ["ROC-AUC", "Average precision", "Balanced accuracy", "Accuracy"]
    x_positions = np.arange(len(metric_names))
    width = 0.19

    fig, axis = plt.subplots(figsize=(12, 6))
    for index, model_name in enumerate(MODEL_FEATURES):
        row = metrics.loc[metrics["model"].eq(model_name)].iloc[0]
        values = [row[metric] for metric in metric_names]
        positions = x_positions + (index - 1.5) * width
        bars = axis.bar(
            positions,
            values,
            width,
            label=DISPLAY_NAMES[model_name],
            color=COLORS[model_name],
        )
        axis.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)

    axis.set_xticks(x_positions, display_metrics)
    axis.set_ylim(0, 1.12)
    axis.set_ylabel("Score")
    axis.set_title("2020 test set: model comparison")
    axis.legend(loc="best", fontsize=9)
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "03_test_metric_comparison.png", dpi=160, bbox_inches="tight"
    )
    plt.close(fig)


def plot_confusion_matrices(metrics: pd.DataFrame) -> None:
    """展示 0.5 阈值下每个模型的混淆矩阵。"""
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for axis, model_name in zip(axes.flat, MODEL_FEATURES):
        row = metrics.loc[metrics["model"].eq(model_name)].iloc[0]
        matrix = np.array(
            [[row["tn"], row["fp"]], [row["fn"], row["tp"]]], dtype=int
        )
        image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
        for row_index in range(2):
            for column_index in range(2):
                axis.text(
                    column_index,
                    row_index,
                    str(matrix[row_index, column_index]),
                    ha="center",
                    va="center",
                    fontsize=16,
                    color="black",
                )
        axis.set_xticks([0, 1], ["Predicted no", "Predicted yes"])
        axis.set_yticks([0, 1], ["Actual no", "Actual yes"])
        axis.set_title(DISPLAY_NAMES[model_name])
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    fig.suptitle("2020 test set: confusion matrices at threshold 0.5")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "04_confusion_matrices.png", dpi=160, bbox_inches="tight"
    )
    plt.close(fig)


def save_csv(frame: pd.DataFrame, filename: str) -> None:
    """统一保存结果表。"""
    frame.to_csv(OUTPUT_DIR / filename, index=False, float_format="%.6f")


def main() -> None:
    train, test = read_and_split()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    split_summary = make_split_summary(train, test)
    feature_rows = [
        {"model": model_name, "feature": feature}
        for model_name, features in MODEL_FEATURES.items()
        for feature in features
    ]
    feature_table = pd.DataFrame(feature_rows, columns=["model", "feature"])

    print("正在进行训练集五折交叉验证……")
    cv_metrics = cross_validate_models(train)
    print("正在完整训练集上拟合，并评估 2020 届测试集……")
    test_metrics, predictions, probabilities, fitted_models = evaluate_on_test(
        train, test
    )
    coefficients = make_coefficient_table(fitted_models)

    save_csv(split_summary, "data_split_summary.csv")
    save_csv(feature_table, "model_features.csv")
    save_csv(cv_metrics, "cv_metrics.csv")
    save_csv(test_metrics, "test_metrics.csv")
    save_csv(predictions, "test_predictions.csv")
    save_csv(coefficients, "model_coefficients.csv")

    actual = test["success_500"].to_numpy()
    plot_roc_curves(actual, probabilities)
    plot_precision_recall_curves(actual, probabilities)
    plot_metric_comparison(test_metrics)
    plot_confusion_matrices(test_metrics)

    print("\n三组模型比较已完成")
    print("\n数据划分：")
    print(split_summary.to_string(index=False))
    print("\n训练集五折交叉验证（均值）：")
    cv_columns = [
        "model",
        "roc_auc_mean",
        "average_precision_mean",
        "balanced_accuracy_mean",
        "f1_mean",
    ]
    print(cv_metrics[cv_columns].round(3).to_string(index=False))
    print("\n2020 届独立测试：")
    test_columns = [
        "model",
        "roc_auc",
        "average_precision",
        "accuracy",
        "balanced_accuracy",
        "recall",
        "f1",
        "brier_score",
    ]
    print(test_metrics[test_columns].round(3).to_string(index=False))
    print("\n注意：测试集只有 35 人，一次划分的结果可能不稳定，不要只凭小数点后的差异调参。")
    print(f"结果表和图片目录：{OUTPUT_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
