"""对已锁定的全量外接手方案进行一次性 2019—2023 最终测试。

运行前提：compare_full_models.py 已在 NumPy 1.26.4 环境下无警告运行完成，
并且已根据训练／验证结果锁定方案。不要再根据最终测试分数修改特征、求解器、
正则化强度或分类阈值；否则测试集会变成新的调参集。

运行方式：在 PyCharm 中右键本文件，选择 Run 'evaluate_full_test'。
请只在方案锁定后运行。若程序报错，把完整报错发回；修复程序错误不等于调参。

锁定方案：
- base 541 人：majority、draft_only。
- college 378 人：majority、draft_only、draft_age、draft_college。
- 不纳入任何 Combine 方案；大学主要增量比较为 draft_college 对 draft_age。

最终拟合与评估：
- final_fit：train＋validation，即 2005—2018，用于重新拟合已锁定流水线。
- test：2019—2023，只在这里进行一次独立评估。
- 保持 C=1.0、L2、lbfgs、阈值 0.5；不做额外交叉验证或超参数搜索。

输出目录：reports/full_models/final/
- evaluation_protocol.csv
- locked_model_features.csv
- data_split_summary.csv
- test_metrics.csv
- incremental_comparisons.csv
- test_predictions.csv
- model_coefficients.csv
- 01_test_roc_curves.png
- 02_test_pr_curves.png
- 03_test_metric_comparison.png
- 04_test_confusion_matrices.png
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from add_college_features import KEYS
from compare_full_models import (
    BASE_INPUT_PATH,
    COLLEGE_INPUT_PATH,
    COLORS,
    DISPLAY_NAMES,
    MODEL_FEATURES_BY_SAMPLE,
    calculate_metrics,
    check_numeric_environment,
    fit_with_context,
    make_coefficient_table,
    make_estimator,
    predict_with_context,
    prediction_frame,
    read_sample,
    validate_college_subset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "reports" / "full_models" / "final"

# 这是在查看 2019—2023 测试指标之前锁定的全部模型，不允许边看测试边增删。
LOCKED_MODELS = {
    "base": ["majority", "draft_only"],
    "college": ["majority", "draft_only", "draft_age", "draft_college"],
}

# 差值均为 candidate - reference；Brier score 越低越好，其余指标越高越好。
COMPARISONS = [
    ("base", "draft_only", "majority", "draft_vs_majority"),
    ("college", "draft_only", "majority", "draft_vs_majority"),
    ("college", "draft_age", "draft_only", "age_increment"),
    ("college", "draft_college", "draft_age", "college_increment_primary"),
    ("college", "draft_college", "draft_only", "college_vs_simplest"),
]
COMPARISON_METRICS = [
    "roc_auc",
    "average_precision",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "brier_score",
]


def make_protocol_table() -> pd.DataFrame:
    """把最终测试前已锁定的规则写成机器可核查的记录。"""
    rows = [
        ("final_fit_period", "2005-2018"),
        ("final_test_period", "2019-2023"),
        ("model_type", "L2 logistic regression"),
        ("regularization_C", "1.0"),
        ("solver", "lbfgs"),
        ("classification_threshold", "0.5"),
        ("imputation", "median plus missing indicators fitted inside final_fit"),
        ("scaling", "StandardScaler fitted inside final_fit"),
        ("combine_schemes", "excluded before final test"),
        ("selection_basis", "training grouped CV and 2016-2018 validation only"),
        ("post_test_tuning", "not allowed"),
    ]
    return pd.DataFrame(rows, columns=["rule", "locked_value"])


def make_locked_feature_table() -> pd.DataFrame:
    """只登记本次允许进入最终测试的模型和特征。"""
    rows = []
    for sample_kind, model_names in LOCKED_MODELS.items():
        for model_name in model_names:
            features = MODEL_FEATURES_BY_SAMPLE[sample_kind][model_name]
            if not features:
                rows.append(
                    {"sample": sample_kind, "model": model_name, "feature": ""}
                )
            for feature in features:
                rows.append(
                    {
                        "sample": sample_kind,
                        "model": model_name,
                        "feature": feature,
                    }
                )
    return pd.DataFrame(rows)


def make_split_summary(samples: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """记录最终拟合集和测试集的人数及类别构成。"""
    rows = []
    for sample_kind, sample in samples.items():
        for split, window in [("final_fit", "2005-2018"), ("test", "2019-2023")]:
            if split == "final_fit":
                group = sample.loc[
                    sample["time_split"].isin(["train", "validation"])
                ]
            else:
                group = sample.loc[sample["time_split"].eq("test")]
            successes = int(group["success_500"].sum())
            rows.append(
                {
                    "sample": sample_kind,
                    "split": split,
                    "split_window": window,
                    "players": len(group),
                    "success_500": successes,
                    "not_success_500": len(group) - successes,
                    "success_rate": successes / len(group),
                }
            )
    return pd.DataFrame(rows)


def evaluate_locked_models(
    samples: dict[str, pd.DataFrame]
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[str, dict[str, object]],
    dict[str, dict[str, np.ndarray]],
]:
    """用 2005—2018 拟合每个锁定模型，再评估 2019—2023。"""
    metric_rows = []
    prediction_frames = []
    fitted_models = {}
    probabilities_by_sample = {}

    for sample_kind, sample in samples.items():
        final_fit = (
            sample.loc[sample["time_split"].isin(["train", "validation"])]
            .sort_values(KEYS)
            .reset_index(drop=True)
        )
        test = (
            sample.loc[sample["time_split"].eq("test")]
            .sort_values(KEYS)
            .reset_index(drop=True)
        )
        if final_fit["success_500"].nunique() != 2 or test["success_500"].nunique() != 2:
            raise ValueError(f"{sample_kind} 最终拟合集和测试集都必须包含两个类别")

        fitted_models[sample_kind] = {}
        probabilities_by_sample[sample_kind] = {}
        for model_name in LOCKED_MODELS[sample_kind]:
            features = MODEL_FEATURES_BY_SAMPLE[sample_kind][model_name]
            estimator = make_estimator(model_name)
            context = f"{sample_kind}/{model_name}/2005-2018 最终拟合到 2019-2023 测试"
            fit_with_context(
                estimator, final_fit, model_name, features, context
            )
            probabilities = predict_with_context(
                estimator, test, model_name, features, context
            )
            metrics = calculate_metrics(test["success_500"], probabilities)
            metric_rows.append(
                {
                    "sample": sample_kind,
                    "model": model_name,
                    "input_feature_count": len(features),
                    **metrics,
                }
            )
            prediction_frames.append(
                prediction_frame(test, sample_kind, model_name, probabilities)
            )
            fitted_models[sample_kind][model_name] = estimator
            probabilities_by_sample[sample_kind][model_name] = probabilities

    return (
        pd.DataFrame(metric_rows),
        pd.concat(prediction_frames, ignore_index=True),
        fitted_models,
        probabilities_by_sample,
    )


def make_incremental_comparisons(test_metrics: pd.DataFrame) -> pd.DataFrame:
    """在同一测试样本内计算预先约定的差值，不跨 541／378 人比较。"""
    indexed = test_metrics.set_index(["sample", "model"])
    rows = []
    for sample_kind, candidate, reference, comparison in COMPARISONS:
        for metric in COMPARISON_METRICS:
            candidate_value = float(indexed.loc[(sample_kind, candidate), metric])
            reference_value = float(indexed.loc[(sample_kind, reference), metric])
            difference = candidate_value - reference_value
            higher_is_better = metric != "brier_score"
            rows.append(
                {
                    "sample": sample_kind,
                    "comparison": comparison,
                    "candidate": candidate,
                    "reference": reference,
                    "metric": metric,
                    "candidate_value": candidate_value,
                    "reference_value": reference_value,
                    "difference_candidate_minus_reference": difference,
                    "higher_is_better": higher_is_better,
                    "improvement_direction_adjusted": (
                        difference if higher_is_better else -difference
                    ),
                }
            )
    return pd.DataFrame(rows)


def plot_roc_curves(
    samples: dict[str, pd.DataFrame],
    probabilities: dict[str, dict[str, np.ndarray]],
) -> None:
    """画锁定模型的最终测试 ROC 曲线。"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for index, (sample_kind, model_names) in enumerate(LOCKED_MODELS.items()):
        test = samples[sample_kind].loc[
            samples[sample_kind]["time_split"].eq("test")
        ]
        actual = test["success_500"].to_numpy()
        for model_name in model_names:
            values = probabilities[sample_kind][model_name]
            false_positive_rate, true_positive_rate, _ = roc_curve(actual, values)
            score = roc_auc_score(actual, values)
            axes[index].plot(
                false_positive_rate,
                true_positive_rate,
                label=f"{DISPLAY_NAMES[model_name]} ({score:.3f})",
                color=COLORS[model_name],
                linewidth=2,
            )
        axes[index].plot([0, 1], [0, 1], "--", color="black", linewidth=1)
        axes[index].set(
            xlabel="False positive rate",
            ylabel="True positive rate",
            title=f"{sample_kind}: final test ROC",
        )
        axes[index].legend(loc="lower right", fontsize=9)
        axes[index].grid(alpha=0.2)
    fig.suptitle("2019—2023 final test: locked models only")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_test_roc_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_pr_curves(
    samples: dict[str, pd.DataFrame],
    probabilities: dict[str, dict[str, np.ndarray]],
) -> None:
    """画锁定模型的最终测试 PR 曲线。"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for index, (sample_kind, model_names) in enumerate(LOCKED_MODELS.items()):
        test = samples[sample_kind].loc[
            samples[sample_kind]["time_split"].eq("test")
        ]
        actual = test["success_500"].to_numpy()
        for model_name in model_names:
            values = probabilities[sample_kind][model_name]
            precision, recall, _ = precision_recall_curve(actual, values)
            score = average_precision_score(actual, values)
            axes[index].plot(
                recall,
                precision,
                label=f"{DISPLAY_NAMES[model_name]} ({score:.3f})",
                color=COLORS[model_name],
                linewidth=2,
            )
        axes[index].axhline(
            actual.mean(),
            linestyle="--",
            color="black",
            linewidth=1,
            label=f"Success rate={actual.mean():.3f}",
        )
        axes[index].set(
            xlabel="Recall",
            ylabel="Precision",
            title=f"{sample_kind}: final test precision-recall",
        )
        axes[index].legend(loc="best", fontsize=9)
        axes[index].grid(alpha=0.2)
    fig.suptitle("2019—2023 final test: locked models only")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_test_pr_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_metric_comparison(test_metrics: pd.DataFrame) -> None:
    """展示最终测试 ROC AUC 和平均精确率，其余指标保存在 CSV。"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for row_number, (sample_kind, model_names) in enumerate(LOCKED_MODELS.items()):
        current = test_metrics.loc[test_metrics["sample"].eq(sample_kind)].set_index(
            "model"
        )
        positions = np.arange(len(model_names))
        for column_number, (metric, title) in enumerate(
            [("roc_auc", "ROC AUC"), ("average_precision", "Average precision")]
        ):
            axis = axes[row_number, column_number]
            values = current.loc[model_names, metric].to_numpy()
            bars = axis.bar(
                positions,
                values,
                color=[COLORS[name] for name in model_names],
            )
            axis.bar_label(bars, fmt="%.3f", padding=2, fontsize=9)
            axis.set_xticks(
                positions,
                [DISPLAY_NAMES[name] for name in model_names],
                rotation=20,
                ha="right",
            )
            axis.set_ylim(0, 1.12)
            axis.set_title(f"{sample_kind}: {title}")
            axis.grid(axis="y", alpha=0.2)
    fig.suptitle("2019—2023 final test metrics")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "03_test_metric_comparison.png", dpi=160, bbox_inches="tight"
    )
    plt.close(fig)


def plot_confusion_matrices(test_metrics: pd.DataFrame) -> None:
    """展示六个锁定模型在固定 0.5 阈值下的混淆矩阵。"""
    pairs = [
        (sample_kind, model_name)
        for sample_kind, model_names in LOCKED_MODELS.items()
        for model_name in model_names
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for axis, (sample_kind, model_name) in zip(axes.flat, pairs):
        row = test_metrics.loc[
            test_metrics["sample"].eq(sample_kind)
            & test_metrics["model"].eq(model_name)
        ].iloc[0]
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
                )
        axis.set_xticks([0, 1], ["Predicted no", "Predicted yes"])
        axis.set_yticks([0, 1], ["Actual no", "Actual yes"])
        axis.set_title(f"{sample_kind}: {DISPLAY_NAMES[model_name]}")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.suptitle("2019—2023 final test confusion matrices at threshold 0.5")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "04_test_confusion_matrices.png", dpi=160, bbox_inches="tight"
    )
    plt.close(fig)


def save_csv(frame: pd.DataFrame, filename: str) -> None:
    """统一保存结果表。"""
    frame.to_csv(OUTPUT_DIR / filename, index=False, float_format="%.6f")


def main() -> None:
    check_numeric_environment()
    base = read_sample(BASE_INPUT_PATH, "base")
    college = read_sample(COLLEGE_INPUT_PATH, "college")
    validate_college_subset(base, college)
    samples = {"base": base, "college": college}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    protocol = make_protocol_table()
    locked_features = make_locked_feature_table()
    split_summary = make_split_summary(samples)
    test_metrics, test_predictions, fitted_models, probabilities = (
        evaluate_locked_models(samples)
    )
    incremental = make_incremental_comparisons(test_metrics)
    coefficients = make_coefficient_table(fitted_models)

    save_csv(protocol, "evaluation_protocol.csv")
    save_csv(locked_features, "locked_model_features.csv")
    save_csv(split_summary, "data_split_summary.csv")
    save_csv(test_metrics, "test_metrics.csv")
    save_csv(incremental, "incremental_comparisons.csv")
    save_csv(test_predictions, "test_predictions.csv")
    save_csv(coefficients, "model_coefficients.csv")

    plot_roc_curves(samples, probabilities)
    plot_pr_curves(samples, probabilities)
    plot_metric_comparison(test_metrics)
    plot_confusion_matrices(test_metrics)

    print("锁定方案的一次性最终测试已完成")
    print("\n最终拟合与测试数据：")
    print(split_summary.round({"success_rate": 4}).to_string(index=False))
    print("\n2019—2023 最终测试：")
    metric_columns = [
        "sample",
        "model",
        "roc_auc",
        "average_precision",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "brier_score",
    ]
    print(test_metrics[metric_columns].round(3).to_string(index=False))

    print("\n大学主要增量：draft_college - draft_age（同一 145 人测试子样本）")
    primary = incremental.loc[
        incremental["comparison"].eq("college_increment_primary")
        & incremental["metric"].isin(
            ["roc_auc", "average_precision", "balanced_accuracy", "recall", "f1", "brier_score"]
        )
    ]
    print(
        primary[
            [
                "metric",
                "candidate_value",
                "reference_value",
                "difference_candidate_minus_reference",
                "improvement_direction_adjusted",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print("\n最终测试已经使用，不得再根据这些分数修改特征或调参。")
    print("后续只能对锁定模型做稳定性、分届和误差分析，并如实报告不确定增量。")
    print(f"结果表和图片目录：{OUTPUT_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
