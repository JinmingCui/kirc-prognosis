"""对锁定模型做最终测试后的稳定性和不确定性分析，不重新训练或调参。

运行方式：在 PyCharm 中右键本文件，选择 Run 'diagnose_full_stability'。
运行前：成功运行 compare_full_models.py 和 evaluate_full_test.py。

输入：
- reports/full_models/development/data_split_summary.csv
- reports/full_models/development/cv_metrics.csv
- reports/full_models/development/validation_metrics.csv
- reports/full_models/final/test_metrics.csv
- reports/full_models/final/test_predictions.csv
- data/processed/full_base_modeling.csv（只取身份和 draft_round）
- data/processed/full_college_modeling.csv（只取身份和 draft_round）

输出目录：reports/full_models/stability/
- period_metrics.csv：OOF、验证、最终测试的同口径指标。
- test_yearly_metrics.csv：2019—2023 各届测试指标。
- test_round_group_metrics.csv：第 1 轮、第 2 轮、第 3—4 轮、第 5—7 轮指标。
- late_round_successes.csv：第 3 轮及以后成功球员的锁定模型预测。
- bootstrap_model_metrics.csv：按选秀届成簇 bootstrap 的模型指标区间。
- bootstrap_incremental_comparisons.csv：预先约定增量差值的成簇 bootstrap 区间。
- 01_period_roc_auc.png
- 02_period_average_precision.png
- 03_test_yearly_roc_auc.png
- 04_round_group_recall.png
- 05_college_increment_intervals.png

重要限制：
1. 不拟合模型、不改特征、不调阈值，只分析已经锁定的预测。
2. 分届、轮次和误差分析用于描述，不得再用于挑选“更好”的模型。
3. bootstrap 以选秀届为簇，保留同届球员一起重抽样；只有 5 个测试届别，
   区间只能作为近似不确定性参考，不是证明有效或无效的正式显著性检验。
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from add_college_features import KEYS
from compare_full_models import (
    COLORS,
    DISPLAY_NAMES,
    calculate_metrics,
)
from evaluate_full_test import COMPARISONS, LOCKED_MODELS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEVELOPMENT_DIR = PROJECT_ROOT / "reports" / "full_models" / "development"
FINAL_DIR = PROJECT_ROOT / "reports" / "full_models" / "final"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "full_models" / "stability"

MODELING_PATHS = {
    "base": PROCESSED_DIR / "full_base_modeling.csv",
    "college": PROCESSED_DIR / "full_college_modeling.csv",
}
PERIOD_ORDER = ["development_oof", "validation", "test"]
PERIOD_LABELS = {
    "development_oof": "Development OOF",
    "validation": "2016—2018 validation",
    "test": "2019—2023 test",
}
ROUND_GROUP_ORDER = ["Round 1", "Round 2", "Rounds 3-4", "Rounds 5-7"]
BOOTSTRAP_METRICS = ["roc_auc", "average_precision", "brier_score"]
N_BOOTSTRAP = 2000
RANDOM_STATE = 42


def load_inputs() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """读取已完成的开发／最终输出，并核对模型和主键。"""
    development_split = pd.read_csv(DEVELOPMENT_DIR / "data_split_summary.csv")
    cv_metrics = pd.read_csv(DEVELOPMENT_DIR / "cv_metrics.csv")
    validation_metrics = pd.read_csv(DEVELOPMENT_DIR / "validation_metrics.csv")
    test_metrics = pd.read_csv(FINAL_DIR / "test_metrics.csv")
    test_predictions = pd.read_csv(
        FINAL_DIR / "test_predictions.csv",
        dtype={"pfr_player_id": "string"},
    )

    for sample_kind, model_names in LOCKED_MODELS.items():
        expected = set(model_names)
        for frame, label, require_exact in [
            (cv_metrics, "开发期 CV", False),
            (validation_metrics, "验证期", False),
            (test_metrics, "最终测试", True),
        ]:
            observed = set(frame.loc[frame["sample"].eq(sample_kind), "model"])
            models_valid = (
                observed == expected
                if require_exact
                else expected.issubset(observed)
            )
            if not models_valid:
                requirement = "必须严格等于" if require_exact else "必须包含"
                raise ValueError(
                    f"{label}的 {sample_kind} 模型{requirement}锁定清单；"
                    f"实际 {observed}，锁定 {expected}"
                )
        observed_predictions = set(
            test_predictions.loc[test_predictions["sample"].eq(sample_kind), "model"]
        )
        if observed_predictions != expected:
            raise ValueError(f"{sample_kind} 最终逐人预测不符合锁定模型清单")

    if test_predictions.duplicated(["sample", "model", *KEYS]).any():
        raise ValueError("最终逐人预测存在重复的样本／模型／年份／顺位")
    return development_split, cv_metrics, validation_metrics, test_metrics, test_predictions


def enrich_predictions(test_predictions: pd.DataFrame) -> pd.DataFrame:
    """为最终预测补上选秀轮次，不读取任何 NFL 逐季特征。"""
    enriched_frames = []
    for sample_kind, path in MODELING_PATHS.items():
        identities = pd.read_csv(
            path,
            usecols=[*KEYS, "pfr_player_id", "draft_round"],
            dtype={"pfr_player_id": "string"},
        )
        if identities.duplicated([*KEYS, "pfr_player_id"]).any():
            raise ValueError(f"{sample_kind} 身份表存在重复主键")
        current = test_predictions.loc[test_predictions["sample"].eq(sample_kind)].copy()
        merged = current.merge(
            identities,
            on=[*KEYS, "pfr_player_id"],
            how="left",
            validate="many_to_one",
            indicator=True,
        )
        if merged["_merge"].ne("both").any():
            raise ValueError(f"{sample_kind} 有最终预测无法对应选秀轮次")
        enriched_frames.append(merged.drop(columns="_merge"))
    enriched = pd.concat(enriched_frames, ignore_index=True)
    enriched["draft_round"] = pd.to_numeric(
        enriched["draft_round"], errors="raise"
    ).astype(int)
    return enriched


def make_period_metrics(
    development_split: pd.DataFrame,
    cv_metrics: pd.DataFrame,
    validation_metrics: pd.DataFrame,
    test_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """对齐开发 OOF、验证和最终测试指标，不比较不同样本的绝对分数。"""
    rows = []
    metric_names = [
        "roc_auc",
        "average_precision",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "brier_score",
    ]
    for sample_kind, model_names in LOCKED_MODELS.items():
        for model_name in model_names:
            if model_name == "majority":
                # 多数类的跨折 OOF 概率使用各折不同先验，跨折 AUC 不适合与模型直接并排。
                continue
            cv_row = cv_metrics.loc[
                cv_metrics["sample"].eq(sample_kind)
                & cv_metrics["model"].eq(model_name)
            ].iloc[0]
            train_row = development_split.loc[
                development_split["sample"].eq(sample_kind)
                & development_split["split"].eq("train")
            ].iloc[0]
            rows.append(
                {
                    "sample": sample_kind,
                    "model": model_name,
                    "period": "development_oof",
                    "players": int(train_row["players"]),
                    "success_500": int(train_row["success_500"]),
                    "success_rate": train_row["success_rate"],
                    **{metric: cv_row[f"oof_{metric}"] for metric in metric_names},
                }
            )
            for period, frame in [
                ("validation", validation_metrics),
                ("test", test_metrics),
            ]:
                source = frame.loc[
                    frame["sample"].eq(sample_kind)
                    & frame["model"].eq(model_name)
                ].iloc[0]
                rows.append(
                    {
                        "sample": sample_kind,
                        "model": model_name,
                        "period": period,
                        "players": int(source["players"]),
                        "success_500": int(source["success_500"]),
                        "success_rate": source["success_rate"],
                        **{metric: source[metric] for metric in metric_names},
                    }
                )
    return pd.DataFrame(rows)


def make_yearly_metrics(enriched: pd.DataFrame) -> pd.DataFrame:
    """逐届计算描述性指标；某一届只有一个类别时 AUC／AP 保留缺失。"""
    rows = []
    for (sample_kind, model_name, season), group in enriched.groupby(
        ["sample", "model", "draft_season"], sort=True
    ):
        metrics = calculate_metrics(group["success_500"], group["probability"].to_numpy())
        rows.append(
            {
                "sample": sample_kind,
                "model": model_name,
                "draft_season": season,
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def assign_round_group(draft_round: int) -> str:
    """使用预先固定的轮次区间，避免逐轮样本过薄。"""
    if draft_round == 1:
        return "Round 1"
    if draft_round == 2:
        return "Round 2"
    if draft_round in [3, 4]:
        return "Rounds 3-4"
    if 5 <= draft_round <= 7:
        return "Rounds 5-7"
    raise ValueError(f"意外选秀轮次：{draft_round}")


def make_round_group_metrics(enriched: pd.DataFrame) -> pd.DataFrame:
    """按固定轮次区间描述模型表现。"""
    current = enriched.copy()
    current["round_group"] = current["draft_round"].map(assign_round_group)
    rows = []
    for (sample_kind, model_name, round_group), group in current.groupby(
        ["sample", "model", "round_group"], sort=False
    ):
        metrics = calculate_metrics(group["success_500"], group["probability"].to_numpy())
        rows.append(
            {
                "sample": sample_kind,
                "model": model_name,
                "round_group": round_group,
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def make_late_round_successes(enriched: pd.DataFrame) -> pd.DataFrame:
    """列出第 3 轮及以后成功球员，供误差解释而非反向调参。"""
    current = enriched.loc[
        enriched["success_500"].eq(1) & enriched["draft_round"].ge(3)
    ].copy()
    identity = [
        "sample",
        *KEYS,
        "player_name",
        "pfr_player_id",
        "success_500",
    ]
    output = current[identity].drop_duplicates().reset_index(drop=True)
    for sample_kind, model_names in LOCKED_MODELS.items():
        for model_name in model_names:
            if model_name == "majority":
                continue
            model_rows = current.loc[
                current["sample"].eq(sample_kind)
                & current["model"].eq(model_name),
                identity + ["probability", "prediction"],
            ].rename(
                columns={
                    "probability": f"{model_name}_probability",
                    "prediction": f"{model_name}_prediction",
                }
            )
            output = output.merge(
                model_rows,
                on=identity,
                how="left",
                validate="one_to_one",
            )
    return output.sort_values(["sample", "draft_season", "draft_pick"]).reset_index(
        drop=True
    )


def metric_value(actual: np.ndarray, probability: np.ndarray, metric: str) -> float:
    """bootstrap 只计算三个核心排序／校准指标。"""
    if metric == "roc_auc":
        return roc_auc_score(actual, probability)
    if metric == "average_precision":
        return average_precision_score(actual, probability)
    if metric == "brier_score":
        return brier_score_loss(actual, probability)
    raise ValueError(f"不支持的 bootstrap 指标：{metric}")


def resample_values(
    frame: pd.DataFrame, selected_years: np.ndarray, metric: str
) -> float | None:
    """按选中的届别整簇拼接球员，返回指标；单类别时本次不可计算。"""
    groups = [
        frame.loc[frame["draft_season"].eq(year)] for year in selected_years
    ]
    actual = np.concatenate([group["success_500"].to_numpy() for group in groups])
    probability = np.concatenate([group["probability"].to_numpy() for group in groups])
    if np.unique(actual).size != 2:
        return None
    return metric_value(actual, probability, metric)


def make_bootstrap_tables(
    enriched: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按届成簇重抽样，同时计算模型指标和配对增量差值区间。"""
    rng = np.random.default_rng(RANDOM_STATE)
    model_distributions = defaultdict(list)
    difference_distributions = defaultdict(list)
    observed_model = {}
    observed_difference = {}

    for sample_kind, model_names in LOCKED_MODELS.items():
        sample_frames = {}
        for model_name in model_names:
            frame = enriched.loc[
                enriched["sample"].eq(sample_kind)
                & enriched["model"].eq(model_name)
            ].sort_values(KEYS).reset_index(drop=True)
            sample_frames[model_name] = frame
            for metric in BOOTSTRAP_METRICS:
                observed_model[(sample_kind, model_name, metric)] = metric_value(
                    frame["success_500"].to_numpy(),
                    frame["probability"].to_numpy(),
                    metric,
                )
        years = np.array(sorted(enriched["draft_season"].unique()))
        if len(years) < 2:
            raise ValueError("成簇 bootstrap 至少需要两个测试届别")

        sample_comparisons = [row for row in COMPARISONS if row[0] == sample_kind]
        for _ in range(N_BOOTSTRAP):
            selected_years = rng.choice(years, size=len(years), replace=True)
            replicate = {}
            for model_name in model_names:
                for metric in BOOTSTRAP_METRICS:
                    value = resample_values(
                        sample_frames[model_name], selected_years, metric
                    )
                    if value is None:
                        continue
                    replicate[(model_name, metric)] = value
                    model_distributions[(sample_kind, model_name, metric)].append(value)
            for _, candidate, reference, comparison in sample_comparisons:
                for metric in BOOTSTRAP_METRICS:
                    candidate_key = (candidate, metric)
                    reference_key = (reference, metric)
                    if candidate_key not in replicate or reference_key not in replicate:
                        continue
                    difference = replicate[candidate_key] - replicate[reference_key]
                    difference_distributions[(sample_kind, comparison, metric)].append(
                        difference
                    )

        for _, candidate, reference, comparison in sample_comparisons:
            for metric in BOOTSTRAP_METRICS:
                candidate_value = observed_model[(sample_kind, candidate, metric)]
                reference_value = observed_model[(sample_kind, reference, metric)]
                observed_difference[(sample_kind, comparison, metric)] = (
                    candidate_value - reference_value
                )

    model_rows = []
    for (sample_kind, model_name, metric), values in model_distributions.items():
        observed = observed_model[(sample_kind, model_name, metric)]
        lower, upper = np.percentile(values, [2.5, 97.5])
        model_rows.append(
            {
                "sample": sample_kind,
                "model": model_name,
                "metric": metric,
                "observed": observed,
                "ci_lower_95": lower,
                "ci_upper_95": upper,
                "valid_resamples": len(values),
                "requested_resamples": N_BOOTSTRAP,
                "cluster": "draft_season",
            }
        )

    comparison_lookup = {
        (sample_kind, comparison): (candidate, reference)
        for sample_kind, candidate, reference, comparison in COMPARISONS
    }
    difference_rows = []
    for (sample_kind, comparison, metric), values in difference_distributions.items():
        observed = observed_difference[(sample_kind, comparison, metric)]
        lower, upper = np.percentile(values, [2.5, 97.5])
        candidate, reference = comparison_lookup[(sample_kind, comparison)]
        difference_rows.append(
            {
                "sample": sample_kind,
                "comparison": comparison,
                "candidate": candidate,
                "reference": reference,
                "metric": metric,
                "observed_difference_candidate_minus_reference": observed,
                "ci_lower_95": lower,
                "ci_upper_95": upper,
                "ci_contains_zero": lower <= 0 <= upper,
                "valid_resamples": len(values),
                "requested_resamples": N_BOOTSTRAP,
                "cluster": "draft_season",
                "higher_is_better": metric != "brier_score",
            }
        )
    return pd.DataFrame(model_rows), pd.DataFrame(difference_rows)


def plot_period_metric(
    period_metrics: pd.DataFrame, metric: str, filename: str, title: str
) -> None:
    """比较非多数类模型在三个时期的同一指标。"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    width = 0.25
    for axis, (sample_kind, model_names) in zip(axes, LOCKED_MODELS.items()):
        names = [name for name in model_names if name != "majority"]
        positions = np.arange(len(names))
        for period_index, period in enumerate(PERIOD_ORDER):
            current = period_metrics.loc[
                period_metrics["sample"].eq(sample_kind)
                & period_metrics["period"].eq(period)
            ].set_index("model")
            values = current.loc[names, metric].to_numpy()
            axis.bar(
                positions + (period_index - 1) * width,
                values,
                width,
                label=PERIOD_LABELS[period],
            )
        axis.set_xticks(positions, [DISPLAY_NAMES[name] for name in names])
        axis.set_ylim(0, 1.05)
        axis.set_title(sample_kind)
        axis.grid(axis="y", alpha=0.2)
        axis.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_yearly_roc_auc(yearly: pd.DataFrame) -> None:
    """展示最终测试各届 ROC AUC；具体样本量须结合 CSV 阅读。"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    for axis, (sample_kind, model_names) in zip(axes, LOCKED_MODELS.items()):
        for model_name in model_names:
            if model_name == "majority":
                continue
            current = yearly.loc[
                yearly["sample"].eq(sample_kind)
                & yearly["model"].eq(model_name)
            ].sort_values("draft_season")
            axis.plot(
                current["draft_season"],
                current["roc_auc"],
                marker="o",
                label=DISPLAY_NAMES[model_name],
                color=COLORS[model_name],
            )
        axis.axhline(0.5, linestyle="--", color="black", linewidth=1)
        axis.set_xticks(range(2019, 2024))
        axis.set_ylim(0, 1.02)
        axis.set_title(sample_kind)
        axis.set_xlabel("Draft season")
        axis.set_ylabel("ROC AUC")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    fig.suptitle("Final-test ROC AUC by draft class (small yearly samples)")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "03_test_yearly_roc_auc.png", dpi=160, bbox_inches="tight"
    )
    plt.close(fig)


def plot_round_recall(round_metrics: pd.DataFrame) -> None:
    """展示固定轮次区间的召回率，样本量见 CSV。"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    for axis, (sample_kind, model_names) in zip(axes, LOCKED_MODELS.items()):
        names = [name for name in model_names if name != "majority"]
        positions = np.arange(len(ROUND_GROUP_ORDER))
        width = 0.8 / len(names)
        for model_index, model_name in enumerate(names):
            current = round_metrics.loc[
                round_metrics["sample"].eq(sample_kind)
                & round_metrics["model"].eq(model_name)
            ].set_index("round_group")
            values = current.loc[ROUND_GROUP_ORDER, "recall"].to_numpy()
            axis.bar(
                positions + (model_index - (len(names) - 1) / 2) * width,
                values,
                width,
                label=DISPLAY_NAMES[model_name],
                color=COLORS[model_name],
            )
        axis.set_xticks(positions, ROUND_GROUP_ORDER)
        axis.set_ylim(0, 1.05)
        axis.set_title(sample_kind)
        axis.set_ylabel("Recall at threshold 0.5")
        axis.grid(axis="y", alpha=0.2)
        axis.legend(fontsize=8)
    fig.suptitle("Final-test recall by draft-round group")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "04_round_group_recall.png", dpi=160, bbox_inches="tight"
    )
    plt.close(fig)


def plot_college_increment_intervals(differences: pd.DataFrame) -> None:
    """展示大学样本三个预先约定差值的近似 95% 成簇 bootstrap 区间。"""
    comparisons = [
        "age_increment",
        "college_increment_primary",
        "college_vs_simplest",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    for axis, metric in zip(axes, BOOTSTRAP_METRICS):
        current = differences.loc[
            differences["sample"].eq("college")
            & differences["comparison"].isin(comparisons)
            & differences["metric"].eq(metric)
        ].set_index("comparison").loc[comparisons]
        observed = current[
            "observed_difference_candidate_minus_reference"
        ].to_numpy()
        lower = current["ci_lower_95"].to_numpy()
        upper = current["ci_upper_95"].to_numpy()
        positions = np.arange(len(comparisons))
        axis.errorbar(
            positions,
            observed,
            yerr=np.vstack([observed - lower, upper - observed]),
            fmt="o",
            capsize=5,
            linewidth=2,
        )
        axis.axhline(0, color="black", linestyle="--", linewidth=1)
        axis.set_xticks(positions, ["Age", "College vs age", "College vs simplest"])
        axis.set_title(metric)
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "College-sample paired differences: draft-class cluster bootstrap 95% intervals"
    )
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "05_college_increment_intervals.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_csv(frame: pd.DataFrame, filename: str) -> None:
    """统一保存结果表。"""
    frame.to_csv(OUTPUT_DIR / filename, index=False, float_format="%.6f")


def main() -> None:
    (
        development_split,
        cv_metrics,
        validation_metrics,
        test_metrics,
        test_predictions,
    ) = load_inputs()
    enriched = enrich_predictions(test_predictions)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    period_metrics = make_period_metrics(
        development_split, cv_metrics, validation_metrics, test_metrics
    )
    yearly_metrics = make_yearly_metrics(enriched)
    round_metrics = make_round_group_metrics(enriched)
    late_successes = make_late_round_successes(enriched)
    bootstrap_models, bootstrap_differences = make_bootstrap_tables(enriched)

    save_csv(period_metrics, "period_metrics.csv")
    save_csv(yearly_metrics, "test_yearly_metrics.csv")
    save_csv(round_metrics, "test_round_group_metrics.csv")
    save_csv(late_successes, "late_round_successes.csv")
    save_csv(bootstrap_models, "bootstrap_model_metrics.csv")
    save_csv(bootstrap_differences, "bootstrap_incremental_comparisons.csv")

    plot_period_metric(
        period_metrics,
        "roc_auc",
        "01_period_roc_auc.png",
        "Locked-model ROC AUC across development, validation, and final test",
    )
    plot_period_metric(
        period_metrics,
        "average_precision",
        "02_period_average_precision.png",
        "Locked-model average precision across development, validation, and final test",
    )
    plot_yearly_roc_auc(yearly_metrics)
    plot_round_recall(round_metrics)
    plot_college_increment_intervals(bootstrap_differences)

    print("锁定模型的稳定性和不确定性分析已完成；未重新训练或调参。")
    print("\n三个时期的 ROC AUC：")
    print(
        period_metrics[
            ["sample", "model", "period", "players", "roc_auc"]
        ].round(3).to_string(index=False)
    )
    print("\n大学主要增量的按届成簇 bootstrap 近似区间：")
    primary = bootstrap_differences.loc[
        bootstrap_differences["comparison"].eq("college_increment_primary")
    ]
    print(
        primary[
            [
                "metric",
                "observed_difference_candidate_minus_reference",
                "ci_lower_95",
                "ci_upper_95",
                "ci_contains_zero",
                "valid_resamples",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(f"\n第 3 轮及以后成功球员记录：{len(late_successes)} 条（base／college 分开）")
    print("注意：测试只有 5 个届别簇，bootstrap 区间是近似不确定性描述，不是显著性证明。")
    print("分届、轮次和晚轮案例不得再用于改特征或挑模型。")
    print(f"结果表和图片目录：{OUTPUT_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
