"""检查最终大学建模样本，并生成特征分布和成功对比图。

运行方式：在 PyCharm 中右键本文件，选择 Run 'explore_model_data'。
运行前：先成功运行 finalize_college_sample.py。
首次运行需要安装 matplotlib：python -m pip install matplotlib

输入：data/processed/trial_college_model_sample.csv
输出：reports/eda/feature_data_quality.csv
      reports/eda/class_summary.csv
      reports/eda/success_feature_comparison.csv
      reports/eda/feature_correlations.csv
      reports/eda/player_missing_features.csv
      reports/eda/01_class_balance.png
      reports/eda/02_feature_distributions.png
      reports/eda/03_success_boxplots.png

重要原则：
1. 只读取最终大学建模样本，不修改原始数据或建模样本。
2. NFL 前三年的逐季统计不参与特征检查，避免把答案当成预测因素。
3. success_500 是唯一结果标签：前三年至少一季接球 500 码即为 1。
4. 缺失值不自动填补，IQR 异常值只标记、不自动删除。
5. 相关性只用于初步观察，不代表因果，也不等于最终模型的重要度。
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
        "缺少绘图库 matplotlib。请在 PyCharm 的 Terminal 中运行：\n"
        "python -m pip install matplotlib\n"
        "安装完成后，再重新运行本脚本。"
    ) from error

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "trial_college_model_sample.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "reports" / "eda"

# 只使用选秀时已经知道的信息；NFL 逐季数据不在此列表中。
FEATURE_COLUMNS = [
    "draft_pick",
    "age_at_draft",
    "combine_height_inches",
    "combine_weight",
    "forty_yard_dash",
    "bench_press",
    "vertical_jump",
    "broad_jump",
    "three_cone",
    "shuttle",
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

# 选六项容易解释的核心指标画图；完整指标仍全部写入 CSV 检查表。
CHART_FEATURES = [
    "forty_yard_dash",
    "vertical_jump",
    "broad_jump",
    "college_last_receiving_yards",
    "college_career_receiving_yards",
    "college_last_team_yards_share",
]

COLORS = {0: "#D55E00", 1: "#009E73"}
CLASS_NAMES = {0: "Not successful", 1: "Successful"}


def require_columns(frame: pd.DataFrame, required: set[str]) -> None:
    """输入缺少必要字段时立即停止。"""
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"最终大学建模样本缺少字段：{missing}")


def height_to_inches(value: object) -> float:
    """把 Combine 的 6-2 身高格式转换成 68 英寸；异常格式保留为缺失。"""
    if value is None or pd.isna(value):
        return float("nan")
    match = re.fullmatch(r"\s*(\d+)-(\d+)\s*", str(value))
    if not match:
        return float("nan")
    feet, inches = (int(part) for part in match.groups())
    if inches >= 12:
        return float("nan")
    return float(feet * 12 + inches)


def read_sample() -> pd.DataFrame:
    """读取样本，核对主键和标签，并转换建模特征的数据类型。"""
    sample = pd.read_csv(INPUT_PATH, low_memory=False)
    require_columns(
        sample,
        {
            "draft_season",
            "draft_pick",
            "player_name",
            "pfr_player_id",
            "success_500",
            "college_features_ready",
            "combine_height",
            *FEATURE_COLUMNS,
        }
        - {"combine_height_inches"},
    )
    if sample.empty:
        raise ValueError("最终大学建模样本为空")
    if sample.duplicated(["draft_season", "draft_pick"]).any():
        raise ValueError("样本中存在重复的选秀年份和顺位")

    sample["success_500"] = pd.to_numeric(
        sample["success_500"], errors="raise"
    ).astype(int)
    if sample["success_500"].isna().any():
        raise ValueError("样本中仍有缺失的成功标签")
    if not sample["success_500"].isin([0, 1]).all():
        raise ValueError("success_500 只能取 0 或 1")
    if sample["success_500"].nunique() != 2:
        raise ValueError("成功和未成功两类必须同时存在，才能进行对比")

    ready = sample["college_features_ready"].astype("string").str.lower()
    if not ready.eq("true").all():
        raise ValueError("最终样本中出现大学特征未准备完成的球员")

    sample["combine_height_inches"] = sample["combine_height"].map(
        height_to_inches
    )
    for column in FEATURE_COLUMNS:
        sample[column] = pd.to_numeric(sample[column], errors="coerce")
    return sample


def make_class_summary(sample: pd.DataFrame) -> pd.DataFrame:
    """按选秀年份统计成功人数，并在末尾增加全体合计。"""
    rows = []
    for season in sorted(sample["draft_season"].unique()):
        group = sample.loc[sample["draft_season"].eq(season)]
        successes = int(group["success_500"].sum())
        rows.append(
            {
                "draft_season": str(season),
                "players": len(group),
                "success_500": successes,
                "not_success_500": len(group) - successes,
                "success_rate": successes / len(group),
            }
        )

    successes = int(sample["success_500"].sum())
    rows.append(
        {
            "draft_season": "ALL",
            "players": len(sample),
            "success_500": successes,
            "not_success_500": len(sample) - successes,
            "success_rate": successes / len(sample),
        }
    )
    return pd.DataFrame(rows)


def make_quality_table(sample: pd.DataFrame) -> pd.DataFrame:
    """计算每项特征的缺失、分布和 IQR 异常值数量。"""
    rows = []
    total = len(sample)
    for feature in FEATURE_COLUMNS:
        values = sample[feature].dropna()
        if values.empty:
            rows.append(
                {
                    "feature": feature,
                    "non_missing": 0,
                    "missing": total,
                    "missing_pct": 100.0,
                    "unique_values": 0,
                }
            )
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outliers = values.lt(lower_bound) | values.gt(upper_bound)
        rows.append(
            {
                "feature": feature,
                "non_missing": len(values),
                "missing": total - len(values),
                "missing_pct": (total - len(values)) / total * 100,
                "unique_values": values.nunique(),
                "min": values.min(),
                "p25": q1,
                "median": values.median(),
                "p75": q3,
                "max": values.max(),
                "mean": values.mean(),
                "std": values.std(),
                "iqr_outlier_count": int(outliers.sum()),
            }
        )
    return pd.DataFrame(rows)


def make_success_comparison(sample: pd.DataFrame) -> pd.DataFrame:
    """分别计算成功组和未成功组的均值与中位数。"""
    rows = []
    for feature in FEATURE_COLUMNS:
        row = {"feature": feature}
        group_stats = {}
        for label in [0, 1]:
            values = sample.loc[sample["success_500"].eq(label), feature].dropna()
            prefix = "success" if label == 1 else "not_success"
            row[f"{prefix}_count"] = len(values)
            row[f"{prefix}_mean"] = values.mean()
            row[f"{prefix}_median"] = values.median()
            group_stats[label] = values

        row["mean_difference_success_minus_not"] = (
            group_stats[1].mean() - group_stats[0].mean()
        )
        row["median_difference_success_minus_not"] = (
            group_stats[1].median() - group_stats[0].median()
        )
        rows.append(row)
    return pd.DataFrame(rows)


def make_correlation_table(sample: pd.DataFrame) -> pd.DataFrame:
    """使用成对完整数据计算特征与二元成功标签的 Pearson 相关性。"""
    rows = []
    for feature in FEATURE_COLUMNS:
        paired = sample[[feature, "success_500"]].dropna()
        correlation = float("nan")
        if len(paired) >= 3 and paired[feature].nunique() > 1:
            correlation = paired[feature].corr(paired["success_500"])
        rows.append(
            {
                "feature": feature,
                "paired_players": len(paired),
                "pearson_with_success": correlation,
                "absolute_correlation": abs(correlation),
            }
        )
    return pd.DataFrame(rows).sort_values(
        "absolute_correlation", ascending=False, na_position="last"
    )


def make_player_missing_table(sample: pd.DataFrame) -> pd.DataFrame:
    """列出每名球员缺少哪些特征，便于后续决定补值或选择特征。"""
    rows = []
    for row in sample.itertuples(index=False):
        missing = [
            feature
            for feature in FEATURE_COLUMNS
            if pd.isna(getattr(row, feature))
        ]
        if missing:
            rows.append(
                {
                    "draft_season": row.draft_season,
                    "draft_pick": row.draft_pick,
                    "player_name": row.player_name,
                    "pfr_player_id": row.pfr_player_id,
                    "missing_feature_count": len(missing),
                    "missing_features": ";".join(missing),
                }
            )
    return pd.DataFrame(rows)


def plot_class_balance(sample: pd.DataFrame, summary: pd.DataFrame) -> None:
    """画出全体类别数量以及各年份成功／未成功人数。"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    overall = summary.loc[summary["draft_season"].eq("ALL")].iloc[0]
    counts = [overall["not_success_500"], overall["success_500"]]
    bars = axes[0].bar(
        [CLASS_NAMES[0], CLASS_NAMES[1]],
        counts,
        color=[COLORS[0], COLORS[1]],
    )
    axes[0].set_title("Overall class balance")
    axes[0].set_ylabel("Players")
    axes[0].bar_label(bars, padding=3)

    yearly = summary.loc[~summary["draft_season"].eq("ALL")]
    years = yearly["draft_season"].tolist()
    successes = yearly["success_500"].to_numpy()
    failures = yearly["not_success_500"].to_numpy()
    axes[1].bar(years, failures, label=CLASS_NAMES[0], color=COLORS[0])
    axes[1].bar(
        years,
        successes,
        bottom=failures,
        label=CLASS_NAMES[1],
        color=COLORS[1],
    )
    axes[1].set_title("Class balance by draft class")
    axes[1].set_xlabel("Draft season")
    axes[1].set_ylabel("Players")
    axes[1].legend()

    fig.suptitle("NFL WR success defined as 500+ receiving yards in any of first 3 seasons")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_class_balance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_distributions(sample: pd.DataFrame) -> None:
    """用直方图对比两类球员的六项核心特征分布。"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for axis, feature in zip(axes.flat, CHART_FEATURES):
        all_values = sample[feature].dropna()
        if all_values.empty:
            axis.text(0.5, 0.5, "No data", ha="center", va="center")
            axis.set_title(feature)
            continue

        bins = np.histogram_bin_edges(all_values, bins=10)
        for label in [0, 1]:
            values = sample.loc[sample["success_500"].eq(label), feature].dropna()
            axis.hist(
                values,
                bins=bins,
                alpha=0.55,
                label=CLASS_NAMES[label],
                color=COLORS[label],
            )
        axis.set_title(feature)
        axis.set_ylabel("Players")
        axis.legend(fontsize=8)

    fig.suptitle("Feature distributions by NFL outcome (missing values omitted)")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "02_feature_distributions.png", dpi=160, bbox_inches="tight"
    )
    plt.close(fig)


def plot_boxplots(sample: pd.DataFrame) -> None:
    """用箱线图中位数、离散程度和离群点对比两类球员。"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for axis, feature in zip(axes.flat, CHART_FEATURES):
        groups = [
            sample.loc[sample["success_500"].eq(label), feature].dropna()
            for label in [0, 1]
        ]
        if any(group.empty for group in groups):
            axis.text(0.5, 0.5, "Insufficient data", ha="center", va="center")
            axis.set_title(feature)
            continue

        boxplot = axis.boxplot(
            groups,
            tick_labels=[CLASS_NAMES[0], CLASS_NAMES[1]],
            patch_artist=True,
        )
        for patch, label in zip(boxplot["boxes"], [0, 1]):
            patch.set_facecolor(COLORS[label])
            patch.set_alpha(0.65)
        axis.set_title(feature)

    fig.suptitle("Successful vs. not successful: feature boxplots")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_success_boxplots.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_csv(frame: pd.DataFrame, filename: str) -> None:
    """统一保存 CSV，并保留足够的小数位供后续核查。"""
    frame.to_csv(OUTPUT_DIR / filename, index=False, float_format="%.6f")


def main() -> None:
    sample = read_sample()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    class_summary = make_class_summary(sample)
    quality = make_quality_table(sample)
    comparison = make_success_comparison(sample)
    correlations = make_correlation_table(sample)
    player_missing = make_player_missing_table(sample)

    save_csv(quality, "feature_data_quality.csv")
    save_csv(class_summary, "class_summary.csv")
    save_csv(comparison, "success_feature_comparison.csv")
    save_csv(correlations, "feature_correlations.csv")
    save_csv(player_missing, "player_missing_features.csv")

    plot_class_balance(sample, class_summary)
    plot_distributions(sample)
    plot_boxplots(sample)

    overall = class_summary.loc[class_summary["draft_season"].eq("ALL")].iloc[0]
    print("数据检查与可视化已完成")
    print(f"建模球员：{len(sample)} 人")
    print(f"成功：{int(overall['success_500'])} 人")
    print(f"未成功：{int(overall['not_success_500'])} 人")
    print(f"成功率：{overall['success_rate']:.1%}")
    print(f"至少缺少一项特征的球员：{len(player_missing)} 人")

    print("\n缺失比例最高的特征：")
    missing_view = quality.sort_values("missing_pct", ascending=False).head(10)
    print(missing_view[["feature", "non_missing", "missing", "missing_pct"]].to_string(index=False))

    print("\n与成功标签线性相关性绝对值最高的特征（仅供初步观察）：")
    print(
        correlations[["feature", "paired_players", "pearson_with_success"]]
        .head(10)
        .to_string(index=False)
    )

    print("\n注意：相关性不代表因果；异常值没有被删除，缺失值没有被填补。")
    print(f"检查表和图片目录：{OUTPUT_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
