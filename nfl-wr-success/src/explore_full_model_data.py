"""检查全量时间划分，并生成不触碰最终测试标签关系的全量 EDA。

运行方式：在 PyCharm 中右键本文件，选择 Run 'explore_full_model_data'。
运行前：成功运行 prepare_full_modeling.py。

输入：data/processed/full_base_modeling.csv
      data/processed/full_college_modeling.csv
输出目录：reports/full_eda/

输出表：
- split_class_summary.csv：两套样本在 train／validation／test 的类别构成。
- yearly_class_summary.csv：两套样本逐届人数与类别构成。
- train_feature_data_quality.csv：仅用训练期计算缺失、分布和 IQR 异常值。
- train_success_feature_comparison.csv：仅用训练期比较成功与未成功组。
- train_feature_correlations.csv：仅用训练期计算 Pearson／Spearman 相关性。
- train_player_missing_features.csv：训练期每名球员的特征缺失清单。

输出图：
- 01_split_class_balance.png
- 02_yearly_success_rate.png
- 03_train_base_feature_distributions.png
- 04_train_college_success_boxplots.png
- 05_train_missingness.png

重要原则：
1. 不修改输入，不补缺失值，不删除异常值，不训练模型。
2. 类别数量用于样本完整性描述；特征与成功的关系只探索训练期。
3. 不用验证期或测试期的标签关系挑特征、调参数或选择模型。
4. 大学样本与基础样本分开报告；样本量不同，不直接解释成大学特征效果。
5. 相关性只是初步描述，不代表因果，也不等于模型重要度。
"""

from __future__ import annotations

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

from add_college_features import KEYS, require_columns
from prepare_full_modeling import (
    BASE_FEATURES,
    COLLEGE_FEATURES,
    EXPECTED_SPLIT_COUNTS,
    SPLIT_WINDOWS,
    assign_split,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
BASE_INPUT_PATH = PROCESSED_DIR / "full_base_modeling.csv"
COLLEGE_INPUT_PATH = PROCESSED_DIR / "full_college_modeling.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "full_eda"

SPLIT_ORDER = list(SPLIT_WINDOWS)
COLORS = {0: "#D55E00", 1: "#009E73"}
SPLIT_COLORS = {"train": "#0072B2", "validation": "#E69F00", "test": "#CC79A7"}
CLASS_NAMES = {0: "Not successful", 1: "Successful"}
SAMPLE_TITLES = {"base": "Base sample", "college": "College sample"}

BASE_CHART_FEATURES = [
    "draft_pick",
    "age_at_draft",
    "combine_height_inches",
    "combine_weight",
    "forty_yard_dash",
    "bench_press",
    "vertical_jump",
    "broad_jump",
    "three_cone",
]
COLLEGE_CHART_FEATURES = [
    "draft_pick",
    "forty_yard_dash",
    "college_last_receptions",
    "college_last_receiving_yards",
    "college_last_team_yards_share",
    "college_career_seasons",
    "college_career_receptions",
    "college_career_receiving_yards",
    "college_career_yards_per_reception",
]


def read_sample(path: Path, sample_kind: str, features: list[str]) -> pd.DataFrame:
    """读取建模表，核对主键、时间划分、标签和数值特征。"""
    sample = pd.read_csv(
        path,
        dtype={"pfr_player_id": "string", "gsis_id": "string"},
        low_memory=False,
    )
    required = {
        "player_name",
        "pfr_player_id",
        "time_split",
        "success_500",
        *features,
    }
    if sample_kind == "college":
        required.add("college_features_ready")
    require_columns(sample, required, f"{sample_kind} 全量 EDA 输入")

    expected_total = 541 if sample_kind == "base" else 378
    if len(sample) != expected_total:
        raise ValueError(
            f"{sample_kind} 样本应为 {expected_total} 人，实际为 {len(sample)} 人"
        )
    if sample.duplicated(KEYS).any():
        raise ValueError(f"{sample_kind} 样本存在重复的选秀年份和顺位")

    sample["draft_season"] = pd.to_numeric(
        sample["draft_season"], errors="raise"
    ).astype(int)
    sample["success_500"] = pd.to_numeric(
        sample["success_500"], errors="raise"
    ).astype(int)
    if not sample["success_500"].isin([0, 1]).all():
        raise ValueError(f"{sample_kind} 的 success_500 只能取 0 或 1")
    for feature in features:
        sample[feature] = pd.to_numeric(sample[feature], errors="raise")

    expected_split = sample["draft_season"].map(assign_split)
    if not sample["time_split"].equals(expected_split):
        raise ValueError(f"{sample_kind} 样本的 time_split 与选秀年份边界不一致")
    actual_counts = sample["time_split"].value_counts().to_dict()
    if actual_counts != EXPECTED_SPLIT_COUNTS[sample_kind]:
        raise ValueError(
            f"{sample_kind} 时间划分人数异常：{actual_counts}；"
            f"预期为 {EXPECTED_SPLIT_COUNTS[sample_kind]}"
        )

    if sample_kind == "college":
        ready = (
            sample["college_features_ready"]
            .astype("string")
            .str.strip()
            .str.lower()
        )
        if not ready.eq("true").all():
            raise ValueError("大学样本中混入了大学特征未准备完成的球员")
        if sample[COLLEGE_FEATURES].isna().any().any():
            raise ValueError("大学样本仍有缺失大学特征；EDA 不会将其填 0")

    return sample.sort_values(KEYS).reset_index(drop=True)


def validate_college_subset(base: pd.DataFrame, college: pd.DataFrame) -> None:
    """确认大学样本仍是基础样本的同一身份子集。"""
    checked = college[KEYS + ["pfr_player_id"]].merge(
        base[KEYS + ["pfr_player_id"]],
        on=KEYS,
        how="left",
        validate="one_to_one",
        suffixes=("_college", "_base"),
        indicator=True,
    )
    if checked["_merge"].ne("both").any():
        raise ValueError("大学样本中存在不属于基础样本的球员")
    mismatch = checked["pfr_player_id_college"].fillna("").ne(
        checked["pfr_player_id_base"].fillna("")
    )
    if mismatch.any():
        raise ValueError("大学样本与基础样本的 PFR 编号不一致")


def make_split_summary(samples: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """描述两套样本各时间区间的人数和标签构成。"""
    rows = []
    for sample_kind, sample in samples.items():
        for split in SPLIT_ORDER:
            group = sample.loc[sample["time_split"].eq(split)]
            successes = int(group["success_500"].sum())
            rows.append(
                {
                    "sample": sample_kind,
                    "split": split,
                    "split_window": SPLIT_WINDOWS[split],
                    "players": len(group),
                    "success_500": successes,
                    "not_success_500": len(group) - successes,
                    "success_rate": successes / len(group),
                }
            )
    return pd.DataFrame(rows)


def make_yearly_summary(samples: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """逐届描述样本人数和标签构成，不计算任何特征关系。"""
    rows = []
    for sample_kind, sample in samples.items():
        for season in sorted(sample["draft_season"].unique()):
            group = sample.loc[sample["draft_season"].eq(season)]
            successes = int(group["success_500"].sum())
            rows.append(
                {
                    "sample": sample_kind,
                    "draft_season": season,
                    "time_split": group["time_split"].iloc[0],
                    "players": len(group),
                    "success_500": successes,
                    "not_success_500": len(group) - successes,
                    "success_rate": successes / len(group),
                }
            )
    return pd.DataFrame(rows)


def make_quality_table(samples: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """只在训练期计算每项特征的缺失、分布和 IQR 异常值。"""
    rows = []
    for sample_kind, sample in samples.items():
        train = sample.loc[sample["time_split"].eq("train")]
        for feature in BASE_FEATURES + (
            COLLEGE_FEATURES if sample_kind == "college" else []
        ):
            values = train[feature].dropna()
            row = {
                "sample": sample_kind,
                "feature": feature,
                "train_players": len(train),
                "non_missing": len(values),
                "missing": len(train) - len(values),
                "missing_pct": (len(train) - len(values)) / len(train) * 100,
                "unique_values": values.nunique(),
            }
            if values.empty:
                row.update(
                    {
                        "min": float("nan"),
                        "p25": float("nan"),
                        "median": float("nan"),
                        "p75": float("nan"),
                        "max": float("nan"),
                        "mean": float("nan"),
                        "std": float("nan"),
                        "iqr_outlier_count": 0,
                    }
                )
            else:
                q1 = values.quantile(0.25)
                q3 = values.quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                outliers = values.lt(lower_bound) | values.gt(upper_bound)
                row.update(
                    {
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
            rows.append(row)
    return pd.DataFrame(rows)


def make_success_comparison(samples: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """只在训练期分别计算成功组和未成功组的均值与中位数。"""
    rows = []
    for sample_kind, sample in samples.items():
        train = sample.loc[sample["time_split"].eq("train")]
        for feature in BASE_FEATURES + (
            COLLEGE_FEATURES if sample_kind == "college" else []
        ):
            row = {"sample": sample_kind, "feature": feature}
            group_stats = {}
            for label in [0, 1]:
                values = train.loc[train["success_500"].eq(label), feature].dropna()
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


def make_correlation_table(samples: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """只在训练期用成对完整数据计算两种描述性相关性。"""
    rows = []
    for sample_kind, sample in samples.items():
        train = sample.loc[sample["time_split"].eq("train")]
        for feature in BASE_FEATURES + (
            COLLEGE_FEATURES if sample_kind == "college" else []
        ):
            paired = train[[feature, "success_500"]].dropna()
            pearson = float("nan")
            spearman = float("nan")
            if len(paired) >= 3 and paired[feature].nunique() > 1:
                pearson = paired[feature].corr(paired["success_500"])
                spearman = paired[feature].corr(
                    paired["success_500"], method="spearman"
                )
            rows.append(
                {
                    "sample": sample_kind,
                    "feature": feature,
                    "paired_train_players": len(paired),
                    "pearson_with_success": pearson,
                    "spearman_with_success": spearman,
                    "absolute_spearman": abs(spearman),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["sample", "absolute_spearman"],
        ascending=[True, False],
        na_position="last",
    )


def make_player_missing_table(samples: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """列出训练期每名球员缺少哪些特征，便于后续确定建模方案。"""
    rows = []
    for sample_kind, sample in samples.items():
        features = BASE_FEATURES + (
            COLLEGE_FEATURES if sample_kind == "college" else []
        )
        train = sample.loc[sample["time_split"].eq("train")]
        for row in train.itertuples(index=False):
            missing = [feature for feature in features if pd.isna(getattr(row, feature))]
            if missing:
                rows.append(
                    {
                        "sample": sample_kind,
                        "draft_season": row.draft_season,
                        "draft_pick": row.draft_pick,
                        "player_name": row.player_name,
                        "pfr_player_id": row.pfr_player_id,
                        "missing_feature_count": len(missing),
                        "missing_features": ";".join(missing),
                    }
                )
    return pd.DataFrame(rows)


def plot_split_class_balance(summary: pd.DataFrame) -> None:
    """画出两套样本在三个时间区间的成功／未成功人数。"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for axis, sample_kind in zip(axes, ["base", "college"]):
        current = summary.loc[summary["sample"].eq(sample_kind)].set_index("split")
        failures = current.loc[SPLIT_ORDER, "not_success_500"].to_numpy()
        successes = current.loc[SPLIT_ORDER, "success_500"].to_numpy()
        axis.bar(SPLIT_ORDER, failures, label=CLASS_NAMES[0], color=COLORS[0])
        axis.bar(
            SPLIT_ORDER,
            successes,
            bottom=failures,
            label=CLASS_NAMES[1],
            color=COLORS[1],
        )
        for index, split in enumerate(SPLIT_ORDER):
            total = failures[index] + successes[index]
            rate = successes[index] / total
            axis.text(index, total + 4, f"{rate:.1%}", ha="center", fontsize=9)
        axis.set_title(SAMPLE_TITLES[sample_kind])
        axis.set_ylabel("Players")
        axis.set_ylim(0, max(failures + successes) * 1.16)
        axis.legend(fontsize=8)
    fig.suptitle("Class balance by fixed time split (labels above bars show success rate)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_split_class_balance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_yearly_success_rate(yearly: pd.DataFrame) -> None:
    """逐届展示类别构成变化；不把该图用于特征或模型选择。"""
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    for axis, sample_kind in zip(axes, ["base", "college"]):
        current = yearly.loc[yearly["sample"].eq(sample_kind)]
        for split in SPLIT_ORDER:
            group = current.loc[current["time_split"].eq(split)].sort_values(
                "draft_season"
            )
            axis.plot(
                group["draft_season"],
                group["success_rate"],
                marker="o",
                label=split,
                color=SPLIT_COLORS[split],
            )
        axis.set_title(SAMPLE_TITLES[sample_kind])
        axis.set_ylabel("Success rate")
        axis.set_ylim(0, 1)
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    axes[-1].set_xlabel("Draft season")
    axes[-1].set_xticks(range(2005, 2024))
    fig.suptitle("Yearly success rates: descriptive sample overview, not model selection")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_yearly_success_rate.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_base_distributions(base: pd.DataFrame) -> None:
    """仅用训练期基础样本，按结果画出九项特征的分布。"""
    train = base.loc[base["time_split"].eq("train")]
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    for axis, feature in zip(axes.flat, BASE_CHART_FEATURES):
        all_values = train[feature].dropna()
        if all_values.empty:
            axis.text(0.5, 0.5, "No data", ha="center", va="center")
            axis.set_title(feature)
            continue
        bins = np.histogram_bin_edges(all_values, bins=10)
        for label in [0, 1]:
            values = train.loc[train["success_500"].eq(label), feature].dropna()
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
    fig.suptitle("Training-period base features by NFL outcome (missing values omitted)")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "03_train_base_feature_distributions.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_college_boxplots(college: pd.DataFrame) -> None:
    """仅用训练期大学样本，对比两类球员的核心指标箱线图。"""
    train = college.loc[college["time_split"].eq("train")]
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    for axis, feature in zip(axes.flat, COLLEGE_CHART_FEATURES):
        groups = [
            train.loc[train["success_500"].eq(label), feature].dropna()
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
    fig.suptitle("Training-period college sample: successful vs. not successful")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "04_train_college_success_boxplots.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_train_missingness(quality: pd.DataFrame) -> None:
    """比较两套训练样本的特征缺失比例，不做任何填补。"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 9))
    for axis, sample_kind in zip(axes, ["base", "college"]):
        current = quality.loc[quality["sample"].eq(sample_kind)].sort_values(
            "missing_pct"
        )
        axis.barh(current["feature"], current["missing_pct"], color="#0072B2")
        axis.set_title(f"{SAMPLE_TITLES[sample_kind]} — training period")
        axis.set_xlabel("Missing values (%)")
        axis.set_xlim(0, 100)
        axis.grid(axis="x", alpha=0.25)
    fig.suptitle("Training-period feature missingness (no imputation performed)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_train_missingness.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_csv(frame: pd.DataFrame, filename: str) -> None:
    """统一保存 CSV，并保留足够的小数位供后续核查。"""
    frame.to_csv(OUTPUT_DIR / filename, index=False, float_format="%.6f")


def main() -> None:
    base = read_sample(BASE_INPUT_PATH, "base", BASE_FEATURES)
    college = read_sample(COLLEGE_INPUT_PATH, "college", BASE_FEATURES + COLLEGE_FEATURES)
    validate_college_subset(base, college)
    samples = {"base": base, "college": college}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    split_summary = make_split_summary(samples)
    yearly_summary = make_yearly_summary(samples)
    quality = make_quality_table(samples)
    comparison = make_success_comparison(samples)
    correlations = make_correlation_table(samples)
    player_missing = make_player_missing_table(samples)

    save_csv(split_summary, "split_class_summary.csv")
    save_csv(yearly_summary, "yearly_class_summary.csv")
    save_csv(quality, "train_feature_data_quality.csv")
    save_csv(comparison, "train_success_feature_comparison.csv")
    save_csv(correlations, "train_feature_correlations.csv")
    save_csv(player_missing, "train_player_missing_features.csv")

    plot_split_class_balance(split_summary)
    plot_yearly_success_rate(yearly_summary)
    plot_base_distributions(base)
    plot_college_boxplots(college)
    plot_train_missingness(quality)

    print("全量时间划分与训练期 EDA 已完成")
    print(f"基础样本：{len(base)} 人；大学样本：{len(college)} 人")
    print("\n时间划分与类别构成：")
    print(split_summary.round({"success_rate": 4}).to_string(index=False))

    print("\n训练期缺失比例最高的基础特征：")
    base_missing = quality.loc[quality["sample"].eq("base")].sort_values(
        "missing_pct", ascending=False
    )
    print(
        base_missing[["feature", "non_missing", "missing", "missing_pct"]]
        .head(10)
        .to_string(index=False)
    )

    print("\n训练期与成功标签 Spearman 相关性绝对值最高的大学样本特征：")
    college_correlations = correlations.loc[correlations["sample"].eq("college")]
    print(
        college_correlations[
            ["feature", "paired_train_players", "spearman_with_success"]
        ]
        .head(10)
        .to_string(index=False)
    )

    print(f"\n训练期至少缺少一项特征的记录：{len(player_missing)} 条")
    print("注意：未补值、未删异常值、未训练模型；相关性不代表因果。")
    print("特征与成功的关系只使用训练期，未用于验证期或最终测试期调参。")
    print(f"检查表和图片目录：{OUTPUT_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
