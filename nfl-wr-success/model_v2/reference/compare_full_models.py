"""全量外接手模型的开发期比较：按届交叉验证＋2016—2018 验证期。

运行方式：在 PyCharm 中右键本文件，选择 Run 'compare_full_models'。
运行前：成功运行 prepare_full_modeling.py 和 explore_full_model_data.py。

本脚本只用于方案开发，不做最终测试：
- train：2005—2015；按选秀届别进行固定 5 折 GroupKFold。
- validation：2016—2018；只用于比较和选择方案。
- test：2019—2023；本脚本不计算、不展示其预测或指标。
- 看完本结果并锁定方案后，再另写／另运行一次性最终测试步骤。

比较问题：
1. 541 人基础样本：选秀顺位、年龄、低缺失核心 Combine、全部 Combine。
2. 378 人大学样本：在完全相同球员和相同折上重算基础方案，再加入大学特征。
3. 大学增量的主要比较是 draft_age 对 draft_college；不能把 541 人与 378 人
   的分数差直接解释为大学特征效果。

所有逻辑回归固定 C=1.0、L2、lbfgs，不在测试集调参。中位数补值、缺失指示
和标准化都在每个训练折或完整训练集内部拟合。分类阈值固定为 0.5。
输入允许 NaN 但拒绝正负无穷；任何数值 RuntimeWarning 都会带模型和折号报错。
脚本先用单位矩阵检查 Apple Accelerate 的虚假 matmul 警告；当前 Python 3.9
环境如触发该检查，请先运行 ./.venv/bin/python -m pip install --no-deps numpy==1.26.4。

输出目录：reports/full_models/development/
- data_split_summary.csv
- model_features.csv
- cv_fold_metrics.csv
- cv_metrics.csv
- train_oof_predictions.csv
- validation_metrics.csv
- validation_predictions.csv
- model_coefficients.csv
- 01_cv_roc_auc.png
- 02_validation_metric_comparison.png
- 03_validation_roc_curves.png
- 04_validation_pr_curves.png
"""

from __future__ import annotations

from pathlib import Path
import warnings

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
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_auc_score,
        roc_curve,
    )
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError as error:
    raise SystemExit(
        "缺少建模库 scikit-learn。请在 src 目录的 PyCharm Terminal 中运行：\n"
        "./.venv/bin/python -m pip install scikit-learn\n"
        "安装完成后，再重新运行本脚本。"
    ) from error

from add_college_features import KEYS, require_columns
from prepare_full_modeling import (
    COLLEGE_FEATURES,
    EXPECTED_SPLIT_COUNTS,
    assign_split,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
BASE_INPUT_PATH = PROCESSED_DIR / "full_base_modeling.csv"
COLLEGE_INPUT_PATH = PROCESSED_DIR / "full_college_modeling.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "full_models" / "development"

CORE_COMBINE_FEATURES = [
    "combine_height_inches",
    "combine_weight",
    "forty_yard_dash",
]
ALL_COMBINE_FEATURES = CORE_COMBINE_FEATURES + [
    "bench_press",
    "vertical_jump",
    "broad_jump",
    "three_cone",
    "shuttle",
]
DRAFT_AGE_FEATURES = ["draft_pick", "age_at_draft"]

BASE_MODEL_FEATURES = {
    "majority": [],
    "draft_only": ["draft_pick"],
    "draft_age": DRAFT_AGE_FEATURES,
    "draft_combine_core": DRAFT_AGE_FEATURES + CORE_COMBINE_FEATURES,
    "draft_combine_all": DRAFT_AGE_FEATURES + ALL_COMBINE_FEATURES,
}
COLLEGE_MODEL_FEATURES = {
    **BASE_MODEL_FEATURES,
    "draft_college": DRAFT_AGE_FEATURES + COLLEGE_FEATURES,
    "draft_college_combine_core": (
        DRAFT_AGE_FEATURES + CORE_COMBINE_FEATURES + COLLEGE_FEATURES
    ),
}
MODEL_FEATURES_BY_SAMPLE = {
    "base": BASE_MODEL_FEATURES,
    "college": COLLEGE_MODEL_FEATURES,
}
DISPLAY_NAMES = {
    "majority": "Majority",
    "draft_only": "Draft pick",
    "draft_age": "Draft + age",
    "draft_combine_core": "Draft + age + core Combine",
    "draft_combine_all": "Draft + age + all Combine",
    "draft_college": "Draft + age + college",
    "draft_college_combine_core": "Draft + age + core Combine + college",
}
COLORS = {
    "majority": "#7F7F7F",
    "draft_only": "#4C78A8",
    "draft_age": "#72B7B2",
    "draft_combine_core": "#F58518",
    "draft_combine_all": "#E45756",
    "draft_college": "#54A24B",
    "draft_college_combine_core": "#B279A2",
}
METRIC_NAMES = [
    "roc_auc",
    "average_precision",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "brier_score",
]


def read_sample(path: Path, sample_kind: str) -> pd.DataFrame:
    """读取并核对建模输入；测试期只保留为隔离行，不参与任何评估。"""
    sample = pd.read_csv(
        path,
        dtype={"pfr_player_id": "string", "gsis_id": "string"},
        low_memory=False,
    )
    features = sorted(
        {
            feature
            for model_features in MODEL_FEATURES_BY_SAMPLE[sample_kind].values()
            for feature in model_features
        }
    )
    required = {
        "draft_season",
        "player_name",
        "pfr_player_id",
        "time_split",
        "success_500",
        *features,
    }
    if sample_kind == "college":
        required.add("college_features_ready")
    require_columns(sample, required, f"{sample_kind} 正式模型输入")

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
        values = sample[feature].to_numpy(dtype=float)
        # 允许真正的缺失 NaN，由训练折内补值处理；正负无穷必须立即停止。
        if not (np.isfinite(values) | np.isnan(values)).all():
            bad_keys = sample.loc[
                ~(np.isfinite(values) | np.isnan(values)), KEYS
            ].to_dict("records")
            raise ValueError(
                f"{sample_kind} 的 {feature} 含正负无穷值：{bad_keys}"
            )

    expected_split = sample["draft_season"].map(assign_split)
    if not sample["time_split"].equals(expected_split):
        raise ValueError(f"{sample_kind} 样本的 time_split 与年份边界不一致")
    actual_counts = sample["time_split"].value_counts().to_dict()
    if actual_counts != EXPECTED_SPLIT_COUNTS[sample_kind]:
        raise ValueError(f"{sample_kind} 时间划分人数异常：{actual_counts}")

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
            raise ValueError("大学样本仍有缺失大学特征，不能填 0")

    return sample.sort_values(KEYS).reset_index(drop=True)


def validate_college_subset(base: pd.DataFrame, college: pd.DataFrame) -> None:
    """保证大学比较确实在与基础样本一致的 378 人上进行。"""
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


def make_estimator(model_name: str) -> Pipeline | DummyClassifier:
    """多数类基准或固定超参数的逻辑回归流水线。"""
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
                    solver="lbfgs",
                    penalty="l2",
                    max_iter=5000,
                ),
            ),
        ]
    )


def estimator_input(
    frame: pd.DataFrame, model_name: str, features: list[str]
) -> pd.DataFrame:
    """多数类只使用占位输入，其余模型严格使用预先登记的特征。"""
    if model_name == "majority":
        return frame[["draft_pick"]]
    return frame[features]


def fit_with_context(
    estimator: Pipeline | DummyClassifier,
    fit: pd.DataFrame,
    model_name: str,
    features: list[str],
    context: str,
) -> None:
    """把数值警告升级为带模型和折号的错误，不静默掩盖。"""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        try:
            estimator.fit(
                estimator_input(fit, model_name, features),
                fit["success_500"],
            )
        except RuntimeWarning as error:
            raise RuntimeError(f"{context} 拟合出现数值警告：{error}") from error


def predict_with_context(
    estimator: Pipeline | DummyClassifier,
    frame: pd.DataFrame,
    model_name: str,
    features: list[str],
    context: str,
) -> np.ndarray:
    """返回成功概率，并检查每次预测是否存在数值警告或非有限值。"""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        try:
            probabilities = estimator.predict_proba(
                estimator_input(frame, model_name, features)
            )[:, 1]
        except RuntimeWarning as error:
            raise RuntimeError(f"{context} 预测出现数值警告：{error}") from error
    if not np.isfinite(probabilities).all():
        raise RuntimeError(f"{context} 预测概率含 NaN 或正负无穷值")
    return probabilities


def calculate_metrics(actual: pd.Series | np.ndarray, probabilities: np.ndarray) -> dict:
    """用固定 0.5 阈值计算排序、分类、校准和混淆矩阵指标。"""
    actual_array = np.asarray(actual, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predicted = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(actual_array, predicted, labels=[0, 1]).ravel()
    has_two_classes = np.unique(actual_array).size == 2
    successes = int(actual_array.sum())
    return {
        "players": len(actual_array),
        "success_500": successes,
        "not_success_500": len(actual_array) - successes,
        "success_rate": actual_array.mean(),
        "roc_auc": (
            roc_auc_score(actual_array, probabilities) if has_two_classes else float("nan")
        ),
        "average_precision": (
            average_precision_score(actual_array, probabilities)
            if has_two_classes
            else float("nan")
        ),
        "accuracy": accuracy_score(actual_array, predicted),
        "balanced_accuracy": balanced_accuracy_score(actual_array, predicted),
        "precision": precision_score(actual_array, predicted, zero_division=0),
        "recall": recall_score(actual_array, predicted, zero_division=0),
        "f1": f1_score(actual_array, predicted, zero_division=0),
        "brier_score": brier_score_loss(actual_array, probabilities),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def prediction_frame(
    frame: pd.DataFrame,
    sample_kind: str,
    model_name: str,
    probabilities: np.ndarray,
) -> pd.DataFrame:
    """保存逐人预测，便于之后做分届和误差分析。"""
    output = frame[
        KEYS + ["player_name", "pfr_player_id", "success_500"]
    ].copy()
    output.insert(0, "model", model_name)
    output.insert(0, "sample", sample_kind)
    output["probability"] = probabilities
    output["prediction"] = (probabilities >= 0.5).astype(int)
    return output


def evaluate_sample(
    sample_kind: str, sample: pd.DataFrame
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, object],
    dict[str, np.ndarray],
]:
    """对一套样本执行相同折的 OOF 评估和独立验证期评估。"""
    train = (
        sample.loc[sample["time_split"].eq("train")]
        .sort_values(KEYS)
        .reset_index(drop=True)
    )
    validation = (
        sample.loc[sample["time_split"].eq("validation")]
        .sort_values(KEYS)
        .reset_index(drop=True)
    )
    if train["success_500"].nunique() != 2 or validation["success_500"].nunique() != 2:
        raise ValueError(f"{sample_kind} 训练期和验证期都必须包含两个标签类别")

    # 同一套样本中的所有模型复用完全相同的按届折，避免折差异干扰特征比较。
    folds = list(
        GroupKFold(n_splits=5).split(
            train,
            groups=train["draft_season"],
        )
    )
    model_features_by_name = MODEL_FEATURES_BY_SAMPLE[sample_kind]
    fold_rows = []
    cv_rows = []
    oof_frames = []
    validation_rows = []
    validation_frames = []
    fitted_models = {}
    validation_probabilities = {}

    for model_name, features in model_features_by_name.items():
        oof_probability = np.full(len(train), np.nan, dtype=float)
        oof_fold = np.full(len(train), -1, dtype=int)
        model_fold_rows = []

        for fold_number, (fit_indices, holdout_indices) in enumerate(folds, start=1):
            fit = train.iloc[fit_indices]
            holdout = train.iloc[holdout_indices]
            estimator = make_estimator(model_name)
            context = f"{sample_kind}/{model_name}/CV 第 {fold_number} 折"
            fit_with_context(
                estimator, fit, model_name, features, context
            )
            probabilities = predict_with_context(
                estimator, holdout, model_name, features, context
            )
            oof_probability[holdout_indices] = probabilities
            oof_fold[holdout_indices] = fold_number

            fold_metrics = calculate_metrics(holdout["success_500"], probabilities)
            fold_row = {
                "sample": sample_kind,
                "model": model_name,
                "cv_fold": fold_number,
                "fit_draft_seasons": ";".join(
                    str(year) for year in sorted(fit["draft_season"].unique())
                ),
                "holdout_draft_seasons": ";".join(
                    str(year) for year in sorted(holdout["draft_season"].unique())
                ),
                **fold_metrics,
            }
            fold_rows.append(fold_row)
            model_fold_rows.append(fold_row)

        if np.isnan(oof_probability).any() or (oof_fold < 0).any():
            raise RuntimeError(f"{sample_kind}/{model_name} 的 OOF 预测未覆盖全部训练球员")
        oof_metrics = calculate_metrics(train["success_500"], oof_probability)
        cv_row = {
            "sample": sample_kind,
            "model": model_name,
            "input_feature_count": len(features),
            "cv_folds": len(folds),
        }
        for metric in METRIC_NAMES:
            fold_values = pd.Series(
                [row[metric] for row in model_fold_rows], dtype=float
            )
            cv_row[f"{metric}_mean"] = fold_values.mean()
            cv_row[f"{metric}_std"] = fold_values.std(ddof=0)
            cv_row[f"oof_{metric}"] = oof_metrics[metric]
        cv_rows.append(cv_row)

        oof_output = prediction_frame(
            train, sample_kind, model_name, oof_probability
        )
        oof_output["cv_fold"] = oof_fold
        oof_frames.append(oof_output)

        final_development_estimator = make_estimator(model_name)
        context = f"{sample_kind}/{model_name}/完整训练期到验证期"
        fit_with_context(
            final_development_estimator,
            train,
            model_name,
            features,
            context,
        )
        validation_probability = predict_with_context(
            final_development_estimator,
            validation,
            model_name,
            features,
            context,
        )
        validation_metrics = calculate_metrics(
            validation["success_500"], validation_probability
        )
        validation_rows.append(
            {
                "sample": sample_kind,
                "model": model_name,
                "input_feature_count": len(features),
                **validation_metrics,
            }
        )
        validation_frames.append(
            prediction_frame(
                validation, sample_kind, model_name, validation_probability
            )
        )
        fitted_models[model_name] = final_development_estimator
        validation_probabilities[model_name] = validation_probability

    return (
        pd.DataFrame(fold_rows),
        pd.DataFrame(cv_rows),
        pd.concat(oof_frames, ignore_index=True),
        pd.DataFrame(validation_rows),
        pd.concat(validation_frames, ignore_index=True),
        fitted_models,
        validation_probabilities,
    )


def make_split_summary(samples: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """只汇总开发期实际使用的训练与验证数据，不汇总测试标签。"""
    rows = []
    for sample_kind, sample in samples.items():
        for split, window in [("train", "2005-2015"), ("validation", "2016-2018")]:
            group = sample.loc[sample["time_split"].eq(split)]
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


def make_feature_table() -> pd.DataFrame:
    """登记每套样本中各模型的输入特征，防止比较口径含糊。"""
    rows = []
    for sample_kind, models in MODEL_FEATURES_BY_SAMPLE.items():
        for model_name, features in models.items():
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


def make_coefficient_table(
    fitted_models: dict[str, dict[str, object]]
) -> pd.DataFrame:
    """导出完整训练期拟合的标准化逻辑回归系数及缺失指示系数。"""
    rows = []
    for sample_kind, models in fitted_models.items():
        for model_name, model in models.items():
            if model_name == "majority":
                continue
            features = MODEL_FEATURES_BY_SAMPLE[sample_kind][model_name]
            transformed_names = model.named_steps["imputer"].get_feature_names_out(
                features
            )
            coefficients = model.named_steps["classifier"].coef_[0]
            for feature, coefficient in zip(transformed_names, coefficients):
                rows.append(
                    {
                        "sample": sample_kind,
                        "model": model_name,
                        "feature": feature,
                        "coefficient_standardized": coefficient,
                        "odds_ratio_per_1sd": np.exp(coefficient),
                        "is_missing_indicator": feature.startswith(
                            "missingindicator_"
                        ),
                    }
                )
    return pd.DataFrame(rows)


def plot_cv_roc_auc(cv_metrics: pd.DataFrame) -> None:
    """展示按届交叉验证的 ROC AUC 均值及折间标准差。"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for axis, (sample_kind, models) in zip(axes, MODEL_FEATURES_BY_SAMPLE.items()):
        current = cv_metrics.loc[cv_metrics["sample"].eq(sample_kind)].set_index(
            "model"
        )
        names = list(models)
        means = current.loc[names, "roc_auc_mean"].to_numpy()
        errors = current.loc[names, "roc_auc_std"].to_numpy()
        positions = np.arange(len(names))
        axis.bar(
            positions,
            means,
            yerr=errors,
            capsize=4,
            color=[COLORS[name] for name in names],
        )
        axis.set_xticks(
            positions,
            [DISPLAY_NAMES[name] for name in names],
            rotation=25,
            ha="right",
        )
        axis.set_ylim(0, 1.05)
        axis.set_ylabel("ROC AUC")
        axis.set_title(f"{sample_kind}: grouped by draft class")
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle("Training-period 5-fold GroupKFold: mean ROC AUC ± fold SD")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_cv_roc_auc.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_validation_metrics(validation_metrics: pd.DataFrame) -> None:
    """对比验证期 ROC AUC 和平均精确率，其余指标完整保留在 CSV。"""
    fig, axes = plt.subplots(2, 2, figsize=(17, 11))
    for row_number, (sample_kind, models) in enumerate(
        MODEL_FEATURES_BY_SAMPLE.items()
    ):
        current = validation_metrics.loc[
            validation_metrics["sample"].eq(sample_kind)
        ].set_index("model")
        names = list(models)
        positions = np.arange(len(names))
        for column_number, (metric, title) in enumerate(
            [("roc_auc", "ROC AUC"), ("average_precision", "Average precision")]
        ):
            axis = axes[row_number, column_number]
            values = current.loc[names, metric].to_numpy()
            bars = axis.bar(
                positions,
                values,
                color=[COLORS[name] for name in names],
            )
            axis.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
            axis.set_xticks(
                positions,
                [DISPLAY_NAMES[name] for name in names],
                rotation=25,
                ha="right",
            )
            axis.set_ylim(0, 1.12)
            axis.set_title(f"{sample_kind}: {title}")
            axis.grid(axis="y", alpha=0.2)
    fig.suptitle("2016—2018 validation period (test period not evaluated)")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "02_validation_metric_comparison.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_validation_curves(
    samples: dict[str, pd.DataFrame],
    probabilities: dict[str, dict[str, np.ndarray]],
) -> None:
    """分别画两套样本的验证期 ROC 和 PR 曲线。"""
    roc_fig, roc_axes = plt.subplots(1, 2, figsize=(15, 6.5))
    pr_fig, pr_axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for index, (sample_kind, models) in enumerate(MODEL_FEATURES_BY_SAMPLE.items()):
        validation = samples[sample_kind].loc[
            samples[sample_kind]["time_split"].eq("validation")
        ]
        actual = validation["success_500"].to_numpy()
        for model_name in models:
            values = probabilities[sample_kind][model_name]
            false_positive_rate, true_positive_rate, _ = roc_curve(actual, values)
            roc_auc = roc_auc_score(actual, values)
            roc_axes[index].plot(
                false_positive_rate,
                true_positive_rate,
                label=f"{DISPLAY_NAMES[model_name]} ({roc_auc:.3f})",
                color=COLORS[model_name],
                linewidth=2,
            )

            precision, recall, _ = precision_recall_curve(actual, values)
            average_precision = average_precision_score(actual, values)
            pr_axes[index].plot(
                recall,
                precision,
                label=f"{DISPLAY_NAMES[model_name]} ({average_precision:.3f})",
                color=COLORS[model_name],
                linewidth=2,
            )

        roc_axes[index].plot([0, 1], [0, 1], "--", color="black", linewidth=1)
        roc_axes[index].set(
            xlabel="False positive rate",
            ylabel="True positive rate",
            title=f"{sample_kind}: ROC",
        )
        roc_axes[index].legend(loc="lower right", fontsize=8)
        roc_axes[index].grid(alpha=0.2)

        pr_axes[index].axhline(
            actual.mean(),
            linestyle="--",
            color="black",
            linewidth=1,
            label=f"Success rate={actual.mean():.3f}",
        )
        pr_axes[index].set(
            xlabel="Recall",
            ylabel="Precision",
            title=f"{sample_kind}: precision-recall",
        )
        pr_axes[index].legend(loc="best", fontsize=8)
        pr_axes[index].grid(alpha=0.2)

    roc_fig.suptitle("2016—2018 validation ROC curves")
    pr_fig.suptitle("2016—2018 validation precision-recall curves")
    roc_fig.tight_layout()
    pr_fig.tight_layout()
    roc_fig.savefig(
        OUTPUT_DIR / "03_validation_roc_curves.png", dpi=160, bbox_inches="tight"
    )
    pr_fig.savefig(
        OUTPUT_DIR / "04_validation_pr_curves.png", dpi=160, bbox_inches="tight"
    )
    plt.close(roc_fig)
    plt.close(pr_fig)


def save_csv(frame: pd.DataFrame, filename: str) -> None:
    """统一保存结果表。"""
    frame.to_csv(OUTPUT_DIR / filename, index=False, float_format="%.6f")


def check_numeric_environment() -> None:
    """先用单位矩阵识别 Apple Accelerate 的虚假 matmul 警告。"""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        try:
            result = np.identity(15) @ np.identity(15)
        except RuntimeWarning as error:
            raise SystemExit(
                "当前 NumPy／Accelerate 环境对正常单位矩阵也产生 matmul 警告。\n"
                "这与模型数据无关。当前 Python 3.9 环境请在 src 目录的 "
                "PyCharm Terminal 运行：\n"
                "./.venv/bin/python -m pip install --no-deps numpy==1.26.4\n"
                "安装后先重新运行本脚本；不要通过屏蔽警告绕过。"
            ) from error
    if not np.isfinite(result).all() or not np.array_equal(
        result, np.identity(15)
    ):
        raise SystemExit("最小矩阵运算结果异常，请先检查 NumPy／BLAS 环境。")


def main() -> None:
    check_numeric_environment()
    base = read_sample(BASE_INPUT_PATH, "base")
    college = read_sample(COLLEGE_INPUT_PATH, "college")
    validate_college_subset(base, college)
    samples = {"base": base, "college": college}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    split_summary = make_split_summary(samples)
    feature_table = make_feature_table()
    fold_tables = []
    cv_tables = []
    oof_tables = []
    validation_tables = []
    validation_prediction_tables = []
    fitted_models = {}
    validation_probabilities = {}

    for sample_kind, sample in samples.items():
        print(f"正在评估 {sample_kind} 样本：训练期按届 5 折＋2016—2018 验证期……")
        (
            fold_metrics,
            cv_metrics,
            oof_predictions,
            validation_metrics,
            validation_predictions,
            models,
            probabilities,
        ) = evaluate_sample(sample_kind, sample)
        fold_tables.append(fold_metrics)
        cv_tables.append(cv_metrics)
        oof_tables.append(oof_predictions)
        validation_tables.append(validation_metrics)
        validation_prediction_tables.append(validation_predictions)
        fitted_models[sample_kind] = models
        validation_probabilities[sample_kind] = probabilities

    fold_metrics = pd.concat(fold_tables, ignore_index=True)
    cv_metrics = pd.concat(cv_tables, ignore_index=True)
    oof_predictions = pd.concat(oof_tables, ignore_index=True)
    validation_metrics = pd.concat(validation_tables, ignore_index=True)
    validation_predictions = pd.concat(validation_prediction_tables, ignore_index=True)
    coefficients = make_coefficient_table(fitted_models)

    save_csv(split_summary, "data_split_summary.csv")
    save_csv(feature_table, "model_features.csv")
    save_csv(fold_metrics, "cv_fold_metrics.csv")
    save_csv(cv_metrics, "cv_metrics.csv")
    save_csv(oof_predictions, "train_oof_predictions.csv")
    save_csv(validation_metrics, "validation_metrics.csv")
    save_csv(validation_predictions, "validation_predictions.csv")
    save_csv(coefficients, "model_coefficients.csv")

    plot_cv_roc_auc(cv_metrics)
    plot_validation_metrics(validation_metrics)
    plot_validation_curves(samples, validation_probabilities)

    print("\n全量开发期模型比较已完成；2019—2023 最终测试期未评估。")
    print("\n开发期数据划分：")
    print(split_summary.round({"success_rate": 4}).to_string(index=False))
    print("\n训练期按届 5 折交叉验证：")
    cv_columns = [
        "sample",
        "model",
        "roc_auc_mean",
        "roc_auc_std",
        "oof_roc_auc",
        "average_precision_mean",
        "oof_average_precision",
        "oof_balanced_accuracy",
        "oof_f1",
        "oof_brier_score",
    ]
    print(cv_metrics[cv_columns].round(3).to_string(index=False))
    print("\n2016—2018 验证期：")
    validation_columns = [
        "sample",
        "model",
        "roc_auc",
        "average_precision",
        "accuracy",
        "balanced_accuracy",
        "recall",
        "f1",
        "brier_score",
    ]
    print(validation_metrics[validation_columns].round(3).to_string(index=False))
    print("\n提醒：多数类基准没有特征；draft_college 包含选秀顺位、年龄和大学特征。")
    print("大学增量主要比较同一 378 人上的 draft_age 与 draft_college。")
    print("高缺失全部 Combine 方案只是敏感性比较；不要只凭一次小数差异挑模型。")
    print("下一步：只依据训练／验证结果锁定方案，再进行一次最终测试。")
    print(f"结果表和图片目录：{OUTPUT_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
