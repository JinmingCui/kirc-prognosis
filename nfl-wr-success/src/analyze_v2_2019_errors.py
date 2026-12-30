"""分析 2019 届 ROC AUC 下降的逐人、逐配对来源；不重新训练模型。

前置：已运行 analyze_v2_underperformance.py，生成分组滚动预测。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from train_v2_model import COLLEGE_FEATURES, KEYS, LABEL, load_and_merge

SCRIPT_DIR = Path(__file__).resolve().parent
DIAGNOSTIC_DIR = (
    SCRIPT_DIR.parent / "reports" / "full_models" / "v2_diagnostics"
    if SCRIPT_DIR.name == "src"
    else SCRIPT_DIR / "diagnostic_outputs"
)
PREDICTION_PATH = DIAGNOSTIC_DIR / "v2_diagnostic_oof_predictions.csv"
OUTPUT_DIR = DIAGNOSTIC_DIR / "2019_errors"
MODELS = [
    "draft_only",
    "draft_age",
    "draft_age_efficiency",
    "draft_age_strength",
    "draft_age_college_all",
]
COMPARISONS = [
    ("draft_age", "draft_age_efficiency"),
    ("draft_age", "draft_age_strength"),
    ("draft_age", "draft_age_college_all"),
]


def pair_score(positive_probability: float, negative_probability: float) -> float:
    if positive_probability > negative_probability:
        return 1.0
    if positive_probability == negative_probability:
        return 0.5
    return 0.0


def analyze_comparison(
    players: pd.DataFrame,
    baseline: str,
    candidate: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    positives = players.loc[players["actual"].eq(1)]
    negatives = players.loc[players["actual"].eq(0)]
    pair_rows: list[dict] = []
    contributions = {
        key: {
            "pair_delta_sum": 0.0,
            "improved_pairs": 0,
            "worsened_pairs": 0,
        }
        for key in players.index
    }
    for positive_index, positive in positives.iterrows():
        for negative_index, negative in negatives.iterrows():
            baseline_score = pair_score(positive[baseline], negative[baseline])
            candidate_score = pair_score(positive[candidate], negative[candidate])
            delta = candidate_score - baseline_score
            pair_rows.append(
                {
                    "baseline": baseline,
                    "candidate": candidate,
                    "positive_player": positive["player_name"],
                    "positive_pick": positive["draft_pick"],
                    "negative_player": negative["player_name"],
                    "negative_pick": negative["draft_pick"],
                    "baseline_positive_probability": positive[baseline],
                    "baseline_negative_probability": negative[baseline],
                    "candidate_positive_probability": positive[candidate],
                    "candidate_negative_probability": negative[candidate],
                    "baseline_pair_score": baseline_score,
                    "candidate_pair_score": candidate_score,
                    "delta_pair_score": delta,
                }
            )
            for index in [positive_index, negative_index]:
                contributions[index]["pair_delta_sum"] += delta / 2
                contributions[index]["improved_pairs"] += int(delta > 0)
                contributions[index]["worsened_pairs"] += int(delta < 0)

    pair_frame = pd.DataFrame(pair_rows)
    pair_count = len(pair_frame)
    contribution_frame = players[["player_name", "draft_pick", "actual"]].copy()
    contribution_frame["baseline"] = baseline
    contribution_frame["candidate"] = candidate
    contribution_frame["pair_delta_sum_half_credit"] = [contributions[index]["pair_delta_sum"] for index in players.index]
    contribution_frame["auc_delta_contribution"] = contribution_frame["pair_delta_sum_half_credit"] / pair_count
    contribution_frame["improved_pairs_half_credit"] = [contributions[index]["improved_pairs"] for index in players.index]
    contribution_frame["worsened_pairs_half_credit"] = [contributions[index]["worsened_pairs"] for index in players.index]
    contribution_frame = contribution_frame.sort_values("auc_delta_contribution")

    baseline_auc = roc_auc_score(players["actual"], players[baseline])
    candidate_auc = roc_auc_score(players["actual"], players[candidate])
    delta_auc = candidate_auc - baseline_auc
    if not np.isclose(pair_frame["delta_pair_score"].sum() / pair_count, delta_auc):
        raise AssertionError("逐配对差值与 AUC 差值不一致")
    if not np.isclose(contribution_frame["auc_delta_contribution"].sum(), delta_auc):
        raise AssertionError("逐人贡献与 AUC 差值不一致")
    summary = {
        "baseline": baseline,
        "candidate": candidate,
        "baseline_auc": baseline_auc,
        "candidate_auc": candidate_auc,
        "delta_auc": delta_auc,
        "improved_pairs": int(pair_frame["delta_pair_score"].gt(0).sum()),
        "worsened_pairs": int(pair_frame["delta_pair_score"].lt(0).sum()),
        "unchanged_pairs": int(pair_frame["delta_pair_score"].eq(0).sum()),
        "pair_count": pair_count,
    }
    return pair_frame, contribution_frame, summary


def feature_shift(primary: pd.DataFrame, players_2019: pd.DataFrame) -> pd.DataFrame:
    training = primary.loc[primary["draft_season"].lt(2019)]
    rows = []
    for feature in COLLEGE_FEATURES:
        train_values = training[feature].astype(float)
        values_2019 = players_2019[feature].astype(float)
        success = players_2019.loc[players_2019["actual"].eq(1), feature].astype(float)
        failure = players_2019.loc[players_2019["actual"].eq(0), feature].astype(float)
        train_std = train_values.std(ddof=1)
        median_difference = values_2019.median() - train_values.median()
        rows.append(
            {
                "feature": feature,
                "train_2013_2018_median": train_values.median(),
                "season_2019_median": values_2019.median(),
                "median_difference_2019_minus_train": median_difference,
                "train_std": train_std,
                "median_shift_in_train_sd": median_difference / train_std if train_std > 0 else np.nan,
                "train_percentile_of_2019_median": float((train_values <= values_2019.median()).mean()),
                "success_2019_median": success.median(),
                "failure_2019_median": failure.median(),
                "success_minus_failure_median": success.median() - failure.median(),
            }
        )
    result = pd.DataFrame(rows)
    result["absolute_median_shift_in_train_sd"] = result["median_shift_in_train_sd"].abs()
    return result.sort_values("absolute_median_shift_in_train_sd", ascending=False)


def probability_change_correlations(players: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for baseline, candidate in COMPARISONS:
        delta = players[candidate] - players[baseline]
        for feature in COLLEGE_FEATURES:
            correlation = players[feature].corr(delta, method="spearman")
            rows.append(
                {
                    "baseline": baseline,
                    "candidate": candidate,
                    "feature": feature,
                    "spearman_with_probability_change": correlation,
                    "absolute_spearman": abs(correlation),
                }
            )
    return pd.DataFrame(rows).sort_values(["baseline", "candidate", "absolute_spearman"], ascending=[True, True, False])


def main() -> None:
    if not PREDICTION_PATH.exists():
        raise FileNotFoundError(f"缺少分组预测，请先运行 analyze_v2_underperformance.py：{PREDICTION_PATH}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(PREDICTION_PATH)
    season = predictions.loc[predictions["test_season"].eq(2019)].copy()
    season = season.rename(columns={"test_season": "draft_season"})
    if not set(MODELS).issubset(set(season["model"])):
        missing_models = sorted(set(MODELS) - set(season["model"]))
        raise ValueError(f"2019 年预测缺少指定模型：{missing_models}")
    if (season.groupby("model").size() != 24).any():
        raise ValueError("2019 年每个模型应有 24 条预测")

    probability = season.pivot(index=KEYS, columns="model", values="probability")
    merged = load_and_merge()
    players = merged.loc[merged["draft_season"].eq(2019)].set_index(KEYS, drop=False)
    players = players.join(probability, how="inner", validate="one_to_one")
    if len(players) != 24 or int(players[LABEL].sum()) != 10:
        raise ValueError("2019 年应为 24 人、10 人成功")
    players["actual"] = players[LABEL].astype(int)
    for feature in COLLEGE_FEATURES:
        players[f"{feature}_percentile_2019"] = players[feature].rank(pct=True)

    pair_frames = []
    contribution_frames = []
    summaries = []
    for baseline, candidate in COMPARISONS:
        pairs, contributions, summary = analyze_comparison(players, baseline, candidate)
        pair_frames.append(pairs)
        contribution_frames.append(contributions)
        summaries.append(summary)
    pair_output = pd.concat(pair_frames, ignore_index=True)
    contribution_output = pd.concat(contribution_frames, ignore_index=True)
    summary_output = pd.DataFrame(summaries)
    primary = merged.loc[merged["primary_modeling_eligible"]]
    shifts = feature_shift(primary, players)
    correlations = probability_change_correlations(players)

    players.reset_index(drop=True).to_csv(OUTPUT_DIR / "v2_2019_player_probabilities_and_features.csv", index=False)
    pair_output.to_csv(OUTPUT_DIR / "v2_2019_pairwise_rank_changes.csv", index=False)
    contribution_output.to_csv(OUTPUT_DIR / "v2_2019_player_auc_contributions.csv", index=False)
    summary_output.to_csv(OUTPUT_DIR / "v2_2019_pairwise_summary.csv", index=False)
    shifts.to_csv(OUTPUT_DIR / "v2_2019_feature_distribution_shift.csv", index=False)
    correlations.to_csv(OUTPUT_DIR / "v2_2019_probability_change_correlations.csv", index=False)

    print("2019 届逐人与逐配对分析完成；没有重新训练模型")
    print("\nAUC 配对变化汇总：")
    print(summary_output.to_string(index=False))
    efficiency_contributions = contribution_output.loc[
        contribution_output["candidate"].eq("draft_age_efficiency")
    ]
    print("\n效率模型相对顺位＋年龄，最拖累 AUC 的 10 人：")
    print(efficiency_contributions.head(10)[["player_name", "draft_pick", "actual", "auc_delta_contribution", "improved_pairs_half_credit", "worsened_pairs_half_credit"]].to_string(index=False))
    print("\n2019 与此前训练期的主要特征分布差异：")
    print(shifts.head(10)[["feature", "train_2013_2018_median", "season_2019_median", "median_shift_in_train_sd", "success_minus_failure_median"]].to_string(index=False))
    print(f"\n输出目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
