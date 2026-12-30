"""应用全量人工核查决定，生成 2005—2023 届基础建模样本。

运行方式：在 PyCharm 中右键本文件，选择 Run 'finalize_full_sample'。
运行前：重新运行 build_full_dataset.py，确认 609 人都有 NFL 标签。

输入：data/processed/full_player_matching_audit.csv
      data/processed/full_wr_outcomes.csv
      data/manual/full_combine_review_decisions.csv
      data/manual/nfl_outcome_review_decisions.csv
输出：data/processed/full_model_sample.csv
      data/processed/full_sample_exclusions.csv
      data/processed/full_sample_summary.csv

排除规则：
1. 67 名经用户逐一确认不在 nflverse Combine 原表中的球员。
2. Tony Lippett 因进入 NFL 后改打 DB，不按普通 WR 成功／失败分类。

本程序不修改原始数据、全量审计表或任何人工记录。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from finalize_trial_sample import (
    DECISION_COLUMNS,
    attach_decisions,
    read_decisions,
    validate_decision_identities,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MANUAL_DIR = PROJECT_ROOT / "data" / "manual"
COMBINE_DECISIONS_PATH = MANUAL_DIR / "full_combine_review_decisions.csv"
OUTCOME_DECISIONS_PATH = MANUAL_DIR / "nfl_outcome_review_decisions.csv"
KEYS = ["draft_season", "draft_pick"]


def read_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """读取全量结果和两类排除决定，并检查重复主键。"""
    audit = pd.read_csv(
        PROCESSED_DIR / "full_player_matching_audit.csv",
        dtype={"pfr_player_id": "string", "gsis_id": "string"},
        low_memory=False,
    )
    outcomes = pd.read_csv(
        PROCESSED_DIR / "full_wr_outcomes.csv",
        dtype={"pfr_player_id": "string", "gsis_id": "string"},
        low_memory=False,
    )
    combine_decisions = read_decisions(
        COMBINE_DECISIONS_PATH, "no_combine", "全量 Combine 排除决定"
    )
    outcome_decisions = read_decisions(
        OUTCOME_DECISIONS_PATH,
        "nfl_position_change_db",
        "NFL 位置转换排除决定",
    )
    decisions = pd.concat(
        [combine_decisions, outcome_decisions], ignore_index=True
    )
    if decisions.duplicated(KEYS).any():
        raise ValueError("两类全量排除决定之间存在重复的年份和顺位")
    return audit, outcomes, decisions


def make_summary(
    audit: pd.DataFrame, model_sample: pd.DataFrame, exclusions: pd.DataFrame
) -> pd.DataFrame:
    """按选秀届核对总人数、纳入人数、排除人数和成功标签。"""
    rows = []
    for season in sorted(audit["draft_season"].unique()):
        audit_year = audit.loc[audit["draft_season"].eq(season)]
        sample_year = model_sample.loc[model_sample["draft_season"].eq(season)]
        exclusion_year = exclusions.loc[exclusions["draft_season"].eq(season)]
        successes = int(sample_year["success_500"].sum())
        rows.append(
            {
                "draft_season": season,
                "total_drafted_wr": len(audit_year),
                "model_sample": len(sample_year),
                "excluded_no_combine": int(
                    exclusion_year["exclusion_reason"].eq("no_combine").sum()
                ),
                "excluded_nfl_position_change_db": int(
                    exclusion_year["exclusion_reason"]
                    .eq("nfl_position_change_db")
                    .sum()
                ),
                "success_500": successes,
                "not_success_500": len(sample_year) - successes,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    audit, outcomes, decisions = read_inputs()
    if len(audit) != len(outcomes):
        raise ValueError("全量审计表与 NFL 结果表人数不一致")
    if audit.duplicated(KEYS).any() or outcomes.duplicated(KEYS).any():
        raise ValueError("全量输入中存在重复的年份和顺位")
    validate_decision_identities(audit, decisions)

    audit_with_decisions = attach_decisions(audit, decisions, "全量匹配检查表")
    outcomes_with_decisions = attach_decisions(outcomes, decisions, "全量 NFL 结果表")

    unresolved = audit_with_decisions.loc[
        audit_with_decisions["manual_review"]
        & audit_with_decisions["decision"].isna()
    ]
    if not unresolved.empty:
        names = unresolved["player_name"].tolist()
        raise ValueError(f"以下待核查球员尚无明确决定：{names}")

    stale = audit_with_decisions.loc[
        audit_with_decisions["exclusion_reason"].eq("no_combine")
        & (
            ~audit_with_decisions["manual_review"]
            | audit_with_decisions["combine_match_status"].str.startswith("matched_")
        )
    ]
    if not stale.empty:
        names = stale["player_name"].tolist()
        raise ValueError(f"以下无 Combine 排除决定可能已经过期：{names}")

    eligible = (
        ~outcomes_with_decisions["manual_review"]
        & outcomes_with_decisions["success_500"].notna()
        & outcomes_with_decisions["decision"].isna()
    )
    model_sample = outcomes_with_decisions.loc[eligible].copy()
    model_sample = model_sample.drop(columns=DECISION_COLUMNS, errors="ignore")
    exclusions = audit_with_decisions.loc[
        audit_with_decisions["decision"].eq("exclude")
    ].copy()

    if len(model_sample) + len(exclusions) != len(audit):
        raise RuntimeError("基础样本人数加排除人数不等于 609 人，请检查决定")
    if not model_sample["combine_match_status"].str.startswith("matched_").all():
        raise RuntimeError("基础样本中仍混入未匹配 Combine 的球员")
    if model_sample["success_500"].isna().any():
        raise RuntimeError("基础样本仍有缺失的 NFL 成功标签")

    summary = make_summary(audit, model_sample, exclusions)
    model_path = PROCESSED_DIR / "full_model_sample.csv"
    exclusions_path = PROCESSED_DIR / "full_sample_exclusions.csv"
    summary_path = PROCESSED_DIR / "full_sample_summary.csv"
    model_sample.to_csv(model_path, index=False)
    exclusions.to_csv(exclusions_path, index=False)
    summary.to_csv(summary_path, index=False)

    successes = int(model_sample["success_500"].sum())
    print("2005—2023 届基础建模样本已定稿")
    print(f"原始外接手：{len(audit)} 人")
    print(f"进入基础样本：{len(model_sample)} 人")
    print(
        "无 Combine 记录排除："
        f"{exclusions['exclusion_reason'].eq('no_combine').sum()} 人"
    )
    print(
        "NFL 位置转换排除："
        f"{exclusions['exclusion_reason'].eq('nfl_position_change_db').sum()} 人"
    )
    print(f"成功：{successes} 人")
    print(f"未成功：{len(model_sample) - successes} 人")
    print("\n分年份汇总：")
    print(summary.to_string(index=False))
    print(f"\n基础建模样本：{model_path.relative_to(PROJECT_ROOT)}")
    print(f"排除记录：{exclusions_path.relative_to(PROJECT_ROOT)}")
    print(f"分年份汇总：{summary_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
