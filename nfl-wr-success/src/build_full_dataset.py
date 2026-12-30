"""生成 2005—2023 届外接手的 Combine 匹配与 NFL 三年结果总表。

运行方式：在 PyCharm 中右键本文件，选择 Run 'build_full_dataset'。
输入：data/raw/nflverse/ 中已下载的原始 CSV。
输出：data/processed/full_player_matching_audit.csv
      data/processed/full_wr_outcomes.csv
      data/processed/full_nfl_review.csv
      data/processed/full_nfl_summary.csv

说明：
1. 复用三届试验已验证的编号匹配和 NFL 结果计算逻辑。
2. 不覆盖 trial_ 开头的三届试验文件，也不修改任何原始数据。
3. 本步骤只建立全量骨架，尚未加入大学特征，也不是最终建模样本。
4. 无 Combine、编号缺失或 NFL 重复记录会保留在待核查表中，不自动删除。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from build_trial_dataset import build_tables

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MANUAL_OUTCOMES_PATH = (
    PROJECT_ROOT / "data" / "manual" / "nfl_missing_gsis_outcomes.csv"
)
FULL_SEASONS = list(range(2005, 2024))
KEYS = ["draft_season", "draft_pick"]


def clean_identifier(value: object) -> str:
    """把缺失的 PFR 编号统一为空字符串。"""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def refresh_manual_review(frame: pd.DataFrame, index: int) -> None:
    """人工补齐 NFL 结果后，只清除已解决的问题，保留 Combine 等待核查项。"""
    reasons = []
    combine_status = frame.at[index, "combine_match_status"]
    if not combine_status.startswith("matched_"):
        reasons.append(combine_status)
    for year_number in range(1, 4):
        status = frame.at[index, f"nfl_y{year_number}_status"]
        if status in {"duplicate_rows_review", "missing_yards_review"}:
            reasons.append(f"nfl_y{year_number}_{status}")
        if status == "missing_gsis_id" and "missing_gsis_id" not in reasons:
            reasons.append("missing_gsis_id")
    frame.at[index, "manual_review"] = bool(reasons)
    frame.at[index, "review_reason"] = ";".join(reasons)
    if "combine_and_nfl_ready" in frame.columns:
        frame.at[index, "combine_and_nfl_ready"] = not reasons


def apply_manual_outcomes(
    audit: pd.DataFrame, outcomes: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """应用用户逐一确认的 17 名缺 GSIS 编号球员的三年零接球结果。"""
    manual = pd.read_csv(MANUAL_OUTCOMES_PATH, dtype={"pfr_player_id": "string"})
    required = set(
        KEYS
        + [
            "pfr_player_id",
            "player_name",
            "nfl_y1_receiving_yards",
            "nfl_y2_receiving_yards",
            "nfl_y3_receiving_yards",
            "confirmation_source",
            "confirmation_date",
            "note",
        ]
    )
    missing = sorted(required - set(manual.columns))
    if missing:
        raise ValueError(f"人工 NFL 结果表缺少字段：{missing}")
    if manual.empty or manual.duplicated(KEYS).any():
        raise ValueError("人工 NFL 结果表为空，或存在重复的年份和顺位")

    audit = audit.copy()
    outcomes = outcomes.copy()
    for frame in [audit, outcomes]:
        frame["nfl_outcome_confirmation_source"] = ""
        frame["nfl_outcome_confirmation_date"] = ""
        frame["nfl_outcome_confirmation_note"] = ""

    for rule in manual.itertuples(index=False):
        key_values = [rule.draft_season, rule.draft_pick]
        audit_matches = audit.loc[
            audit["draft_season"].eq(key_values[0])
            & audit["draft_pick"].eq(key_values[1])
        ]
        outcome_matches = outcomes.loc[
            outcomes["draft_season"].eq(key_values[0])
            & outcomes["draft_pick"].eq(key_values[1])
        ]
        if len(audit_matches) != 1 or len(outcome_matches) != 1:
            raise ValueError(f"人工 NFL 结果无法唯一对应：{key_values}")
        audit_index = audit_matches.index[0]
        outcome_index = outcome_matches.index[0]

        expected_pfr = clean_identifier(rule.pfr_player_id)
        actual_pfr = clean_identifier(audit.at[audit_index, "pfr_player_id"])
        if expected_pfr != actual_pfr:
            raise ValueError(f"{rule.player_name} 的人工规则 PFR 编号不一致")
        if audit.at[audit_index, "player_name"] != rule.player_name:
            raise ValueError(f"{rule.player_name} 的人工规则姓名不一致")

        for year_number in range(1, 4):
            status_column = f"nfl_y{year_number}_status"
            yards_column = f"nfl_y{year_number}_receiving_yards"
            if audit.at[audit_index, status_column] != "missing_gsis_id":
                raise ValueError(
                    f"{rule.player_name} 的 {status_column} 已变化，人工规则可能过期"
                )
            yards = pd.to_numeric(getattr(rule, yards_column), errors="raise")
            if yards != 0:
                raise ValueError("当前人工规则只支持已确认的三年零接球记录")

            audit.at[audit_index, status_column] = "manual_zero_confirmed"
            audit.at[audit_index, f"nfl_y{year_number}_candidate_count"] = 0
            outcomes.at[outcome_index, status_column] = "manual_zero_confirmed"
            for field in ["games", "receptions", "receiving_yards", "receiving_tds"]:
                outcomes.at[outcome_index, f"nfl_y{year_number}_{field}"] = 0
            outcomes.at[outcome_index, f"nfl_y{year_number}_team"] = ""

        outcomes.at[outcome_index, "nfl_seasons_with_record"] = 0
        outcomes.at[outcome_index, "max_receiving_yards_first_3"] = 0
        outcomes.at[outcome_index, "success_500"] = 0
        audit.at[audit_index, "success_500"] = 0
        for frame, index in [(audit, audit_index), (outcomes, outcome_index)]:
            frame.at[index, "nfl_outcome_confirmation_source"] = rule.confirmation_source
            frame.at[index, "nfl_outcome_confirmation_date"] = rule.confirmation_date
            frame.at[index, "nfl_outcome_confirmation_note"] = rule.note
            refresh_manual_review(frame, index)

    for frame in [audit, outcomes]:
        frame["success_500"] = frame["success_500"].astype("Int64")
    outcomes["max_receiving_yards_first_3"] = outcomes[
        "max_receiving_yards_first_3"
    ].astype("Int64")
    for year_number in range(1, 4):
        for field in ["games", "receptions", "receiving_yards", "receiving_tds"]:
            column = f"nfl_y{year_number}_{field}"
            outcomes[column] = outcomes[column].astype("Int64")

    return audit, outcomes, len(manual)


def make_summary(audit: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    """按选秀届汇总人数、Combine 匹配、待核查项和 NFL 成功标签。"""
    rows = []
    for season in FULL_SEASONS:
        audit_year = audit.loc[audit["draft_season"].eq(season)]
        outcome_year = outcomes.loc[outcomes["draft_season"].eq(season)]
        has_label = outcome_year["success_500"].notna()
        successes = int(outcome_year.loc[has_label, "success_500"].sum())
        rows.append(
            {
                "draft_season": season,
                "total_drafted_wr": len(audit_year),
                "combine_matched": int(
                    audit_year["combine_match_status"]
                    .str.startswith("matched_")
                    .sum()
                ),
                "needs_review": int(audit_year["manual_review"].sum()),
                "players_with_nfl_label": int(has_label.sum()),
                "success_500": successes,
                "not_success_500": int(has_label.sum()) - successes,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    audit, outcomes = build_tables(FULL_SEASONS)
    audit, outcomes, manual_outcome_count = apply_manual_outcomes(audit, outcomes)
    if len(audit) != len(outcomes):
        raise RuntimeError("全量匹配表与 NFL 结果表人数不一致")
    if set(audit["draft_season"].unique()) != set(FULL_SEASONS):
        raise RuntimeError("全量输出没有完整覆盖 2005—2023 届")

    review = audit.loc[audit["manual_review"]].copy()
    summary = make_summary(audit, outcomes)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = PROCESSED_DIR / "full_player_matching_audit.csv"
    outcomes_path = PROCESSED_DIR / "full_wr_outcomes.csv"
    review_path = PROCESSED_DIR / "full_nfl_review.csv"
    summary_path = PROCESSED_DIR / "full_nfl_summary.csv"

    audit.to_csv(audit_path, index=False)
    outcomes.to_csv(outcomes_path, index=False)
    review.to_csv(review_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("2005—2023 届 NFL 与 Combine 总表已生成")
    print(f"被选中外接手：{len(audit)} 人")
    print(
        "Combine 唯一匹配："
        f"{audit['combine_match_status'].str.startswith('matched_').sum()} 人"
    )
    print(f"需要人工核查：{len(review)} 人")
    print(f"人工补齐 NFL 三年结果：{manual_outcome_count} 人")
    print(f"已有 NFL 成功标签：{outcomes['success_500'].notna().sum()} 人")
    print("\n分年份汇总：")
    print(summary.to_string(index=False))
    print(f"\n完整匹配检查表：{audit_path.relative_to(PROJECT_ROOT)}")
    print(f"NFL 三年结果表：{outcomes_path.relative_to(PROJECT_ROOT)}")
    print(f"待核查名单：{review_path.relative_to(PROJECT_ROOT)}")
    print(f"分年份汇总：{summary_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
