"""为 2005—2023 届基础样本匹配大学接球数据并生成特征。

运行方式：在 PyCharm 中右键本文件，选择 Run 'add_full_college_features'。
运行前：成功运行 finalize_full_sample.py，生成 541 人基础样本。
输入：data/processed/full_model_sample.csv
      data/raw/cfbd/player_season_receiving/cfbd_receiving_2004.csv 至 2022.csv
      data/manual/college_school_aliases.csv
      data/manual/college_match_overrides.csv
输出：data/processed/full_college_audit.csv
      data/processed/full_college_review.csv
      data/processed/full_model_sample_with_college.csv
      data/processed/full_college_match_summary.csv

匹配原则与三届试验一致：
1. 最后大学赛季默认是选秀前一年；特殊赛季必须有人工规则。
2. 姓名和学校共同确认身份，同名多人、学校不一致、找不到记录都留给人工核查。
3. 未匹配或统计缺失时不填 0，不从 541 人总表中悄悄删除。
4. CFBD 从 2004 年开始；生涯首个观测赛季为 2004 年时，标记可能左截断。
   这不代表一定缺数据，但使用前必须考虑 2004 年以前的赛季可能未包含。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from add_college_features import (
    KEYS,
    calculate_features,
    candidate_summary,
    clean_identifier,
    find_identity,
    load_college_stats,
    make_player_season_table,
    read_manual_rules,
    require_columns,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SAMPLE_PATH = PROCESSED_DIR / "full_model_sample.csv"
COLLEGE_DATA_START = 2004


def read_sample() -> pd.DataFrame:
    """读取全量基础样本，并检查主键和 NFL 成功标签。"""
    sample = pd.read_csv(
        SAMPLE_PATH,
        dtype={"pfr_player_id": "string", "gsis_id": "string"},
        low_memory=False,
    )
    require_columns(
        sample,
        set(
            KEYS
            + [
                "player_name",
                "college",
                "pfr_player_id",
                "success_500",
            ]
        ),
        "全量基础样本",
    )
    if sample.empty:
        raise ValueError("全量基础样本为空")
    if sample.duplicated(KEYS).any():
        raise ValueError("全量基础样本中存在重复的选秀年份和顺位")
    if sample["success_500"].isna().any():
        raise ValueError("全量基础样本仍有缺失的 NFL 成功标签")
    return sample


def make_summary(audit: pd.DataFrame) -> pd.DataFrame:
    """按选秀届汇总大学身份匹配、特征完整和待核查情况。"""
    rows = []
    for season in sorted(audit["draft_season"].unique()):
        group = audit.loc[audit["draft_season"].eq(season)]
        matched = group["college_match_status"].str.startswith("matched_")
        rows.append(
            {
                "draft_season": season,
                "sample_players": len(group),
                "matched_identity": int(matched.sum()),
                "features_ready": int(group["college_features_ready"].sum()),
                "needs_review": int(group["college_manual_review"].sum()),
                "not_matched": int(
                    group["college_match_status"].eq("not_matched").sum()
                ),
                "school_mismatch": int(
                    group["college_match_status"].eq("school_mismatch_review").sum()
                ),
                "ambiguous_identity": int(
                    group["college_match_status"]
                    .eq("ambiguous_name_school_review")
                    .sum()
                ),
                "possible_career_left_truncation": int(
                    group["college_career_possible_left_truncation"].eq(True).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def run_matching(
    sample: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """对全量样本逐人确认大学身份，并计算最后赛季与生涯特征。"""
    aliases, overrides = read_manual_rules()
    last_college_season = int((sample["draft_season"] - 1).max())
    raw_stats = load_college_stats(last_college_season)
    player_seasons = make_player_season_table(raw_stats)

    audit_rows = []
    feature_rows = []
    for row in sample.itertuples(index=False):
        draft_row = pd.Series(row._asdict())
        draft_season = int(draft_row["draft_season"])
        draft_pick = int(draft_row["draft_pick"])
        manual = overrides.loc[
            overrides["draft_season"].eq(draft_season)
            & overrides["draft_pick"].eq(draft_pick)
        ]
        last_season = (
            int(manual.iloc[0]["cfbd_season"])
            if not manual.empty
            else draft_season - 1
        )
        last_year = player_seasons.loc[player_seasons["season"].eq(last_season)]

        match_audit, candidates = find_identity(
            draft_row, last_year, aliases, overrides
        )
        identity_rows = (
            candidates
            if match_audit["college_match_status"].startswith("matched_")
            else candidates.iloc[0:0]
        )
        college_values, feature_reasons = calculate_features(
            identity_rows, player_seasons, last_season
        )
        if not match_audit["college_match_status"].startswith("matched_"):
            feature_reasons = [match_audit["college_match_status"]]
        features_ready = not feature_reasons
        review_reason = ";".join(feature_reasons)

        first_career_season = college_values["college_career_first_season"]
        possible_left_truncation = (
            pd.NA
            if pd.isna(first_career_season)
            else bool(int(first_career_season) == COLLEGE_DATA_START)
        )
        coverage_note = (
            "CFBD 从 2004 年开始；此前大学赛季可能未包含"
            if possible_left_truncation is True
            else ""
        )
        key_values = {"draft_season": draft_season, "draft_pick": draft_pick}
        feature_row = {
            **key_values,
            "college_last_season": last_season,
            **college_values,
            "college_career_data_start": COLLEGE_DATA_START,
            "college_career_possible_left_truncation": possible_left_truncation,
            "college_features_ready": features_ready,
        }
        audit_row = {
            **key_values,
            "player_name": draft_row["player_name"],
            "college": draft_row["college"],
            "pfr_player_id": clean_identifier(draft_row["pfr_player_id"]),
            "success_500": draft_row["success_500"],
            "college_last_season": last_season,
            **match_audit,
            "college_candidates": candidate_summary(candidates),
            **college_values,
            "college_career_data_start": COLLEGE_DATA_START,
            "college_career_possible_left_truncation": possible_left_truncation,
            "college_career_coverage_note": coverage_note,
            "college_features_ready": features_ready,
            "college_manual_review": not features_ready,
            "college_review_reason": review_reason,
        }
        feature_rows.append(feature_row)
        audit_rows.append(audit_row)

    audit = pd.DataFrame(audit_rows)
    features = pd.DataFrame(feature_rows)
    model_with_college = sample.merge(
        features, on=KEYS, how="left", validate="one_to_one"
    )
    if len(audit) != len(sample) or len(model_with_college) != len(sample):
        raise RuntimeError("大学输出人数与 541 人基础样本不一致")
    if audit.duplicated(KEYS).any() or features.duplicated(KEYS).any():
        raise RuntimeError("全量大学输出中存在重复的年份和顺位")
    if model_with_college["success_500"].isna().any():
        raise RuntimeError("合并大学特征后 NFL 成功标签发生缺失")
    return audit, features, model_with_college


def main() -> None:
    sample = read_sample()
    audit, features, model_with_college = run_matching(sample)
    review = audit.loc[audit["college_manual_review"]].copy()
    summary = make_summary(audit)

    audit_path = PROCESSED_DIR / "full_college_audit.csv"
    review_path = PROCESSED_DIR / "full_college_review.csv"
    model_path = PROCESSED_DIR / "full_model_sample_with_college.csv"
    summary_path = PROCESSED_DIR / "full_college_match_summary.csv"
    audit.to_csv(audit_path, index=False)
    review.to_csv(review_path, index=False)
    model_with_college.to_csv(model_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("全量大学数据匹配与特征计算已完成")
    print(f"基础样本：{len(sample)} 人")
    print(
        "大学身份已匹配："
        f"{audit['college_match_status'].str.startswith('matched_').sum()} 人"
    )
    print(f"大学特征完整：{audit['college_features_ready'].sum()} 人")
    print(f"需要人工核查：{len(review)} 人")
    print(
        "生涯可能左截断："
        f"{audit['college_career_possible_left_truncation'].eq(True).sum()} 人"
    )
    print("\n分年份汇总：")
    print(summary.to_string(index=False))
    print(f"\n大学匹配检查表：{audit_path.relative_to(PROJECT_ROOT)}")
    print(f"待核查名单：{review_path.relative_to(PROJECT_ROOT)}")
    print(f"带大学特征样本：{model_path.relative_to(PROJECT_ROOT)}")
    print(f"分年份汇总：{summary_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
