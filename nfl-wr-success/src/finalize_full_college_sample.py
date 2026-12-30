"""定稿 2005—2023 届大学特征建模样本及排除记录。

运行方式：在 PyCharm 中右键本文件，选择 Run 'finalize_full_college_sample'。
运行前：成功运行 add_full_college_features.py，生成最新大学匹配结果。

输入：data/processed/full_model_sample_with_college.csv
      data/processed/full_college_audit.csv
      data/manual/college_missing_decisions.csv
输出：data/processed/full_college_model_sample.csv
      data/processed/full_college_sample_exclusions.csv
      data/processed/full_college_sample_summary.csv

样本边界：
1. 541 人基础总表不变，基础模型仍可使用全部 541 人。
2. 大学增量模型只使用身份和大学特征均确认完整的 378 人。
3. 18 名 2010 年以后未匹配球员按个人核查决定排除大学特征。
4. 2005—2009 届其余 145 人统一标为早期 CFBD 覆盖不足，不逐人猜测原因。
5. 缺失的大学特征不填 0，也不从 541 人基础总表中悄悄删除。
6. 后续比较基础特征与大学增量价值时，必须在相同的 378 人上重算基础模型。

本程序不修改原始数据、匹配审计表、人工决定或任何三届试验文件。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from add_college_features import KEYS, require_columns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DECISIONS_PATH = (
    PROJECT_ROOT / "data" / "manual" / "college_missing_decisions.csv"
)
SAMPLE_PATH = PROCESSED_DIR / "full_model_sample_with_college.csv"
AUDIT_PATH = PROCESSED_DIR / "full_college_audit.csv"

EARLY_LAST_DRAFT_SEASON = 2009
EARLY_REASON = "cfbd_early_coverage_insufficient"
ALLOWED_DECISION_REASONS = {
    "cfbd_player_missing",
    "college_position_qb_and_cfbd_missing",
}
EXPECTED_TOTAL = 541
EXPECTED_READY = 378
EXPECTED_INDIVIDUAL_EXCLUSIONS = 18
EXPECTED_EARLY_EXCLUSIONS = 145

# 这些是进入模型前必须真实存在的大学数值特征；缺失不能改写为 0。
REQUIRED_COLLEGE_FEATURES = [
    "college_last_receptions",
    "college_last_receiving_yards",
    "college_last_receiving_tds",
    "college_last_yards_per_reception",
    "college_last_team_receiving_yards",
    "college_last_team_yards_share",
    "college_career_seasons",
    "college_career_receptions",
    "college_career_receiving_yards",
    "college_career_receiving_tds",
    "college_career_yards_per_reception",
]
DECISION_COLUMNS = [
    "decision",
    "exclusion_reason",
    "source_url",
    "note",
]


def read_boolean(series: pd.Series, label: str) -> pd.Series:
    """严格读取布尔列，避免把字符串 False 当成真值。"""
    if pd.api.types.is_bool_dtype(series.dtype):
        return series
    mapped = series.astype("string").str.strip().str.lower().map(
        {"true": True, "false": False}
    )
    if mapped.isna().any():
        raise ValueError(f"{label} 含有无法识别的布尔值")
    return mapped.astype(bool)


def read_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """读取样本、匹配审计和个人决定，并检查字段与主键。"""
    sample = pd.read_csv(
        SAMPLE_PATH,
        dtype={"pfr_player_id": "string", "gsis_id": "string"},
        low_memory=False,
    )
    audit = pd.read_csv(
        AUDIT_PATH,
        dtype={"pfr_player_id": "string"},
        low_memory=False,
    )
    decisions = pd.read_csv(
        DECISIONS_PATH,
        dtype={"pfr_player_id": "string"},
    )

    require_columns(
        sample,
        set(
            KEYS
            + [
                "player_name",
                "pfr_player_id",
                "success_500",
                "college_features_ready",
            ]
            + REQUIRED_COLLEGE_FEATURES
        ),
        "带大学特征的基础样本",
    )
    require_columns(
        audit,
        set(
            KEYS
            + [
                "player_name",
                "pfr_player_id",
                "success_500",
                "college_match_status",
                "college_features_ready",
                "college_manual_review",
            ]
        ),
        "全量大学匹配审计表",
    )
    require_columns(
        decisions,
        set(KEYS + ["pfr_player_id"] + DECISION_COLUMNS),
        "大学数据个人排除决定",
    )

    for frame, label in [
        (sample, "带大学特征的基础样本"),
        (audit, "全量大学匹配审计表"),
        (decisions, "大学数据个人排除决定"),
    ]:
        if frame.duplicated(KEYS).any():
            raise ValueError(f"{label}中存在重复的选秀年份和顺位")

    sample = sample.sort_values(KEYS).reset_index(drop=True)
    audit = audit.sort_values(KEYS).reset_index(drop=True)
    if not sample[KEYS].equals(audit[KEYS]):
        raise ValueError("基础样本与大学匹配审计表的球员主键不一致")
    if sample["success_500"].isna().any() or audit["success_500"].isna().any():
        raise ValueError("输入表仍有缺失的 NFL 成功标签")
    if decisions["decision"].ne("exclude_college_features").any():
        raise ValueError("个人决定只支持 decision=exclude_college_features")
    invalid_reasons = set(decisions["exclusion_reason"]) - ALLOWED_DECISION_REASONS
    if invalid_reasons:
        raise ValueError(f"个人决定含未知排除原因：{sorted(invalid_reasons)}")

    sample_ready = read_boolean(sample["college_features_ready"], "样本特征完整标记")
    audit_ready = read_boolean(audit["college_features_ready"], "审计特征完整标记")
    if not sample_ready.equals(audit_ready):
        raise ValueError("基础样本与审计表的大学特征完整标记不一致")
    audit["college_features_ready"] = audit_ready
    audit["college_manual_review"] = read_boolean(
        audit["college_manual_review"], "大学人工检查标记"
    )
    return sample, audit, decisions


def validate_decision_identities(
    audit: pd.DataFrame, decisions: pd.DataFrame
) -> None:
    """每条个人决定必须对应审计表中的同一名 PFR 球员。"""
    checked = decisions.merge(
        audit[KEYS + ["pfr_player_id"]],
        on=KEYS,
        how="left",
        validate="one_to_one",
        suffixes=("_decision", "_audit"),
        indicator=True,
    )
    if checked["_merge"].ne("both").any():
        keys = checked.loc[checked["_merge"].ne("both"), KEYS].to_dict("records")
        raise ValueError(f"以下大学排除决定找不到对应球员：{keys}")
    mismatch = checked["pfr_player_id_decision"].fillna("").ne(
        checked["pfr_player_id_audit"].fillna("")
    )
    if mismatch.any():
        keys = checked.loc[mismatch, KEYS].to_dict("records")
        raise ValueError(f"以下大学排除决定的 PFR 编号不一致：{keys}")


def classify_players(
    audit: pd.DataFrame, decisions: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """把 541 人唯一分为特征完整、个人排除和早期覆盖排除三类。"""
    combined = audit.merge(
        decisions[KEYS + DECISION_COLUMNS],
        on=KEYS,
        how="left",
        validate="one_to_one",
    )
    ready = combined["college_features_ready"]
    early = combined["draft_season"].le(EARLY_LAST_DRAFT_SEASON) & ~ready
    individual = combined["decision"].eq("exclude_college_features") & ~ready

    # 个人排除只能作用于 2010 年以后仍未匹配的球员，防止旧决定误删新匹配。
    stale = combined.loc[
        combined["decision"].notna()
        & (
            ready
            | combined["draft_season"].le(EARLY_LAST_DRAFT_SEASON)
            | combined["college_match_status"].ne("not_matched")
        )
    ]
    if not stale.empty:
        names = stale["player_name"].tolist()
        raise ValueError(f"以下大学个人排除决定已过期或身份状态异常：{names}")

    # 早期统一规则只处理 not_matched；其他异常不能借覆盖不足之名略过。
    early_other_issue = combined.loc[
        early & combined["college_match_status"].ne("not_matched")
    ]
    if not early_other_issue.empty:
        names = early_other_issue["player_name"].tolist()
        raise ValueError(f"早期球员存在其他匹配问题，需先人工核查：{names}")

    unresolved = combined.loc[~ready & ~early & ~individual]
    if not unresolved.empty:
        names = unresolved["player_name"].tolist()
        raise ValueError(f"以下球员仍未归类，不能生成定稿样本：{names}")
    if (early & individual).any() or (ready & (early | individual)).any():
        raise RuntimeError("大学样本分类出现重叠")
    if not (ready | early | individual).all():
        raise RuntimeError("大学样本分类没有覆盖全部基础球员")
    return combined, ready, early, individual


def make_exclusions(
    combined: pd.DataFrame, early: pd.Series, individual: pd.Series
) -> pd.DataFrame:
    """生成 163 人的大学特征排除表，并保留个人证据或统一规则说明。"""
    exclusions = combined.loc[early | individual].copy()
    exclusions["exclusion_basis"] = "individual_review"
    exclusions.loc[early.loc[exclusions.index], "exclusion_basis"] = (
        "early_coverage_rule"
    )
    exclusions["decision"] = exclusions["decision"].fillna(
        "exclude_college_features"
    )
    exclusions["exclusion_reason"] = exclusions["exclusion_reason"].fillna(
        EARLY_REASON
    )
    early_note = (
        "2005—2009 届未匹配球员统一归为早期 CFBD 覆盖不足；"
        "不逐人推定缺失原因，大学特征保留缺失而不填 0"
    )
    exclusions["note"] = exclusions["note"].fillna(early_note)
    return exclusions


def make_summary(
    combined: pd.DataFrame,
    ready: pd.Series,
    early: pd.Series,
    individual: pd.Series,
) -> pd.DataFrame:
    """按选秀届汇总基础人数、大学样本人数、排除原因和成功标签。"""
    rows = []
    for season in sorted(combined["draft_season"].unique()):
        in_year = combined["draft_season"].eq(season)
        year = combined.loc[in_year]
        year_ready = ready.loc[in_year]
        year_early = early.loc[in_year]
        year_individual = individual.loc[in_year]
        successes = int(year.loc[year_ready, "success_500"].sum())
        rows.append(
            {
                "draft_season": int(season),
                "base_sample_players": len(year),
                "college_model_sample": int(year_ready.sum()),
                "excluded_early_coverage": int(year_early.sum()),
                "excluded_individual_total": int(year_individual.sum()),
                "excluded_cfbd_player_missing": int(
                    (
                        year_individual
                        & year["exclusion_reason"].eq("cfbd_player_missing")
                    ).sum()
                ),
                "excluded_college_position_qb": int(
                    (
                        year_individual
                        & year["exclusion_reason"].eq(
                            "college_position_qb_and_cfbd_missing"
                        )
                    ).sum()
                ),
                "unresolved_players": int(
                    (~year_ready & ~year_early & ~year_individual).sum()
                ),
                "success_500": successes,
                "not_success_500": int(year_ready.sum()) - successes,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    sample, audit, decisions = read_inputs()
    validate_decision_identities(audit, decisions)
    combined, ready, early, individual = classify_players(audit, decisions)

    # 样本和审计已按相同主键排序，因此可安全使用同一组布尔标记。
    college_sample = sample.loc[ready].copy()
    exclusions = make_exclusions(combined, early, individual)
    summary = make_summary(combined, ready, early, individual)

    if len(sample) != EXPECTED_TOTAL:
        raise RuntimeError(f"基础样本应为 {EXPECTED_TOTAL} 人，实际为 {len(sample)} 人")
    if len(college_sample) != EXPECTED_READY:
        raise RuntimeError(
            f"大学特征完整人数应为 {EXPECTED_READY} 人，实际为 {len(college_sample)} 人"
        )
    if int(individual.sum()) != EXPECTED_INDIVIDUAL_EXCLUSIONS:
        raise RuntimeError(
            "个人排除人数应为 "
            f"{EXPECTED_INDIVIDUAL_EXCLUSIONS} 人，实际为 {int(individual.sum())} 人"
        )
    if int(early.sum()) != EXPECTED_EARLY_EXCLUSIONS:
        raise RuntimeError(
            "早期覆盖排除人数应为 "
            f"{EXPECTED_EARLY_EXCLUSIONS} 人，实际为 {int(early.sum())} 人"
        )
    if len(college_sample) + len(exclusions) != len(sample):
        raise RuntimeError("大学样本人数加排除人数不等于 541 人基础样本")
    if college_sample[REQUIRED_COLLEGE_FEATURES].isna().any().any():
        missing = college_sample[REQUIRED_COLLEGE_FEATURES].isna().sum()
        missing = missing[missing.gt(0)].to_dict()
        raise RuntimeError(f"大学建模样本仍有缺失特征，不能填 0 代替：{missing}")
    if college_sample.duplicated(KEYS).any() or exclusions.duplicated(KEYS).any():
        raise RuntimeError("定稿输出中存在重复的选秀年份和顺位")

    model_path = PROCESSED_DIR / "full_college_model_sample.csv"
    exclusions_path = PROCESSED_DIR / "full_college_sample_exclusions.csv"
    summary_path = PROCESSED_DIR / "full_college_sample_summary.csv"
    college_sample.to_csv(model_path, index=False)
    exclusions.to_csv(exclusions_path, index=False)
    summary.to_csv(summary_path, index=False)

    successes = int(college_sample["success_500"].sum())
    print("2005—2023 届大学特征建模样本已定稿")
    print(f"基础样本保持不变：{len(sample)} 人")
    print(f"大学特征完整并进入大学模型：{len(college_sample)} 人")
    print(f"个人核查后排除大学特征：{int(individual.sum())} 人")
    print(f"早期 CFBD 覆盖不足排除：{int(early.sum())} 人")
    print(f"未归类球员：{int(summary['unresolved_players'].sum())} 人")
    print(f"大学模型中成功：{successes} 人")
    print(f"大学模型中未成功：{len(college_sample) - successes} 人")
    print("\n分年份汇总：")
    print(summary.to_string(index=False))
    print(f"\n大学建模样本：{model_path.relative_to(PROJECT_ROOT)}")
    print(f"大学特征排除记录：{exclusions_path.relative_to(PROJECT_ROOT)}")
    print(f"分年份汇总：{summary_path.relative_to(PROJECT_ROOT)}")
    print("\n注意：基础模型仍使用 541 人；大学增量价值比较须在同一 378 人样本上进行。")


if __name__ == "__main__":
    main()
