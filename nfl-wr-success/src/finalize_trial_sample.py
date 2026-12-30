"""根据匹配结果和人工核查决定，生成最终三届试验样本。

运行前：先运行更新后的 build_trial_dataset.py。
本程序只读取结果，不修改任何原始数据或人工核查记录。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DECISIONS_PATH = (
    PROJECT_ROOT / "data" / "manual" / "combine_review_decisions.csv"
)
OUTCOME_DECISIONS_PATH = (
    PROJECT_ROOT / "data" / "manual" / "nfl_outcome_review_decisions.csv"
)
KEYS = ["draft_season", "draft_pick"]
DECISION_COLUMNS = [
    "decision",
    "exclusion_reason",
    "confirmation_source",
    "confirmation_date",
]


def read_decisions(path: Path, allowed_reason: str, label: str) -> pd.DataFrame:
    """读取一类人工排除决定，并检查必填字段和排除原因。"""
    decisions = pd.read_csv(path, dtype={"pfr_player_id": "string"})
    required = set(KEYS + ["pfr_player_id", "player_name"] + DECISION_COLUMNS)
    missing = sorted(required - set(decisions.columns))
    if missing:
        raise ValueError(f"{label} 缺少字段：{missing}")
    if decisions.duplicated(KEYS).any():
        raise ValueError(f"{label} 中存在重复的赛季和顺位")
    if decisions["decision"].ne("exclude").any():
        raise ValueError(f"{label} 目前只支持 decision=exclude")
    if decisions["exclusion_reason"].ne(allowed_reason).any():
        raise ValueError(f"{label} 的排除原因应统一为 {allowed_reason}")
    return decisions


def read_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    audit = pd.read_csv(
        PROCESSED_DIR / "player_matching_audit.csv",
        dtype={"pfr_player_id": "string", "gsis_id": "string"},
        low_memory=False,
    )
    outcomes = pd.read_csv(
        PROCESSED_DIR / "trial_wr_outcomes.csv",
        dtype={"pfr_player_id": "string", "gsis_id": "string"},
        low_memory=False,
    )
    combine_decisions = read_decisions(
        DECISIONS_PATH, "no_combine", "Combine 人工排除记录"
    )
    outcome_decisions = read_decisions(
        OUTCOME_DECISIONS_PATH,
        "nfl_position_change_db",
        "NFL 结果人工排除记录",
    )
    decisions = pd.concat(
        [combine_decisions, outcome_decisions], ignore_index=True
    )
    if decisions.duplicated(KEYS).any():
        raise ValueError("两类人工排除记录之间存在重复的赛季和顺位")

    return audit, outcomes, decisions


def attach_decisions(
    frame: pd.DataFrame, decisions: pd.DataFrame, label: str
) -> pd.DataFrame:
    required = set(KEYS + ["player_name", "manual_review", "success_500"])
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{label} 缺少字段：{missing}")

    merged = frame.merge(
        decisions[KEYS + DECISION_COLUMNS],
        on=KEYS,
        how="left",
        validate="one_to_one",
        suffixes=("", "_decision"),
    )
    return merged


def validate_decision_identities(
    audit: pd.DataFrame, decisions: pd.DataFrame
) -> None:
    """人工决定必须对应真实球员，且 PFR 编号和姓名都一致。"""
    checked = decisions.merge(
        audit[KEYS + ["pfr_player_id", "player_name"]],
        on=KEYS,
        how="left",
        validate="one_to_one",
        suffixes=("_decision", "_audit"),
        indicator=True,
    )
    if checked["_merge"].ne("both").any():
        keys = checked.loc[checked["_merge"].ne("both"), KEYS].to_dict("records")
        raise ValueError(f"以下人工排除决定找不到对应球员：{keys}")

    pfr_mismatch = checked["pfr_player_id_decision"].fillna("").ne(
        checked["pfr_player_id_audit"].fillna("")
    )
    name_mismatch = checked["player_name_decision"].ne(
        checked["player_name_audit"]
    )
    if (pfr_mismatch | name_mismatch).any():
        names = checked.loc[
            pfr_mismatch | name_mismatch, "player_name_decision"
        ].tolist()
        raise ValueError(f"以下人工排除决定的编号或姓名不一致：{names}")


def main() -> None:
    audit, outcomes, decisions = read_inputs()
    validate_decision_identities(audit, decisions)
    audit_with_decisions = attach_decisions(audit, decisions, "匹配检查表")
    outcomes_with_decisions = attach_decisions(outcomes, decisions, "三年结果表")

    # 所有仍需人工检查的球员都必须有明确决定，避免悄悄删除未知问题。
    unresolved = audit_with_decisions.loc[
        audit_with_decisions["manual_review"]
        & audit_with_decisions["decision"].isna()
    ]
    if not unresolved.empty:
        names = unresolved["player_name"].tolist()
        raise ValueError(
            "仍有未处理的人工检查项。请先重新运行更新后的 "
            f"build_trial_dataset.py，或补充核查决定：{names}"
        )

    # 无 Combine 的排除决定只应在匹配仍待核查时生效。
    # NFL 位置转换是独立的人工排除原因，不要求 manual_review=True。
    stale_decisions = audit_with_decisions.loc[
        audit_with_decisions["decision"].eq("exclude")
        & audit_with_decisions["exclusion_reason"].eq("no_combine")
        & ~audit_with_decisions["manual_review"]
    ]
    if not stale_decisions.empty:
        names = stale_decisions["player_name"].tolist()
        raise ValueError(f"以下人工排除规则可能已经过期，请复查：{names}")

    eligible_mask = (
        ~outcomes_with_decisions["manual_review"]
        & outcomes_with_decisions["success_500"].notna()
        & outcomes_with_decisions["decision"].isna()
    )
    model_sample = outcomes_with_decisions.loc[eligible_mask].copy()
    model_sample = model_sample.drop(columns=DECISION_COLUMNS, errors="ignore")

    exclusions = audit_with_decisions.loc[
        audit_with_decisions["decision"].eq("exclude")
    ].copy()

    if len(model_sample) + len(exclusions) != len(audit):
        raise RuntimeError("建模样本数加排除数不等于原始人数，请检查标签和决定")

    summary_rows = []
    for season in sorted(audit_with_decisions["draft_season"].unique()):
        audit_season = audit_with_decisions.loc[
            audit_with_decisions["draft_season"].eq(season)
        ]
        sample_season = model_sample.loc[model_sample["draft_season"].eq(season)]
        exclusion_season = exclusions.loc[exclusions["draft_season"].eq(season)]
        successes = int(sample_season["success_500"].sum())
        summary_rows.append(
            {
                "draft_season": season,
                "total_drafted_wr": len(audit_season),
                "model_sample": len(sample_season),
                "excluded_no_combine": int(
                    exclusion_season["exclusion_reason"].eq("no_combine").sum()
                ),
                "excluded_nfl_position_change_db": int(
                    exclusion_season["exclusion_reason"]
                    .eq("nfl_position_change_db")
                    .sum()
                ),
                "success_500": successes,
                "not_success_500": len(sample_season) - successes,
            }
        )
    summary = pd.DataFrame(summary_rows)

    model_sample_path = PROCESSED_DIR / "trial_model_sample.csv"
    exclusions_path = PROCESSED_DIR / "sample_exclusions.csv"
    summary_path = PROCESSED_DIR / "trial_sample_summary.csv"

    model_sample.to_csv(model_sample_path, index=False)
    exclusions.to_csv(exclusions_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("三届试验样本已定稿")
    print(f"原始外接手：{len(audit)}")
    print(f"进入试验样本：{len(model_sample)}")
    print(
        "因未参加 Combine 排除："
        f"{exclusions['exclusion_reason'].eq('no_combine').sum()}"
    )
    print(
        "因进入 NFL 后改打 DB 排除："
        f"{exclusions['exclusion_reason'].eq('nfl_position_change_db').sum()}"
    )
    print(f"成功：{int(model_sample['success_500'].sum())}")
    print(
        "未成功："
        f"{len(model_sample) - int(model_sample['success_500'].sum())}"
    )
    print(f"试验样本：{model_sample_path.relative_to(PROJECT_ROOT)}")
    print(f"排除记录：{exclusions_path.relative_to(PROJECT_ROOT)}")
    print(f"分年份汇总：{summary_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
