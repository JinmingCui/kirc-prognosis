"""根据人工缺失决定，生成最终大学特征建模样本。

运行方式：在 PyCharm 中右键本文件，选择 Run 'finalize_college_sample'。
运行前：先成功运行 add_college_features.py。

输入：data/processed/trial_model_sample_with_college.csv
      data/processed/trial_college_audit.csv
      data/manual/college_missing_decisions.csv
输出：data/processed/trial_college_model_sample.csv
      data/processed/college_sample_exclusions.csv
      data/processed/college_final_sample_summary.csv

处理原则：
1. 不修改原始数据、基础试验样本总表或任何人工记录。
2. 大学特征完整的球员进入大学特征建模样本。
3. 仍有大学数据问题的球员，必须有人工决定才能明确排除。
4. 缺失值保持缺失，不填 0，也不从总样本和审计表中悄悄删除。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MANUAL_DIR = PROJECT_ROOT / "data" / "manual"

SAMPLE_PATH = PROCESSED_DIR / "trial_model_sample_with_college.csv"
AUDIT_PATH = PROCESSED_DIR / "trial_college_audit.csv"
DECISIONS_PATH = MANUAL_DIR / "college_missing_decisions.csv"

MODEL_OUTPUT_PATH = PROCESSED_DIR / "trial_college_model_sample.csv"
EXCLUSIONS_OUTPUT_PATH = PROCESSED_DIR / "college_sample_exclusions.csv"
SUMMARY_OUTPUT_PATH = PROCESSED_DIR / "college_final_sample_summary.csv"

KEYS = ["draft_season", "draft_pick"]
DECISION_COLUMNS = [
    "decision",
    "exclusion_reason",
    "source_url",
    "note",
]


def require_columns(
    frame: pd.DataFrame, required: set[str], label: str
) -> None:
    """必要字段不存在时立即停止，避免生成不完整的结果。"""
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{label} 缺少字段：{missing}")


def require_unique_keys(frame: pd.DataFrame, label: str) -> None:
    """选秀年份和顺位合在一起，必须能唯一确定一名球员。"""
    if frame.duplicated(KEYS).any():
        raise ValueError(f"{label} 中存在重复的选秀年份和顺位")


def read_boolean(series: pd.Series, label: str) -> pd.Series:
    """把 CSV 中的 True／False 转成布尔值，并拒绝无法识别的内容。"""
    converted = series.astype("string").str.strip().str.lower().map(
        {"true": True, "false": False}
    )
    if converted.isna().any():
        raise ValueError(f"{label} 中存在空白或无法识别的布尔值")
    return converted.astype(bool)


def clean_identifier(value: object) -> str:
    """把缺失的 PFR 编号统一为空字符串，方便准确核对。"""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def read_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """读取三份输入表，并检查字段、主键和人工决定是否合法。"""
    sample = pd.read_csv(
        SAMPLE_PATH, dtype={"pfr_player_id": "string"}, low_memory=False
    )
    audit = pd.read_csv(
        AUDIT_PATH, dtype={"pfr_player_id": "string"}, low_memory=False
    )
    decisions = pd.read_csv(DECISIONS_PATH, dtype="string").fillna("")

    require_columns(
        sample,
        set(
            KEYS
            + [
                "player_name",
                "college",
                "pfr_player_id",
                "college_features_ready",
            ]
        ),
        "带大学特征的样本",
    )
    require_columns(
        audit,
        set(
            KEYS
            + [
                "player_name",
                "pfr_player_id",
                "college_match_status",
                "college_features_ready",
                "college_manual_review",
                "college_review_reason",
            ]
        ),
        "大学匹配检查表",
    )
    require_columns(
        decisions,
        set(KEYS + ["pfr_player_id"] + DECISION_COLUMNS),
        "大学缺失人工决定",
    )

    if sample.empty or audit.empty:
        raise ValueError("大学样本或大学匹配检查表为空")
    if decisions.empty:
        raise ValueError("大学缺失人工决定为空")

    for frame, label in [
        (sample, "带大学特征的样本"),
        (audit, "大学匹配检查表"),
        (decisions, "大学缺失人工决定"),
    ]:
        require_unique_keys(frame, label)
        frame["draft_season"] = pd.to_numeric(
            frame["draft_season"], errors="raise"
        ).astype(int)
        frame["draft_pick"] = pd.to_numeric(
            frame["draft_pick"], errors="raise"
        ).astype(int)

    required_decision_text = ["pfr_player_id"] + DECISION_COLUMNS
    if decisions[required_decision_text].eq("").any().any():
        raise ValueError("大学缺失人工决定中有空白字段，请补充完整")
    if decisions["decision"].ne("exclude_college_features").any():
        raise ValueError(
            "目前只支持 decision=exclude_college_features 的人工决定"
        )

    sample["college_features_ready"] = read_boolean(
        sample["college_features_ready"], "样本中的 college_features_ready"
    )
    audit["college_features_ready"] = read_boolean(
        audit["college_features_ready"], "检查表中的 college_features_ready"
    )
    audit["college_manual_review"] = read_boolean(
        audit["college_manual_review"], "检查表中的 college_manual_review"
    )

    return sample, audit, decisions


def validate_and_join(
    sample: pd.DataFrame, audit: pd.DataFrame, decisions: pd.DataFrame
) -> pd.DataFrame:
    """按年份和顺位一对一核对三张表，再附上人工处理决定。"""
    sample_keys = sample[KEYS].drop_duplicates()
    audit_keys = audit[KEYS].drop_duplicates()
    key_check = sample_keys.merge(
        audit_keys, on=KEYS, how="outer", indicator=True
    )
    if key_check["_merge"].ne("both").any():
        raise ValueError("大学样本与大学匹配检查表的球员名单不一致")

    audit_columns = KEYS + [
        "pfr_player_id",
        "college_match_status",
        "college_features_ready",
        "college_manual_review",
        "college_review_reason",
    ]
    joined = sample.merge(
        audit[audit_columns],
        on=KEYS,
        how="left",
        validate="one_to_one",
        suffixes=("", "_audit"),
    )

    pfr_mismatch = joined.apply(
        lambda row: clean_identifier(row["pfr_player_id"])
        != clean_identifier(row["pfr_player_id_audit"]),
        axis=1,
    )
    if pfr_mismatch.any():
        names = joined.loc[pfr_mismatch, "player_name"].tolist()
        raise ValueError(f"以下球员的 PFR 编号在两张表中不一致：{names}")

    ready_mismatch = joined["college_features_ready"].ne(
        joined["college_features_ready_audit"]
    )
    if ready_mismatch.any():
        names = joined.loc[ready_mismatch, "player_name"].tolist()
        raise ValueError(f"以下球员的大学特征完整状态不一致：{names}")

    review_mismatch = joined["college_manual_review"].ne(
        ~joined["college_features_ready"]
    )
    if review_mismatch.any():
        names = joined.loc[review_mismatch, "player_name"].tolist()
        raise ValueError(f"以下球员的待核查状态与特征完整状态矛盾：{names}")

    joined = joined.merge(
        decisions[KEYS + ["pfr_player_id"] + DECISION_COLUMNS],
        on=KEYS,
        how="left",
        validate="one_to_one",
        suffixes=("", "_decision"),
    )

    decision_pfr_mismatch = joined["decision"].notna() & joined.apply(
        lambda row: clean_identifier(row["pfr_player_id"])
        != clean_identifier(row["pfr_player_id_decision"]),
        axis=1,
    )
    if decision_pfr_mismatch.any():
        names = joined.loc[decision_pfr_mismatch, "player_name"].tolist()
        raise ValueError(f"以下人工决定的 PFR 编号与样本不一致：{names}")

    return joined


def make_summary(joined: pd.DataFrame) -> pd.DataFrame:
    """按选秀年份汇总大学建模样本的纳入和排除人数。"""
    rows = []
    for season in sorted(joined["draft_season"].unique()):
        group = joined.loc[joined["draft_season"].eq(season)]
        included = group["college_features_ready"]
        excluded = group["decision"].eq("exclude_college_features")
        rows.append(
            {
                "draft_season": season,
                "total_players": len(group),
                "college_model_sample": int(included.sum()),
                "excluded_college_missing": int(excluded.sum()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    sample, audit, decisions = read_inputs()
    joined = validate_and_join(sample, audit, decisions)

    # 每个仍需核查的球员都必须有人工决定，不能无声地消失。
    unresolved = joined.loc[
        joined["college_manual_review"] & joined["decision"].isna()
    ]
    if not unresolved.empty:
        names = unresolved["player_name"].tolist()
        raise ValueError(f"以下球员仍待处理，但缺少人工决定：{names}")

    # 人工决定必须仍对应 not_matched；匹配状态变化后应先复查旧规则。
    stale_decisions = joined.loc[
        joined["decision"].eq("exclude_college_features")
        & (
            ~joined["college_manual_review"]
            | joined["college_match_status"].ne("not_matched")
        )
    ]
    if not stale_decisions.empty:
        names = stale_decisions["player_name"].tolist()
        raise ValueError(f"以下大学缺失决定可能已经过期，请复查：{names}")

    included_mask = joined["college_features_ready"]
    excluded_mask = joined["decision"].eq("exclude_college_features")

    if (included_mask & excluded_mask).any():
        raise RuntimeError("同一球员不能同时进入建模样本和缺失排除名单")
    if len(sample) != int(included_mask.sum() + excluded_mask.sum()):
        raise RuntimeError("大学特征完整人数加明确排除人数不等于样本人数")

    # 只把特征完整的行复制到建模文件；基础试验样本总表保持不变。
    model_sample = joined.loc[included_mask].drop(
        columns=[
            "pfr_player_id_audit",
            "college_features_ready_audit",
            "pfr_player_id_decision",
            "decision",
            "exclusion_reason",
            "source_url",
            "note",
        ],
        errors="ignore",
    )

    exclusion_columns = KEYS + [
        "player_name",
        "college",
        "pfr_player_id",
        "college_match_status",
        "college_review_reason",
        "decision",
        "exclusion_reason",
        "source_url",
        "note",
    ]
    exclusions = joined.loc[excluded_mask, exclusion_columns].copy()
    exclusions = exclusions.sort_values(KEYS).reset_index(drop=True)
    summary = make_summary(joined)

    model_sample.to_csv(MODEL_OUTPUT_PATH, index=False)
    exclusions.to_csv(EXCLUSIONS_OUTPUT_PATH, index=False)
    summary.to_csv(SUMMARY_OUTPUT_PATH, index=False)

    print("大学特征建模样本已定稿")
    print(f"原试验样本：{len(joined)} 人")
    print(f"进入大学特征建模样本：{len(model_sample)} 人")
    print(f"因大学数据缺失明确排除：{len(exclusions)} 人")
    print("\n分年份汇总：")
    print(summary.to_string(index=False))
    print(
        "合计："
        f"{summary['total_players'].sum()} 总数，"
        f"{summary['college_model_sample'].sum()} 纳入，"
        f"{summary['excluded_college_missing'].sum()} 排除"
    )
    print(f"\n大学建模样本：{MODEL_OUTPUT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"缺失排除名单：{EXCLUSIONS_OUTPUT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"最终人数汇总：{SUMMARY_OUTPUT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
