"""为三届试验外接手匹配大学接球数据，并生成大学特征。

运行方式：在 PyCharm 中右键本文件，选择 Run 'add_college_features'。
输入：data/processed/trial_model_sample.csv
      data/raw/cfbd/player_season_receiving/cfbd_receiving_2004.csv 至 2019.csv
输出：data/processed/trial_college_audit.csv
      data/processed/trial_college_review.csv
      data/processed/trial_model_sample_with_college.csv
      data/processed/college_match_summary.csv

匹配原则：
1. 最后大学赛季默认是选秀前一年，即 2009、2014、2019 年。
2. 如果球员因转学停赛等原因缺席该年，必须用人工规则注明最后实际参赛赛季。
3. 先用最后赛季的规范化姓名和学校寻找球员，再用 CFBD playerId 串联生涯。
4. 学校别名和姓名别名只能通过 data/manual/ 中的人工规则确认。
5. 同名多人、学校不一致、找不到记录等情况全部保留并标记，不自动猜身份。
6. 未匹配或统计数据缺失时不填 0；只有真实的统计值 0 才保留为 0。
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COLLEGE_DIR = (
    PROJECT_ROOT / "data" / "raw" / "cfbd" / "player_season_receiving"
)
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MANUAL_DIR = PROJECT_ROOT / "data" / "manual"
SAMPLE_PATH = PROCESSED_DIR / "trial_model_sample.csv"
ALIASES_PATH = MANUAL_DIR / "college_school_aliases.csv"
OVERRIDES_PATH = MANUAL_DIR / "college_match_overrides.csv"

KEYS = ["draft_season", "draft_pick"]
REQUIRED_STATS = ["REC", "YDS", "TD"]
IDENTITY_COLUMNS = ["season", "playerId", "player", "team"]
COLLEGE_VALUE_COLUMNS = [
    "college_cfbd_player_id",
    "college_cfbd_player_name",
    "college_cfbd_team",
    "college_cfbd_conference",
    "college_cfbd_position",
    "college_last_receptions",
    "college_last_receiving_yards",
    "college_last_receiving_tds",
    "college_last_yards_per_reception",
    "college_last_team_receiving_yards",
    "college_last_team_yards_share",
    "college_career_first_season",
    "college_career_seasons",
    "college_career_teams",
    "college_career_receptions",
    "college_career_receiving_yards",
    "college_career_receiving_tds",
    "college_career_yards_per_reception",
]


def clean_identifier(value: object) -> str:
    """把缺失编号统一为空字符串，避免把 nan 当作真实编号。"""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def normalize_text(value: object) -> str:
    """统一大小写并去掉标点和空格，但不擅自删除姓名后缀。"""
    if value is None or pd.isna(value):
        return ""
    ascii_text = (
        unicodedata.normalize("NFKD", str(value))
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    return re.sub(r"[^a-z0-9]+", "", ascii_text.lower())


def require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    """输入表缺少必要字段时立即停止，避免生成看似正常的错误结果。"""
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{label} 缺少字段：{missing}")


def read_sample() -> pd.DataFrame:
    """读取已定稿的试验样本，并检查主键和成功标签。"""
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
        "试验样本",
    )
    if sample.empty:
        raise ValueError("试验样本为空")
    if sample.duplicated(KEYS).any():
        raise ValueError("试验样本中存在重复的选秀年份和顺位")
    if sample["success_500"].isna().any():
        raise ValueError("试验样本中仍有缺失的成功标签")
    return sample


def read_manual_rules() -> tuple[pd.DataFrame, pd.DataFrame]:
    """读取学校别名和人工身份规则；空文件表示暂时没有人工规则。"""
    aliases = pd.read_csv(ALIASES_PATH, dtype="string").fillna("")
    overrides = pd.read_csv(OVERRIDES_PATH, dtype="string").fillna("")

    require_columns(
        aliases, {"draft_college", "cfbd_team", "note"}, "学校别名规则"
    )
    require_columns(
        overrides,
        {
            "draft_season",
            "draft_pick",
            "pfr_player_id",
            "cfbd_player_id",
            "cfbd_player_name",
            "cfbd_team",
            "cfbd_season",
            "source_url",
            "note",
        },
        "人工大学匹配规则",
    )

    if not aliases.empty:
        if aliases[["draft_college", "cfbd_team"]].eq("").any().any():
            raise ValueError("学校别名规则中的 draft_college 和 cfbd_team 不能为空")
        if aliases.duplicated(["draft_college", "cfbd_team"]).any():
            raise ValueError("学校别名规则中存在重复记录")

    if not overrides.empty:
        if overrides.duplicated(KEYS).any():
            raise ValueError("人工大学匹配规则中存在重复的选秀年份和顺位")
        required_text = [
            "draft_season",
            "draft_pick",
            "pfr_player_id",
            "cfbd_player_id",
            "cfbd_player_name",
            "cfbd_team",
            "cfbd_season",
            "source_url",
            "note",
        ]
        if overrides[required_text].eq("").any().any():
            raise ValueError("人工大学匹配规则的所有字段都必须填写")
        overrides["draft_season"] = pd.to_numeric(
            overrides["draft_season"], errors="raise"
        ).astype(int)
        overrides["draft_pick"] = pd.to_numeric(
            overrides["draft_pick"], errors="raise"
        ).astype(int)
        overrides["cfbd_season"] = pd.to_numeric(
            overrides["cfbd_season"], errors="raise"
        ).astype(int)

    return aliases, overrides


def load_college_stats(last_season: int) -> pd.DataFrame:
    """读取 2004 年至最后试验大学赛季的长表数据。"""
    frames: list[pd.DataFrame] = []
    for season in range(2004, last_season + 1):
        path = COLLEGE_DIR / f"cfbd_receiving_{season}.csv"
        if not path.exists():
            raise FileNotFoundError(f"缺少大学数据文件：{path}")
        frame = pd.read_csv(
            path,
            dtype={
                "playerId": "string",
                "player": "string",
                "position": "string",
                "team": "string",
                "conference": "string",
                "category": "string",
                "statType": "string",
            },
        )
        require_columns(
            frame,
            {
                "season",
                "playerId",
                "player",
                "position",
                "team",
                "conference",
                "category",
                "statType",
                "stat",
            },
            path.name,
        )
        if frame.empty:
            raise ValueError(f"{path.name} 是空文件")
        if not frame["season"].eq(season).all():
            raise ValueError(f"{path.name} 内含其他赛季的数据")
        if not frame["category"].eq("receiving").all():
            raise ValueError(f"{path.name} 内含非接球分类的数据")
        frames.append(frame)

    stats = pd.concat(frames, ignore_index=True)
    stats["playerId"] = stats["playerId"].str.strip()
    stats["season"] = pd.to_numeric(stats["season"], errors="raise").astype(int)
    stats["stat"] = pd.to_numeric(stats["stat"], errors="raise")
    if stats["playerId"].eq("").any() or stats["playerId"].isna().any():
        raise ValueError("大学数据中存在缺失的 playerId")
    return stats


def make_player_season_table(stats: pd.DataFrame) -> pd.DataFrame:
    """把 REC、YDS、TD 等长表统计转成名球员每队每季一行。"""
    duplicate_key = IDENTITY_COLUMNS + ["statType"]
    duplicated = stats.duplicated(duplicate_key, keep=False)
    if duplicated.any():
        examples = stats.loc[duplicated, duplicate_key].head().to_dict("records")
        raise ValueError(f"大学长表存在重复统计，请先检查：{examples}")

    metadata = stats[
        IDENTITY_COLUMNS + ["position", "conference"]
    ].drop_duplicates()
    if metadata.duplicated(IDENTITY_COLUMNS).any():
        raise ValueError("同一球员同队同季出现多个位置或联盟，请先检查原始数据")

    wide = stats.pivot(
        index=IDENTITY_COLUMNS,
        columns="statType",
        values="stat",
    ).reset_index()
    wide = metadata.merge(
        wide, on=IDENTITY_COLUMNS, how="left", validate="one_to_one"
    )
    for stat_type in REQUIRED_STATS:
        if stat_type not in wide.columns:
            wide[stat_type] = pd.NA

    wide["normalized_name"] = wide["player"].map(normalize_text)
    wide["normalized_team"] = wide["team"].map(normalize_text)
    return wide


def format_stat(value: object) -> str:
    """把候选人的统计值转成便于人工检查的短文本。"""
    if value is None or pd.isna(value):
        return "NA"
    number = float(value)
    return str(int(number)) if number.is_integer() else str(number)


def candidate_summary(candidates: pd.DataFrame) -> str:
    """列出候选人的编号、学校及三项核心统计，供人工核对。"""
    if candidates.empty:
        return ""
    return "; ".join(
        f"{row.playerId}|{row.player}|{row.team}|{row.position}|"
        f"REC={format_stat(row.REC)},YDS={format_stat(row.YDS)},"
        f"TD={format_stat(row.TD)}"
        for row in candidates.itertuples(index=False)
    )


def find_identity(
    draft_row: pd.Series,
    last_year: pd.DataFrame,
    aliases: pd.DataFrame,
    overrides: pd.DataFrame,
) -> tuple[dict, pd.DataFrame]:
    """返回最后大学赛季的匹配状态、审计信息和身份候选行。"""
    season = int(draft_row["draft_season"])
    pick = int(draft_row["draft_pick"])
    pfr_id = clean_identifier(draft_row["pfr_player_id"])
    manual = overrides.loc[
        overrides["draft_season"].eq(season) & overrides["draft_pick"].eq(pick)
    ]

    audit = {
        "college_match_status": "not_matched",
        "college_match_method": "",
        "college_candidate_count": 0,
        "college_id_candidate_count": 0,
        "college_match_note": "",
    }

    if not manual.empty:
        rule = manual.iloc[0]
        if clean_identifier(rule["pfr_player_id"]) != pfr_id:
            raise ValueError(f"{draft_row['player_name']} 的人工规则 PFR 编号不一致")
        candidates = last_year.loc[
            last_year["playerId"].eq(clean_identifier(rule["cfbd_player_id"]))
        ]
        if not candidates.empty:
            expected_name = clean_identifier(rule["cfbd_player_name"])
            expected_team = clean_identifier(rule["cfbd_team"])
            if not candidates["player"].eq(expected_name).all():
                raise ValueError(f"{draft_row['player_name']} 的人工规则姓名与 CFBD 不一致")
            if not candidates["team"].eq(expected_team).all():
                raise ValueError(f"{draft_row['player_name']} 的人工规则学校与 CFBD 不一致")
            audit["college_match_status"] = "matched_manual_override"
            audit["college_match_method"] = "manual_player_id"
            audit["college_match_note"] = (
                f"{rule['note']} Source: {rule['source_url']}"
            )
        else:
            audit["college_match_status"] = "manual_override_not_found"
            audit["college_match_note"] = "人工规则中的 playerId 在最后赛季没有出现"
        audit["college_candidate_count"] = len(candidates)
        audit["college_id_candidate_count"] = candidates["playerId"].nunique()
        return audit, candidates

    normalized_name = normalize_text(draft_row["player_name"])
    normalized_college = normalize_text(draft_row["college"])
    name_candidates = last_year.loc[
        last_year["normalized_name"].eq(normalized_name)
    ]

    allowed_teams = {normalized_college}
    alias_rows = aliases.loc[
        aliases["draft_college"].map(normalize_text).eq(normalized_college)
    ]
    allowed_teams.update(alias_rows["cfbd_team"].map(normalize_text))

    school_candidates = name_candidates.loc[
        name_candidates["normalized_team"].isin(allowed_teams)
    ]
    candidate_ids = school_candidates["playerId"].unique()

    if len(candidate_ids) == 1:
        player_id = candidate_ids[0]
        identity_rows = last_year.loc[last_year["playerId"].eq(player_id)]
        used_alias = not school_candidates["normalized_team"].eq(
            normalized_college
        ).any()
        audit["college_match_status"] = "matched_name_school"
        audit["college_match_method"] = (
            "name_and_school_alias" if used_alias else "name_and_school"
        )
        audit["college_candidate_count"] = len(identity_rows)
        audit["college_id_candidate_count"] = 1
        return audit, identity_rows

    if len(candidate_ids) > 1:
        audit["college_match_status"] = "ambiguous_name_school_review"
        audit["college_match_note"] = "同名同校对应多个 playerId，不能自动选择"
        candidates = school_candidates
    elif not name_candidates.empty:
        audit["college_match_status"] = "school_mismatch_review"
        audit["college_match_note"] = (
            "最后赛季有同名球员，但学校不一致；请核对别名、转学或学籍赛季"
        )
        candidates = name_candidates
    else:
        audit["college_match_note"] = "最后赛季没有找到规范化姓名相同的记录"
        candidates = name_candidates

    audit["college_candidate_count"] = len(candidates)
    audit["college_id_candidate_count"] = candidates["playerId"].nunique()
    return audit, candidates


def joined_unique(rows: pd.DataFrame, column: str) -> str:
    """把球员经历中的多个非空值去重后连接。"""
    values = sorted(
        {
            clean_identifier(value)
            for value in rows[column]
            if clean_identifier(value)
        }
    )
    return "; ".join(values)


def calculate_features(
    identity_rows: pd.DataFrame,
    player_seasons: pd.DataFrame,
    last_season: int,
) -> tuple[dict, list[str]]:
    """根据已确认身份计算最后赛季、球队占比和大学生涯特征。"""
    values = {column: pd.NA for column in COLLEGE_VALUE_COLUMNS}
    reasons: list[str] = []
    if identity_rows.empty:
        return values, reasons

    player_id = clean_identifier(identity_rows.iloc[0]["playerId"])
    values["college_cfbd_player_id"] = player_id
    values["college_cfbd_player_name"] = joined_unique(identity_rows, "player")
    values["college_cfbd_team"] = joined_unique(identity_rows, "team")
    values["college_cfbd_conference"] = joined_unique(identity_rows, "conference")
    values["college_cfbd_position"] = joined_unique(identity_rows, "position")

    final_missing = identity_rows[REQUIRED_STATS].isna().any().any()
    if final_missing:
        reasons.append("last_season_missing_stats")
    final_stats = identity_rows[REQUIRED_STATS].sum(min_count=1)
    values["college_last_receptions"] = final_stats["REC"]
    values["college_last_receiving_yards"] = final_stats["YDS"]
    values["college_last_receiving_tds"] = final_stats["TD"]

    receptions = final_stats["REC"]
    yards = final_stats["YDS"]
    if pd.notna(receptions) and pd.notna(yards):
        if receptions > 0:
            values["college_last_yards_per_reception"] = yards / receptions
        elif receptions == 0:
            reasons.append("last_season_zero_receptions")

    teams = identity_rows["team"].drop_duplicates().tolist()
    if len(teams) == 1:
        team = teams[0]
        team_rows = player_seasons.loc[
            player_seasons["season"].eq(last_season)
            & player_seasons["team"].eq(team)
        ]
        if team_rows["YDS"].isna().any():
            reasons.append("team_yards_incomplete")
        else:
            team_yards = team_rows["YDS"].sum(min_count=1)
            values["college_last_team_receiving_yards"] = team_yards
            if pd.notna(yards) and pd.notna(team_yards) and team_yards > 0:
                values["college_last_team_yards_share"] = yards / team_yards
            elif team_yards == 0:
                reasons.append("team_yards_zero")
    else:
        reasons.append("multiple_final_season_teams")

    career = player_seasons.loc[
        player_seasons["playerId"].eq(player_id)
        & player_seasons["season"].le(last_season)
    ].copy()
    if career.empty:
        reasons.append("career_records_missing")
        return values, list(dict.fromkeys(reasons))

    career = career.sort_values(["season", "team"])
    seasons = sorted(career["season"].unique().tolist())
    values["college_career_first_season"] = min(seasons)
    values["college_career_seasons"] = len(seasons)
    values["college_career_teams"] = joined_unique(career, "team")

    if career[REQUIRED_STATS].isna().any().any():
        reasons.append("career_missing_stats")
    career_stats = career[REQUIRED_STATS].sum(min_count=1)
    values["college_career_receptions"] = career_stats["REC"]
    values["college_career_receiving_yards"] = career_stats["YDS"]
    values["college_career_receiving_tds"] = career_stats["TD"]

    career_receptions = career_stats["REC"]
    career_yards = career_stats["YDS"]
    if pd.notna(career_receptions) and pd.notna(career_yards):
        if career_receptions > 0:
            values["college_career_yards_per_reception"] = (
                career_yards / career_receptions
            )
        elif career_receptions == 0:
            reasons.append("career_zero_receptions")

    return values, list(dict.fromkeys(reasons))


def make_summary(audit: pd.DataFrame) -> pd.DataFrame:
    """按选秀年份汇总身份匹配和特征可用情况。"""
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
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    sample = read_sample()
    aliases, overrides = read_manual_rules()
    last_college_season = int((sample["draft_season"] - 1).max())
    raw_stats = load_college_stats(last_college_season)
    player_seasons = make_player_season_table(raw_stats)

    audit_rows: list[dict] = []
    feature_rows: list[dict] = []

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
        last_year = player_seasons.loc[
            player_seasons["season"].eq(last_season)
        ]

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

        key_values = {
            "draft_season": draft_season,
            "draft_pick": int(draft_row["draft_pick"]),
        }
        feature_row = {
            **key_values,
            "college_last_season": last_season,
            **college_values,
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
            "college_features_ready": features_ready,
            "college_manual_review": not features_ready,
            "college_review_reason": review_reason,
        }
        audit_rows.append(audit_row)
        feature_rows.append(feature_row)

    audit = pd.DataFrame(audit_rows)
    features = pd.DataFrame(feature_rows)
    model_with_college = sample.merge(
        features, on=KEYS, how="left", validate="one_to_one"
    )
    review = audit.loc[audit["college_manual_review"]].copy()
    summary = make_summary(audit)

    if len(audit) != len(sample) or len(model_with_college) != len(sample):
        raise RuntimeError("输出人数与试验样本不一致")
    if audit.duplicated(KEYS).any() or features.duplicated(KEYS).any():
        raise RuntimeError("大学输出中存在重复的选秀年份和顺位")
    if model_with_college["success_500"].isna().any():
        raise RuntimeError("合并大学特征后成功标签发生缺失")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = PROCESSED_DIR / "trial_college_audit.csv"
    review_path = PROCESSED_DIR / "trial_college_review.csv"
    model_path = PROCESSED_DIR / "trial_model_sample_with_college.csv"
    summary_path = PROCESSED_DIR / "college_match_summary.csv"

    audit.to_csv(audit_path, index=False)
    review.to_csv(review_path, index=False)
    model_with_college.to_csv(model_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("大学数据匹配与特征计算已完成")
    print(f"试验球员：{len(audit)}")
    print(
        "身份已匹配："
        f"{audit['college_match_status'].str.startswith('matched_').sum()}"
    )
    print(f"大学特征完整：{audit['college_features_ready'].sum()}")
    print(f"需要人工核查：{audit['college_manual_review'].sum()}")
    print("\n分年份汇总：")
    print(summary.to_string(index=False))
    print(f"\n匹配检查表：{audit_path.relative_to(PROJECT_ROOT)}")
    print(f"待核查名单：{review_path.relative_to(PROJECT_ROOT)}")
    print(f"带大学特征样本：{model_path.relative_to(PROJECT_ROOT)}")
    print(f"分年份汇总：{summary_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
