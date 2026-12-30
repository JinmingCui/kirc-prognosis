"""构建 2010、2015、2020 届外接手匹配检查表和三年结果表。

运行方式：在 PyCharm 中右键本文件，选择 Run 'build_trial_dataset'。
输入：data/raw/nflverse/ 中已下载的原始 CSV。
输出：data/processed/player_matching_audit.csv
      data/processed/trial_wr_outcomes.csv

匹配原则：
1. Combine 优先使用 PFR 编号，其次使用 CFBD 编号。
2. 经过人工核实的姓名别名规则必须同时满足年份、编号、姓名和学校。
3. 其他姓名只用于列出人工核查候选，不自动确认匹配。
4. NFL 赛季数据使用 GSIS/player_id 编号。
5. 某赛季没有 NFL 记录按 0 接球码处理；编号缺失或重复记录则不自动生成成功标签。
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NFL_DIR = PROJECT_ROOT / "data" / "raw" / "nflverse"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
COMBINE_OVERRIDES_PATH = (
    PROJECT_ROOT / "data" / "manual" / "combine_match_overrides.csv"
)

TRIAL_YEARS = [2010, 2015, 2020]
SUCCESS_YARDS = 500

DRAFT_ID_DTYPES = {
    "gsis_id": "string",
    "pfr_player_id": "string",
    "cfb_player_id": "string",
}
COMBINE_ID_DTYPES = {"pfr_id": "string", "cfb_id": "string"}
STATS_USECOLS = [
    "player_id",
    "player_display_name",
    "position",
    "season",
    "season_type",
    "recent_team",
    "games",
    "receptions",
    "receiving_yards",
    "receiving_tds",
]


def clean_identifier(value: object) -> str:
    """把缺失编号统一为空字符串，避免把 nan 当作真实编号。"""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def normalize_text(value: object) -> str:
    """仅用于寻找人工核查候选，不用于自动确认球员身份。"""
    if value is None or pd.isna(value):
        return ""
    ascii_text = (
        unicodedata.normalize("NFKD", str(value))
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    return re.sub(r"[^a-z0-9]+", "", ascii_text.lower())


def require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{label} 缺少字段：{missing}")


def load_inputs(
    draft_seasons: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, pd.DataFrame]]:
    """读取指定选秀届；不传年份时保持原来的三届试验设置。"""
    seasons = draft_seasons if draft_seasons is not None else TRIAL_YEARS
    draft = pd.read_csv(
        NFL_DIR / "draft_picks" / "draft_picks.csv",
        dtype=DRAFT_ID_DTYPES,
        low_memory=False,
    )
    combine = pd.read_csv(
        NFL_DIR / "combine" / "combine.csv",
        dtype=COMBINE_ID_DTYPES,
        low_memory=False,
    )

    require_columns(
        draft,
        {
            "season",
            "round",
            "pick",
            "team",
            "gsis_id",
            "pfr_player_id",
            "cfb_player_id",
            "pfr_player_name",
            "position",
            "college",
            "age",
        },
        "选秀数据",
    )
    require_columns(
        combine,
        {
            "season",
            "pfr_id",
            "cfb_id",
            "player_name",
            "pos",
            "school",
            "ht",
            "wt",
            "forty",
            "bench",
            "vertical",
            "broad_jump",
            "cone",
            "shuttle",
        },
        "Combine 数据",
    )

    trial_draft = draft.loc[
        draft["season"].isin(seasons) & draft["position"].eq("WR")
    ].copy()
    trial_draft = trial_draft.sort_values(["season", "pick"]).reset_index(drop=True)

    if trial_draft.empty:
        raise ValueError("没有找到试验年份的被选中外接手")
    if trial_draft.duplicated(["season", "pick"]).any():
        raise ValueError("试验选秀数据中存在重复的赛季和顺位")

    # 不按 Combine 位置预筛选：有些被选为 WR 的球员在 Combine 登记为其他位置。
    trial_combine = combine.loc[combine["season"].isin(seasons)].copy()
    trial_combine["normalized_name"] = trial_combine["player_name"].map(
        normalize_text
    )

    stats_by_season: dict[int, pd.DataFrame] = {}
    required_nfl_seasons = sorted(
        {year + offset for year in seasons for offset in range(3)}
    )
    for season in required_nfl_seasons:
        path = NFL_DIR / "player_stats_reg" / f"stats_player_reg_{season}.csv"
        stats = pd.read_csv(
            path,
            usecols=STATS_USECOLS,
            dtype={"player_id": "string"},
            low_memory=False,
        )
        if not stats["season"].eq(season).all():
            raise ValueError(f"{path.name} 内含其他赛季的数据")
        if "season_type" in stats and not stats["season_type"].eq("REG").all():
            raise ValueError(f"{path.name} 内含非常规赛数据")
        stats_by_season[season] = stats

    return trial_draft, trial_combine, stats_by_season


def match_combine(
    draft_row: pd.Series, combine: pd.DataFrame, overrides: pd.DataFrame
) -> tuple[dict, pd.Series | None]:
    """返回 Combine 匹配审计信息及唯一匹配行。"""
    season = int(draft_row["season"])
    same_class = combine.loc[combine["season"].eq(season)]
    pfr_id = clean_identifier(draft_row["pfr_player_id"])
    cfb_id = clean_identifier(draft_row["cfb_player_id"])

    audit = {
        "combine_match_status": "not_matched",
        "combine_match_method": "",
        "combine_id_candidate_count": 0,
        "combine_name_candidates": "",
        "combine_match_note": "",
    }
    candidates = pd.DataFrame()

    if pfr_id:
        candidates = same_class.loc[same_class["pfr_id"].eq(pfr_id)]
        audit["combine_id_candidate_count"] = len(candidates)
        audit["combine_match_method"] = "pfr_id"
        if len(candidates) == 1:
            audit["combine_match_status"] = "matched_pfr_id"
            return audit, candidates.iloc[0]
        if len(candidates) > 1:
            audit["combine_match_status"] = "ambiguous_pfr_id"
            return audit, None

    if cfb_id:
        candidates = same_class.loc[same_class["cfb_id"].eq(cfb_id)]
        audit["combine_id_candidate_count"] = len(candidates)
        audit["combine_match_method"] = "cfb_id"
        if len(candidates) == 1:
            audit["combine_match_status"] = "matched_cfb_id"
            return audit, candidates.iloc[0]
        if len(candidates) > 1:
            audit["combine_match_status"] = "ambiguous_cfb_id"
            return audit, None

    if not overrides.empty:
        matching_overrides = overrides.loc[
            overrides["draft_season"].eq(season)
            & overrides["pfr_player_id"].fillna("").eq(pfr_id)
            & overrides["draft_player_name"].eq(draft_row["pfr_player_name"])
        ]
        if len(matching_overrides) > 1:
            raise ValueError(f"{draft_row['pfr_player_name']} 有多条人工匹配规则")
        if len(matching_overrides) == 1:
            override = matching_overrides.iloc[0]
            candidates = same_class.loc[
                same_class["player_name"].eq(override["combine_player_name"])
                & same_class["school"].eq(override["combine_school"])
            ]
            if len(candidates) != 1:
                raise ValueError(
                    f"人工规则没有唯一匹配 {override['draft_player_name']}："
                    f"候选数为 {len(candidates)}"
                )
            audit["combine_match_status"] = "matched_manual_alias"
            audit["combine_match_method"] = "manual_alias"
            audit["combine_id_candidate_count"] = 1
            audit["combine_match_note"] = (
                f"{override['note']} Source: {override['source_url']}"
            )
            return audit, candidates.iloc[0]

    normalized_name = normalize_text(draft_row["pfr_player_name"])
    name_candidates = same_class.loc[
        same_class["normalized_name"].eq(normalized_name)
    ]
    if not name_candidates.empty:
        audit["combine_match_status"] = "name_only_candidate_review"
        audit["combine_name_candidates"] = ";".join(
            f"{row.player_name}|{row.school}|{clean_identifier(row.pfr_id)}"
            for row in name_candidates.itertuples()
        )

    return audit, None


def integer_or_zero(value: object) -> int:
    if value is None or pd.isna(value):
        return 0
    return int(round(float(value)))


def match_nfl_season(
    gsis_id: str, season: int, stats_by_season: dict[int, pd.DataFrame]
) -> tuple[str, dict | None, int]:
    """返回匹配状态、该赛季统计和原始候选行数。"""
    if not gsis_id:
        return "missing_gsis_id", None, 0

    stats = stats_by_season[season]
    candidates = stats.loc[stats["player_id"].eq(gsis_id)]
    if candidates.empty:
        values = {
            "team": "",
            "games": 0,
            "receptions": 0,
            "receiving_yards": 0,
            "receiving_tds": 0,
        }
        return "no_record_zero", values, 0
    if len(candidates) > 1:
        return "duplicate_rows_review", None, len(candidates)

    row = candidates.iloc[0]
    if pd.isna(row["receiving_yards"]):
        return "missing_yards_review", None, 1

    values = {
        "team": clean_identifier(row["recent_team"]),
        "games": integer_or_zero(row["games"]),
        "receptions": integer_or_zero(row["receptions"]),
        "receiving_yards": integer_or_zero(row["receiving_yards"]),
        "receiving_tds": integer_or_zero(row["receiving_tds"]),
    }
    return "matched", values, 1


def combine_value(row: pd.Series | None, column: str) -> object:
    if row is None:
        return pd.NA
    return row[column]


def build_tables(
    draft_seasons: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """生成指定选秀届的匹配与结果表；默认仍生成三届试验表。"""
    trial_draft, combine, stats_by_season = load_inputs(draft_seasons)
    if COMBINE_OVERRIDES_PATH.exists():
        overrides = pd.read_csv(
            COMBINE_OVERRIDES_PATH, dtype={"pfr_player_id": "string"}
        )
        require_columns(
            overrides,
            {
                "draft_season",
                "pfr_player_id",
                "draft_player_name",
                "combine_player_name",
                "combine_school",
                "source_url",
                "note",
            },
            "人工 Combine 匹配规则",
        )
    else:
        overrides = pd.DataFrame()

    audit_rows: list[dict] = []
    outcome_rows: list[dict] = []

    for draft_row in trial_draft.itertuples(index=False):
        draft_series = pd.Series(draft_row._asdict())
        draft_season = int(draft_series["season"])
        gsis_id = clean_identifier(draft_series["gsis_id"])
        pfr_id = clean_identifier(draft_series["pfr_player_id"])
        cfb_id = clean_identifier(draft_series["cfb_player_id"])

        combine_audit, combine_row = match_combine(
            draft_series, combine, overrides
        )

        audit_row = {
            "draft_season": draft_season,
            "draft_round": int(draft_series["round"]),
            "draft_pick": int(draft_series["pick"]),
            "draft_team": draft_series["team"],
            "player_name": draft_series["pfr_player_name"],
            "college": draft_series["college"],
            "gsis_id": gsis_id,
            "pfr_player_id": pfr_id,
            "cfb_player_id": cfb_id,
            **combine_audit,
            "combine_player_name": combine_value(combine_row, "player_name"),
            "combine_school": combine_value(combine_row, "school"),
            "combine_position": combine_value(combine_row, "pos"),
            "combine_pfr_id": combine_value(combine_row, "pfr_id"),
            "combine_cfb_id": combine_value(combine_row, "cfb_id"),
        }
        outcome_row = {
            "draft_season": draft_season,
            "draft_round": int(draft_series["round"]),
            "draft_pick": int(draft_series["pick"]),
            "draft_team": draft_series["team"],
            "player_name": draft_series["pfr_player_name"],
            "college": draft_series["college"],
            "age_at_draft": draft_series["age"],
            "gsis_id": gsis_id,
            "pfr_player_id": pfr_id,
            "cfb_player_id": cfb_id,
            "combine_match_status": combine_audit["combine_match_status"],
            "combine_position": combine_value(combine_row, "pos"),
            "combine_height": combine_value(combine_row, "ht"),
            "combine_weight": combine_value(combine_row, "wt"),
            "forty_yard_dash": combine_value(combine_row, "forty"),
            "bench_press": combine_value(combine_row, "bench"),
            "vertical_jump": combine_value(combine_row, "vertical"),
            "broad_jump": combine_value(combine_row, "broad_jump"),
            "three_cone": combine_value(combine_row, "cone"),
            "shuttle": combine_value(combine_row, "shuttle"),
        }

        review_reasons: list[str] = []
        if not combine_audit["combine_match_status"].startswith("matched_"):
            review_reasons.append(combine_audit["combine_match_status"])

        receiving_yards: list[int | None] = []
        nfl_record_seasons = 0
        for offset in range(3):
            year_number = offset + 1
            nfl_season = draft_season + offset
            status, values, candidate_count = match_nfl_season(
                gsis_id, nfl_season, stats_by_season
            )
            audit_row[f"nfl_y{year_number}_season"] = nfl_season
            audit_row[f"nfl_y{year_number}_status"] = status
            audit_row[f"nfl_y{year_number}_candidate_count"] = candidate_count
            outcome_row[f"nfl_y{year_number}_season"] = nfl_season
            outcome_row[f"nfl_y{year_number}_status"] = status

            if status == "matched":
                nfl_record_seasons += 1
            if status in {"duplicate_rows_review", "missing_yards_review"}:
                review_reasons.append(f"nfl_y{year_number}_{status}")
            if status == "missing_gsis_id" and "missing_gsis_id" not in review_reasons:
                review_reasons.append("missing_gsis_id")

            if values is None:
                receiving_yards.append(None)
                for field in [
                    "games",
                    "receptions",
                    "receiving_yards",
                    "receiving_tds",
                ]:
                    outcome_row[f"nfl_y{year_number}_{field}"] = pd.NA
                outcome_row[f"nfl_y{year_number}_team"] = pd.NA
            else:
                receiving_yards.append(values["receiving_yards"])
                for field in [
                    "games",
                    "receptions",
                    "receiving_yards",
                    "receiving_tds",
                ]:
                    outcome_row[f"nfl_y{year_number}_{field}"] = values[field]
                outcome_row[f"nfl_y{year_number}_team"] = values["team"]

        outcome_row["nfl_seasons_with_record"] = nfl_record_seasons
        if all(value is not None for value in receiving_yards):
            max_yards = max(value for value in receiving_yards if value is not None)
            outcome_row["max_receiving_yards_first_3"] = max_yards
            outcome_row["success_500"] = int(max_yards >= SUCCESS_YARDS)
        else:
            outcome_row["max_receiving_yards_first_3"] = pd.NA
            outcome_row["success_500"] = pd.NA

        review_reasons = list(dict.fromkeys(review_reasons))
        manual_review = bool(review_reasons)
        review_reason = ";".join(review_reasons)
        audit_row["manual_review"] = manual_review
        audit_row["review_reason"] = review_reason
        audit_row["success_500"] = outcome_row["success_500"]
        outcome_row["manual_review"] = manual_review
        outcome_row["review_reason"] = review_reason
        outcome_row["combine_and_nfl_ready"] = not manual_review

        audit_rows.append(audit_row)
        outcome_rows.append(outcome_row)

    audit = pd.DataFrame(audit_rows)
    outcomes = pd.DataFrame(outcome_rows)
    outcomes["success_500"] = outcomes["success_500"].astype("Int64")
    audit["success_500"] = audit["success_500"].astype("Int64")
    outcomes["max_receiving_yards_first_3"] = outcomes[
        "max_receiving_yards_first_3"
    ].astype("Int64")

    integer_fields = [
        "games",
        "receptions",
        "receiving_yards",
        "receiving_tds",
    ]
    for year_number in range(1, 4):
        for field in integer_fields:
            column = f"nfl_y{year_number}_{field}"
            outcomes[column] = outcomes[column].astype("Int64")

    if len(audit) != len(trial_draft) or len(outcomes) != len(trial_draft):
        raise RuntimeError("输出玩家数与试验选秀玩家数不一致")
    if audit.duplicated(["draft_season", "draft_pick"]).any():
        raise RuntimeError("输出中存在重复的赛季和顺位")

    return audit, outcomes


def main() -> None:
    audit, outcomes = build_tables()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    audit_path = OUTPUT_DIR / "player_matching_audit.csv"
    outcomes_path = OUTPUT_DIR / "trial_wr_outcomes.csv"
    audit.to_csv(audit_path, index=False)
    outcomes.to_csv(outcomes_path, index=False)

    print("三届试验数据已生成")
    print(f"外接手总数：{len(audit)}")
    print(f"Combine 唯一匹配：{audit['combine_match_status'].str.startswith('matched_').sum()}")
    print(f"需要人工检查：{audit['manual_review'].sum()}")
    print(f"已有成功标签：{outcomes['success_500'].notna().sum()}")
    print(f"达到 500 码标准：{outcomes['success_500'].sum()}")
    print(f"匹配检查表：{audit_path.relative_to(PROJECT_ROOT)}")
    print(f"三年结果表：{outcomes_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
