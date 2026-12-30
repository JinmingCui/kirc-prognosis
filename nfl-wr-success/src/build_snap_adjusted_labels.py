"""生成“低进攻参与赛季顺延”的 2.0 新标签，不覆盖 1.0 文件。

运行前：先成功运行 download_snap_counts.py。
运行方式：在 PyCharm 中右键本文件，选择 Run 'build_snap_adjusted_labels'。

新标签规则：
1. 只使用常规赛进攻档数 offense_snaps，不使用防守或特勤组档数。
2. 在每个“选秀届 × NFL 赛季”内，以该届所有选秀 WR 为参照群体，计算
   赛季总进攻档数的第 25 百分位；进入 NFL 后改打其他位置者不作为 WR 纳入。
   无 Combine 的球员仍属于参照群体，避免用无关的 Combine 条件缩小人群。
3. 球员当季进攻档数严格小于 P25 时，该季不算在三个有效赛季内；即使该季
   达到 500 接球码也不判成功，直接向后顺延一个赛季。
4. 不低于 P25 的赛季才是有效赛季。任一有效赛季达到 500 码即成功；累计三个
   有效赛季都低于 500 码才判失败。P25 等于球员档数时，该季仍然有效。
5. 参照群体包括整个选秀届，因此无比赛记录者按 0 个进攻档纳入；但档数来源
   与赛季数据冲突、身份缺失或重复时不填 0，而是留下待核查状态。
6. nflverse/PFR 的 2012 年档数文件只有表头，实际可用数据从 2013 年开始，
   所以 2005—2012 届标记为覆盖不足。
   目前只观察到完整结束的 2025 赛季；尚未凑齐三个有效赛季且未成功者标记为
   随访不足，不能当作失败。2023 届若顺延到 2026，需等完整数据后再更新。

输出目录：data/processed/v2_snap_labels/
- v2_snap_player_seasons.csv：逐球员逐赛季档数、码数及顺延审计。
- v2_snap_thresholds.csv：逐选秀届逐赛季 P25 和参照人数。
- v2_snap_labels_all.csv：609 人新旧标签及未能判定的原因。
- v2_snap_model_sample.csv：原 541 人基础样本中，已有新标签者的无泄漏输入。
- v2_snap_label_changes.csv：新旧标签发生变化的人员。
- v2_snap_summary.csv：按选秀届汇总。
- v2_snap_protocol.csv：本次规则的机器可读记录。

本脚本只生成标签，不重新划分训练/验证/测试，不训练模型，也不修改旧结果。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_NFL_DIR = PROJECT_ROOT / "data" / "raw" / "nflverse"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROCESSED_DIR / "v2_snap_labels"
FIRST_DRAFT_SEASON = 2005
LAST_DRAFT_SEASON = 2023
FIRST_SNAP_SEASON = 2013
LAST_COMPLETE_SEASON = 2025
SUCCESS_YARDS = 500
REQUIRED_QUALIFYING_SEASONS = 3
KEYS = ["draft_season", "draft_pick"]
ID_DTYPES = {"pfr_player_id": "string", "gsis_id": "string"}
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
SNAP_USECOLS = [
    "game_id",
    "season",
    "game_type",
    "week",
    "player",
    "pfr_player_id",
    "position",
    "team",
    "offense_snaps",
]
MODEL_COLUMNS = [
    "draft_season",
    "draft_round",
    "draft_pick",
    "draft_team",
    "player_name",
    "college",
    "age_at_draft",
    "gsis_id",
    "pfr_player_id",
    "cfb_player_id",
    "combine_match_status",
    "combine_position",
    "combine_height",
    "combine_weight",
    "forty_yard_dash",
    "bench_press",
    "vertical_jump",
    "broad_jump",
    "three_cone",
    "shuttle",
]
LABEL_DETAIL_COLUMNS = [
    "success_500_original",
    "success_500_snap_adjusted",
    "label_status",
    "qualifying_seasons_observed",
    "deferred_seasons",
    "last_evaluated_season",
    "success_season",
    "success_career_season",
    "max_yards_in_qualifying_seasons",
    "label_changed",
]


def require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{label}缺少字段：{missing}")


def clean_id(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def key_set(frame: pd.DataFrame) -> set[tuple[int, int]]:
    return {
        (int(row.draft_season), int(row.draft_pick))
        for row in frame[KEYS].itertuples(index=False)
    }


def read_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    audit = pd.read_csv(
        PROCESSED_DIR / "full_player_matching_audit.csv",
        dtype=ID_DTYPES,
        low_memory=False,
    )
    outcomes = pd.read_csv(
        PROCESSED_DIR / "full_wr_outcomes.csv",
        dtype=ID_DTYPES,
        low_memory=False,
    )
    base = pd.read_csv(
        PROCESSED_DIR / "full_model_sample.csv",
        dtype=ID_DTYPES,
        low_memory=False,
    )
    exclusions = pd.read_csv(
        PROCESSED_DIR / "full_sample_exclusions.csv",
        dtype=ID_DTYPES,
        low_memory=False,
    )
    for frame, label in [
        (audit, "609 人审计表"),
        (outcomes, "609 人旧结果表"),
        (base, "541 人基础样本"),
        (exclusions, "基础样本排除表"),
    ]:
        require_columns(
            frame,
            set(KEYS + ["player_name", "pfr_player_id", "gsis_id"]),
            label,
        )
        if frame.duplicated(KEYS).any():
            raise ValueError(f"{label}存在重复的选秀届和顺位")
    if len(audit) != 609 or len(outcomes) != 609 or len(base) != 541:
        raise ValueError("输入人数不再是预期的 609／609／541，请先核对项目版本")
    if key_set(audit) != key_set(outcomes):
        raise ValueError("审计表与旧结果表的球员主键不一致")
    if not key_set(base).issubset(key_set(audit)):
        raise ValueError("基础样本中存在不在 609 人审计表内的球员")
    require_columns(outcomes, {"success_500"}, "旧结果表")
    require_columns(exclusions, {"exclusion_reason"}, "基础样本排除表")
    require_columns(base, set(MODEL_COLUMNS), "基础样本")
    if outcomes["success_500"].isna().any():
        raise ValueError("旧标签仍有缺失，无法进行完整的新旧对照")
    expected_years = set(range(FIRST_DRAFT_SEASON, LAST_DRAFT_SEASON + 1))
    if set(audit["draft_season"].unique()) != expected_years:
        raise ValueError("审计表没有完整覆盖 2005—2023 届")
    return audit, outcomes, base, exclusions


def load_stats(season: int) -> pd.DataFrame:
    path = RAW_NFL_DIR / "player_stats_reg" / f"stats_player_reg_{season}.csv"
    if not path.exists():
        raise FileNotFoundError(f"缺少赛季接球数据：{path}")
    stats = pd.read_csv(
        path,
        usecols=STATS_USECOLS,
        dtype={"player_id": "string"},
        low_memory=False,
    )
    require_columns(stats, set(STATS_USECOLS), path.name)
    if not stats["season"].eq(season).all():
        raise ValueError(f"{path.name}混入其他赛季")
    if not stats["season_type"].eq("REG").all():
        raise ValueError(f"{path.name}混入非常规赛数据")
    return stats


def load_and_aggregate_snaps(season: int) -> pd.DataFrame:
    path = RAW_NFL_DIR / "snap_counts" / f"snap_counts_{season}.csv"
    if not path.exists():
        raise FileNotFoundError(f"缺少档数文件：{path}；请先运行下载脚本")
    snaps = pd.read_csv(
        path,
        usecols=SNAP_USECOLS,
        dtype={"pfr_player_id": "string", "game_id": "string"},
        low_memory=False,
    )
    require_columns(snaps, set(SNAP_USECOLS), path.name)
    if not snaps["season"].eq(season).all():
        raise ValueError(f"{path.name}混入其他赛季")
    # 官方赛季文件同时包含常规赛和季后赛，只保留常规赛参与档数。
    snaps = snaps.loc[snaps["game_type"].eq("REG")].copy()
    if snaps.empty:
        raise ValueError(f"{path.name}没有常规赛档数记录")
    snaps["offense_snaps"] = pd.to_numeric(snaps["offense_snaps"], errors="raise")
    if snaps["offense_snaps"].isna().any():
        raise ValueError(f"{path.name}存在空进攻档数，不能擅自填 0")

    snaps["pfr_player_id"] = snaps["pfr_player_id"].map(clean_id)
    identified = snaps.loc[snaps["pfr_player_id"].ne("")].copy()
    if identified.duplicated(["game_id", "pfr_player_id"]).any():
        raise ValueError(f"{path.name}同一球员同一场出现重复档数记录")
    aggregated = (
        identified.groupby("pfr_player_id", as_index=False)
        .agg(
            offense_snaps=("offense_snaps", "sum"),
            snap_games=("game_id", "nunique"),
            snap_source_rows=("game_id", "size"),
            snap_player_name=("player", "first"),
            snap_positions=(
                "position",
                lambda values: ";".join(
                    sorted({clean_id(value) for value in values if clean_id(value)})
                ),
            ),
        )
        .set_index("pfr_player_id", drop=False)
    )
    if aggregated.empty:
        raise ValueError(f"{path.name}没有带 PFR 编号的档数记录")
    return aggregated


def manual_original_season(
    player: pd.Series, outcome: pd.Series, nfl_season: int
) -> dict | None:
    career_season = int(nfl_season) - int(player["draft_season"]) + 1
    if career_season not in {1, 2, 3}:
        return None
    status_column = f"nfl_y{career_season}_status"
    if outcome.get(status_column) != "manual_zero_confirmed":
        return None
    return {
        "stats_status": "manual_zero_confirmed",
        "games": 0,
        "receiving_yards": 0,
        "stats_candidate_count": 0,
        "stats_player_name": player["player_name"],
    }


def lookup_stats(
    player: pd.Series,
    outcome: pd.Series,
    nfl_season: int,
    stats: pd.DataFrame,
) -> dict:
    gsis_id = clean_id(player["gsis_id"])
    candidates = stats.loc[stats["player_id"].eq(gsis_id)] if gsis_id else stats.iloc[0:0]
    if len(candidates) > 1:
        return {
            "stats_status": "duplicate_stats_rows_review",
            "games": pd.NA,
            "receiving_yards": pd.NA,
            "stats_candidate_count": len(candidates),
            "stats_player_name": "",
        }
    if len(candidates) == 1:
        row = candidates.iloc[0]
        games = pd.to_numeric(row["games"], errors="coerce")
        yards = pd.to_numeric(row["receiving_yards"], errors="coerce")
        return {
            "stats_status": "matched" if pd.notna(yards) else "missing_yards_review",
            "games": games,
            "receiving_yards": yards,
            "stats_candidate_count": 1,
            "stats_player_name": clean_id(row["player_display_name"]),
        }

    manual = manual_original_season(player, outcome, nfl_season)
    if manual is not None:
        return manual
    if gsis_id:
        return {
            "stats_status": "no_record_zero",
            "games": 0,
            "receiving_yards": 0,
            "stats_candidate_count": 0,
            "stats_player_name": "",
        }
    return {
        "stats_status": "missing_gsis_id",
        "games": pd.NA,
        "receiving_yards": pd.NA,
        "stats_candidate_count": 0,
        "stats_player_name": "",
    }


def lookup_snap_and_reconcile(
    player: pd.Series,
    stats_info: dict,
    snaps: pd.DataFrame,
) -> dict:
    """先确定档数，再只在有把握时把无比赛记录的接球码数记为 0。"""
    pfr_id = clean_id(player["pfr_player_id"])
    result = {
        "snap_status": "missing_pfr_id",
        "offense_snaps": pd.NA,
        "snap_games": pd.NA,
        "snap_source_rows": 0,
        "snap_player_name": "",
        "snap_positions": "",
        "receiving_yards": stats_info["receiving_yards"],
        "yards_status": stats_info["stats_status"],
    }
    if not pfr_id:
        return result

    if pfr_id not in snaps.index:
        games = stats_info["games"]
        stats_status = stats_info["stats_status"]
        if pd.notna(games) and float(games) > 0:
            result["snap_status"] = "snap_missing_but_stats_games_present"
            return result
        if stats_status in {"duplicate_stats_rows_review", "missing_yards_review"}:
            result["snap_status"] = "snap_missing_stats_conflict_review"
            return result
        # PFR 档数没有该球员任何常规赛出场记录，且赛季表没有反向证据。
        result.update(
            {
                "snap_status": "no_record_zero",
                "offense_snaps": 0.0,
                "snap_games": 0,
                "receiving_yards": 0,
                "yards_status": (
                    stats_status
                    if stats_status in {"manual_zero_confirmed", "no_record_zero"}
                    else "no_snap_record_zero"
                ),
            }
        )
        return result

    row = snaps.loc[pfr_id]
    offense_snaps = float(row["offense_snaps"])
    result.update(
        {
            "snap_status": "matched",
            "offense_snaps": offense_snaps,
            "snap_games": int(row["snap_games"]),
            "snap_source_rows": int(row["snap_source_rows"]),
            "snap_player_name": clean_id(row["snap_player_name"]),
            "snap_positions": clean_id(row["snap_positions"]),
        }
    )
    stats_status = stats_info["stats_status"]
    if offense_snaps == 0:
        if stats_status == "matched" and float(stats_info["receiving_yards"]) != 0:
            result["receiving_yards"] = pd.NA
            result["yards_status"] = "nonzero_yards_with_zero_offense_snaps_review"
        elif stats_status != "matched":
            result["receiving_yards"] = 0
            result["yards_status"] = "zero_offense_snaps"
    elif stats_status == "no_record_zero":
        # 有进攻档数不代表一定被传球；赛季表无接球记录时按原项目口径记 0 码。
        result["receiving_yards"] = 0
        result["yards_status"] = "no_receiving_record_zero"
    return result


def build_season_records(
    audit: pd.DataFrame,
    outcomes: pd.DataFrame,
    position_exclusions: set[tuple[int, int]],
    base_keys: set[tuple[int, int]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    stats_by_season = {
        season: load_stats(season)
        for season in range(FIRST_SNAP_SEASON, LAST_COMPLETE_SEASON + 1)
    }
    snaps_by_season = {
        season: load_and_aggregate_snaps(season)
        for season in range(FIRST_SNAP_SEASON, LAST_COMPLETE_SEASON + 1)
    }
    outcomes_indexed = outcomes.set_index(KEYS, drop=False)
    population = audit.loc[
        ~audit[KEYS].apply(tuple, axis=1).isin(position_exclusions)
    ].copy()

    all_records: list[pd.DataFrame] = []
    threshold_rows: list[dict] = []
    for draft_season in range(FIRST_SNAP_SEASON, LAST_DRAFT_SEASON + 1):
        class_population = population.loc[population["draft_season"].eq(draft_season)]
        for nfl_season in range(draft_season, LAST_COMPLETE_SEASON + 1):
            rows: list[dict] = []
            stats = stats_by_season[nfl_season]
            snaps = snaps_by_season[nfl_season]
            for _, player in class_population.iterrows():
                key = (int(player["draft_season"]), int(player["draft_pick"]))
                outcome = outcomes_indexed.loc[key]
                stats_info = lookup_stats(player, outcome, nfl_season, stats)
                snap_info = lookup_snap_and_reconcile(player, stats_info, snaps)
                rows.append(
                    {
                        "draft_season": int(player["draft_season"]),
                        "draft_round": int(player["draft_round"]),
                        "draft_pick": int(player["draft_pick"]),
                        "player_name": player["player_name"],
                        "pfr_player_id": clean_id(player["pfr_player_id"]),
                        "gsis_id": clean_id(player["gsis_id"]),
                        "base_sample_member": key in base_keys,
                        "nfl_season": nfl_season,
                        "career_season": nfl_season - draft_season + 1,
                        **stats_info,
                        **snap_info,
                    }
                )
            season_frame = pd.DataFrame(rows)
            unknown_snap = season_frame["offense_snaps"].isna()
            unknown_count = int(unknown_snap.sum())
            threshold_status = "complete" if unknown_count == 0 else "incomplete_review"
            p25 = (
                float(season_frame["offense_snaps"].quantile(0.25, interpolation="linear"))
                if unknown_count == 0
                else float("nan")
            )
            season_frame["snap_population_count"] = len(season_frame)
            season_frame["snap_population_unknown"] = unknown_count
            season_frame["snap_threshold_status"] = threshold_status
            season_frame["snap_p25"] = p25
            season_frame["low_participation"] = (
                season_frame["offense_snaps"].lt(p25) if unknown_count == 0 else pd.NA
            )
            season_frame["evaluation"] = "not_needed_after_label"
            season_frame["counts_toward_three"] = 0
            season_frame["qualifying_after_season"] = pd.NA
            season_frame["deferred_after_season"] = pd.NA
            season_frame["label_after_season"] = pd.NA
            all_records.append(season_frame)
            known_snaps = season_frame["offense_snaps"].dropna()
            threshold_rows.append(
                {
                    "draft_season": draft_season,
                    "nfl_season": nfl_season,
                    "population_count": len(season_frame),
                    "unknown_snap_count": unknown_count,
                    "threshold_status": threshold_status,
                    "offense_snaps_p25": p25,
                    "offense_snaps_min": known_snaps.min(),
                    "offense_snaps_median": known_snaps.median(),
                    "offense_snaps_max": known_snaps.max(),
                }
            )
    return pd.concat(all_records, ignore_index=True), pd.DataFrame(threshold_rows)


def evaluate_player(player_records: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    player_records = player_records.sort_values("nfl_season")
    qualifying = 0
    deferred = 0
    qualifying_yards: list[float] = []
    new_label: int | None = None
    status = "insufficient_followup_through_2025"
    last_evaluated: int | None = None
    success_season: int | None = None

    for index, row in player_records.iterrows():
        last_evaluated = int(row["nfl_season"])
        if pd.isna(row["snap_p25"]) or pd.isna(row["offense_snaps"]):
            player_records.at[index, "evaluation"] = "unresolved_snap_data_review"
            status = "snap_data_review"
            break
        if bool(row["low_participation"]):
            deferred += 1
            player_records.at[index, "evaluation"] = "deferred_low_participation"
            player_records.at[index, "deferred_after_season"] = deferred
            player_records.at[index, "qualifying_after_season"] = qualifying
            continue
        if pd.isna(row["receiving_yards"]):
            player_records.at[index, "evaluation"] = "unresolved_receiving_data_review"
            status = "receiving_data_review"
            break

        qualifying += 1
        yards = float(row["receiving_yards"])
        qualifying_yards.append(yards)
        player_records.at[index, "counts_toward_three"] = 1
        player_records.at[index, "qualifying_after_season"] = qualifying
        player_records.at[index, "deferred_after_season"] = deferred
        if yards >= SUCCESS_YARDS:
            new_label = 1
            success_season = int(row["nfl_season"])
            status = "resolved_success"
            player_records.at[index, "evaluation"] = "success_500"
            player_records.at[index, "label_after_season"] = 1
            break

        player_records.at[index, "evaluation"] = "counted_below_500"
        if qualifying == REQUIRED_QUALIFYING_SEASONS:
            new_label = 0
            status = "resolved_failure"
            player_records.at[index, "label_after_season"] = 0
            break

    draft_season = int(player_records["draft_season"].iloc[0])
    result = {
        "success_500_snap_adjusted": new_label if new_label is not None else pd.NA,
        "label_status": status,
        "qualifying_seasons_observed": qualifying,
        "deferred_seasons": deferred,
        "last_evaluated_season": last_evaluated if last_evaluated is not None else pd.NA,
        "success_season": success_season if success_season is not None else pd.NA,
        "success_career_season": (
            success_season - draft_season + 1 if success_season is not None else pd.NA
        ),
        "max_yards_in_qualifying_seasons": (
            max(qualifying_yards) if qualifying_yards else pd.NA
        ),
    }
    return result, player_records


def make_labels(
    audit: pd.DataFrame,
    outcomes: pd.DataFrame,
    season_records: pd.DataFrame,
    position_exclusions: set[tuple[int, int]],
    base_keys: set[tuple[int, int]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    old = outcomes[KEYS + ["success_500"]].rename(
        columns={"success_500": "success_500_original"}
    )
    labels = audit[
        KEYS
        + ["draft_round", "player_name", "pfr_player_id", "gsis_id"]
    ].merge(old, on=KEYS, how="left", validate="one_to_one")
    labels["base_sample_member"] = labels[KEYS].apply(tuple, axis=1).isin(base_keys)
    labels["threshold_population_member"] = ~labels[KEYS].apply(tuple, axis=1).isin(
        position_exclusions
    )

    detail_rows: list[dict] = []
    evaluated_frames: list[pd.DataFrame] = []
    for _, player in labels.iterrows():
        key = (int(player["draft_season"]), int(player["draft_pick"]))
        draft_season = int(player["draft_season"])
        if key in position_exclusions:
            detail = {
                "success_500_snap_adjusted": pd.NA,
                "label_status": "nfl_position_change_db",
                "qualifying_seasons_observed": pd.NA,
                "deferred_seasons": pd.NA,
                "last_evaluated_season": pd.NA,
                "success_season": pd.NA,
                "success_career_season": pd.NA,
                "max_yards_in_qualifying_seasons": pd.NA,
            }
        elif draft_season < FIRST_SNAP_SEASON:
            detail = {
                "success_500_snap_adjusted": pd.NA,
                "label_status": "snap_coverage_before_2013",
                "qualifying_seasons_observed": pd.NA,
                "deferred_seasons": pd.NA,
                "last_evaluated_season": pd.NA,
                "success_season": pd.NA,
                "success_career_season": pd.NA,
                "max_yards_in_qualifying_seasons": pd.NA,
            }
        else:
            player_records = season_records.loc[
                season_records["draft_season"].eq(draft_season)
                & season_records["draft_pick"].eq(int(player["draft_pick"]))
            ].copy()
            if player_records.empty:
                raise RuntimeError(f"{player['player_name']}没有逐赛季审计记录")
            detail, evaluated = evaluate_player(player_records)
            evaluated_frames.append(evaluated)
        detail_rows.append({**{column: player[column] for column in KEYS}, **detail})

    details = pd.DataFrame(detail_rows)
    labels = labels.merge(details, on=KEYS, how="left", validate="one_to_one")
    labels["success_500_snap_adjusted"] = labels[
        "success_500_snap_adjusted"
    ].astype("Int64")
    labels["label_changed"] = pd.array(
        [
            (
                bool(int(row.success_500_original) != int(row.success_500_snap_adjusted))
                if pd.notna(row.success_500_snap_adjusted)
                else pd.NA
            )
            for row in labels.itertuples(index=False)
        ],
        dtype="boolean",
    )
    evaluated_records = pd.concat(evaluated_frames, ignore_index=True)
    evaluated_records = season_records[
        [
            "draft_season",
            "draft_round",
            "draft_pick",
            "player_name",
            "pfr_player_id",
            "gsis_id",
            "base_sample_member",
            "nfl_season",
            "career_season",
            "stats_status",
            "games",
            "stats_candidate_count",
            "stats_player_name",
            "snap_status",
            "offense_snaps",
            "snap_games",
            "snap_source_rows",
            "snap_player_name",
            "snap_positions",
            "receiving_yards",
            "yards_status",
            "snap_population_count",
            "snap_population_unknown",
            "snap_threshold_status",
            "snap_p25",
            "low_participation",
        ]
    ].merge(
        evaluated_records[
            KEYS
            + [
                "nfl_season",
                "evaluation",
                "counts_toward_three",
                "qualifying_after_season",
                "deferred_after_season",
                "label_after_season",
            ]
        ],
        on=KEYS + ["nfl_season"],
        how="left",
        validate="one_to_one",
    )
    return labels, evaluated_records


def make_summary(labels: pd.DataFrame, season_records: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for draft_season in range(FIRST_DRAFT_SEASON, LAST_DRAFT_SEASON + 1):
        all_year = labels.loc[labels["draft_season"].eq(draft_season)]
        base_year = all_year.loc[all_year["base_sample_member"]]
        resolved = base_year["success_500_snap_adjusted"].notna()
        resolved_labels = base_year.loc[resolved, "success_500_snap_adjusted"]
        successes = int(resolved_labels.sum())
        year_records = season_records.loc[
            season_records["draft_season"].eq(draft_season)
            & season_records["base_sample_member"]
        ]
        rows.append(
            {
                "draft_season": draft_season,
                "total_drafted_wr": len(all_year),
                "base_sample_players": len(base_year),
                "resolved_base_labels": int(resolved.sum()),
                "success_snap_adjusted": successes,
                "failure_snap_adjusted": int(resolved.sum()) - successes,
                "base_success_rate": successes / int(resolved.sum()) if resolved.any() else pd.NA,
                "base_players_with_deferral": int(
                    pd.to_numeric(base_year["deferred_seasons"], errors="coerce")
                    .fillna(0)
                    .gt(0)
                    .sum()
                ),
                "base_low_participation_seasons": int(
                    year_records["evaluation"].eq("deferred_low_participation").sum()
                ),
                "base_label_changes": int(base_year["label_changed"].fillna(False).sum()),
                "early_snap_coverage_excluded": int(
                    base_year["label_status"].eq("snap_coverage_before_2013").sum()
                ),
                "insufficient_followup": int(
                    base_year["label_status"].eq("insufficient_followup_through_2025").sum()
                ),
                "data_review": int(
                    base_year["label_status"].isin(["snap_data_review", "receiving_data_review"]).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def make_protocol() -> pd.DataFrame:
    rules = [
        ("label_name", "success_500_snap_adjusted"),
        ("success_yards", str(SUCCESS_YARDS)),
        ("required_qualifying_seasons", str(REQUIRED_QUALIFYING_SEASONS)),
        ("snap_metric", "regular_season_offense_snaps"),
        ("reference_population", "all_drafted_wr_same_class_excluding_nfl_position_change_db"),
        ("combine_requirement_for_reference_population", "none"),
        ("percentile", "25_linear"),
        ("low_participation_rule", "offense_snaps_strictly_less_than_p25"),
        ("low_season_with_500_yards", "deferred_not_success"),
        ("failure_rule", "three_qualifying_seasons_all_below_500"),
        ("zero_rule", "no_snap_record_without_conflicting_games_record_equals_zero"),
        ("missing_rule", "missing_or_conflicting_identity_or_snap_data_is_not_zero"),
        ("first_supported_draft_season", str(FIRST_SNAP_SEASON)),
        ("early_classes", "2005-2012_missing_snap_coverage_not_labelled"),
        ("last_complete_nfl_season", str(LAST_COMPLETE_SEASON)),
        ("incomplete_followup", "missing_label_not_failure"),
        ("snap_source", "Pro Football Reference via nflverse snap_counts"),
        ("old_files", "read_only_not_overwritten"),
        ("model_training", "not_performed"),
    ]
    return pd.DataFrame(rules, columns=["rule", "value"])


def main() -> None:
    audit, outcomes, base, exclusions = read_inputs()
    base_keys = key_set(base)
    position_exclusions = key_set(
        exclusions.loc[exclusions["exclusion_reason"].eq("nfl_position_change_db")]
    )
    if not position_exclusions:
        raise ValueError("没有找到 NFL 位置转换排除记录，请核对输入")

    season_records, thresholds = build_season_records(
        audit, outcomes, position_exclusions, base_keys
    )
    labels, season_records = make_labels(
        audit, outcomes, season_records, position_exclusions, base_keys
    )
    if len(labels) != 609 or labels.duplicated(KEYS).any():
        raise RuntimeError("新标签总表没有保持 609 人唯一主键")
    resolved = labels["success_500_snap_adjusted"].dropna()
    if not resolved.isin([0, 1]).all():
        raise RuntimeError("新标签出现 0／1 以外的值")
    failures = labels.loc[labels["success_500_snap_adjusted"].eq(0)]
    if not failures["qualifying_seasons_observed"].eq(REQUIRED_QUALIFYING_SEASONS).all():
        raise RuntimeError("失败标签必须恰好累计三个有效赛季")
    successes = labels.loc[labels["success_500_snap_adjusted"].eq(1)]
    if successes["success_season"].isna().any():
        raise RuntimeError("成功标签缺少实际成功赛季")

    model_sample = base[MODEL_COLUMNS].merge(
        labels.loc[
            labels["base_sample_member"]
            & labels["success_500_snap_adjusted"].notna(),
            KEYS + LABEL_DETAIL_COLUMNS,
        ],
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )
    forbidden = [
        column
        for column in model_sample.columns
        if column.startswith(("nfl_y1_", "nfl_y2_", "nfl_y3_"))
    ]
    if forbidden:
        raise RuntimeError(f"新建模输入混入 NFL 逐季结果字段：{forbidden}")

    changes = labels.loc[labels["label_changed"].eq(True)].copy()
    summary = make_summary(labels, season_records)
    protocol = make_protocol()
    outputs = {
        "v2_snap_player_seasons.csv": season_records,
        "v2_snap_thresholds.csv": thresholds,
        "v2_snap_labels_all.csv": labels,
        "v2_snap_model_sample.csv": model_sample,
        "v2_snap_label_changes.csv": changes,
        "v2_snap_summary.csv": summary,
        "v2_snap_protocol.csv": protocol,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, frame in outputs.items():
        frame.to_csv(OUTPUT_DIR / filename, index=False)

    print("低参与赛季顺延的新标签已生成；旧文件未修改")
    print(f"档数参照群体不含位置转换者：{len(audit) - len(position_exclusions)} 人")
    print(f"原基础样本：{len(base)} 人")
    print(f"基础样本中已有新标签：{len(model_sample)} 人")
    print(f"其中成功：{int(model_sample['success_500_snap_adjusted'].sum())} 人")
    print(f"新旧标签变化：{len(changes)} 人")
    print(f"逐赛季档数审计：{len(season_records)} 行")
    print("\n按选秀届汇总：")
    print(summary.to_string(index=False))
    print("\n输出文件：")
    for filename in outputs:
        print(f"- {(OUTPUT_DIR / filename).relative_to(PROJECT_ROOT)}")
    print("\n注意：本步骤只完成新标签，尚未训练模型。")
    print("2019—2023 已在 1.0 中使用过，不能再视为新标签研究的未见测试集。")


if __name__ == "__main__":
    main()
