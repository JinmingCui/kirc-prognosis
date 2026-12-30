"""生成 2.0 大学接球效率与学校／联赛强度特征，不训练模型。

运行方式：在 PyCharm 中右键本文件，选择 Run 'build_v2_college_features'。
运行前：
1. 已生成 data/processed/full_college_model_sample.csv（378 人身份已定稿）。
2. 已运行 download_college_strength.py，取得 2004—2022 年官方扩展 SRS。

核心规则：
- 不把大学总码数、总接球数、总达阵数作为新模型特征。
- 效率使用每次接球均码（YDS／REC）和每次接球达阵数（TD／REC）。
- 每个学校赛季只与同年、同联赛的其他大学 WR 比较；再折算到同年 FBS 尺度。
- 2020 年缺失的学校／联赛强度沿用 2019 年；达阵基准为零时沿用前一赛季同联赛基准。
- 回填只用于目标球员自身特征，不让回填记录进入联赛／FBS 基准池，并保留来源赛季标记。
- Sampson 2005=1、Hazel 2011=0 为用户明确确认值，审计中单独标记，不冒充公式结果。
- 其余折算系数完全由大学接球数据计算，不读取 NFL 标签，不使用固定人工折扣。
- 学校强度使用官方 SRS；保留原始效率和全部折算依据，缺失不填 0。

输出目录：data/processed/v2_college_features/。旧大学文件和 1.0 结果不覆盖。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from add_college_features import (
    KEYS,
    clean_identifier,
    joined_unique,
    load_college_stats,
    make_player_season_table,
    normalize_text,
    require_columns,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INPUT_PATH = PROCESSED_DIR / "full_college_model_sample.csv"
SRS_DIR = PROJECT_ROOT / "data" / "raw" / "cfbd" / "team_season_srs"
OUTPUT_DIR = PROCESSED_DIR / "v2_college_features"
FIRST_COLLEGE_SEASON = 2004
LAST_COLLEGE_SEASON = 2022
STANDARD_FBS_ONLY_SEASONS = {2020}
PREVIOUS_SEASON_STRENGTH_FALLBACKS = {2020: 2019}
MANUAL_TD_ADJUSTED_OVERRIDES = {
    ("169855", 2005): {
        "raw_td": 1.0,
        "adjusted_tds": 1.0,
        "note": "用户确认：DeMarco Sampson 2005 年折算达阵数按 1 计算",
    },
    ("498387", 2011): {
        "raw_td": 0.0,
        "adjusted_tds": 0.0,
        "note": "用户确认：Matt Hazel 2011 年折算达阵数按 0 计算",
    },
}
EXPECTED_SAMPLE_SIZE = 378

MODEL_FEATURES = [
    "college_last_ypr_strength_adjusted",
    "college_last_td_per_reception_strength_adjusted",
    "college_last_team_yards_share",
    "college_last_team_srs",
    "college_last_conference_srs_mean",
    "college_last_is_fbs",
    "college_last_is_fcs",
    "college_last_is_below_fcs",
    "college_career_ypr_strength_adjusted",
    "college_career_td_per_reception_strength_adjusted",
    "college_career_team_srs_rec_weighted",
    "college_career_conference_srs_rec_weighted",
]

FEATURE_MEANINGS = {
    "college_last_ypr_strength_adjusted": "最后大学赛季每次接球均码，按同年联赛水平折算到 FBS 尺度",
    "college_last_td_per_reception_strength_adjusted": "最后大学赛季每次接球达阵数，按同年联赛水平折算到 FBS 尺度",
    "college_last_team_yards_share": "最后大学赛季个人接球码数占全队比例，衡量角色而非总码数",
    "college_last_team_srs": "最后大学赛季学校官方 SRS，按个人接球数加权（通常只有一所学校）",
    "college_last_conference_srs_mean": "最后大学赛季所属联赛成员学校 SRS 均值，按个人接球数加权",
    "college_last_is_fbs": "最后大学赛季是否属于 FBS，是=1、否=0",
    "college_last_is_fcs": "最后大学赛季是否属于 FCS，是=1、否=0",
    "college_last_is_below_fcs": "最后大学赛季是否低于 FCS，是=1、否=0",
    "college_career_ypr_strength_adjusted": "大学生涯各季折算码数之和除以总接球数；总码数本身不进入模型",
    "college_career_td_per_reception_strength_adjusted": "大学生涯各季折算达阵数之和除以总接球数；总达阵数本身不进入模型",
    "college_career_team_srs_rec_weighted": "大学生涯学校 SRS，按各季接球数加权",
    "college_career_conference_srs_rec_weighted": "大学生涯联赛 SRS 均值，按各季接球数加权",
}

SEASON_AUDIT_COLUMNS = [
    "season",
    "playerId",
    "player",
    "team",
    "conference",
    "position",
    "REC",
    "YDS",
    "TD",
    "srs_classification",
    "srs_source",
    "srs_source_season",
    "srs_fallback_used",
    "srs_rating",
    "srs_conference",
    "conference_srs_mean",
    "peer_receptions_other",
    "peer_ypr_other",
    "peer_td_per_reception_other",
    "fbs_ypr_other",
    "fbs_td_per_reception_other",
    "ypr_adjustment_factor",
    "ypr_baseline_source_season",
    "ypr_baseline_fallback_used",
    "td_adjustment_factor",
    "td_baseline_source_season",
    "td_baseline_fallback_used",
    "td_manual_override",
    "td_override_note",
    "adjusted_yards",
    "adjusted_tds",
    "peer_pool_wr",
    "adjustment_eligible",
]


def normalize_player_id(value: object) -> str:
    """兼容旧输出把整数 CFBD 编号写成 123.0 的情况。"""
    text = clean_identifier(value)
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


def read_sample() -> pd.DataFrame:
    """只读取已定稿的大学身份和选秀前特征，不读取 NFL 结果用于折算。"""
    sample = pd.read_csv(
        INPUT_PATH,
        dtype={"pfr_player_id": "string", "college_cfbd_player_id": "string"},
        low_memory=False,
    )
    required = set(
        KEYS
        + [
            "player_name",
            "college",
            "college_last_season",
            "college_cfbd_player_id",
            "college_last_team_yards_share",
            "college_features_ready",
        ]
    )
    require_columns(sample, required, "2.0 大学身份输入")
    if len(sample) != EXPECTED_SAMPLE_SIZE:
        raise ValueError(
            f"大学身份输入应为 {EXPECTED_SAMPLE_SIZE} 人，实际为 {len(sample)} 人"
        )
    if sample.duplicated(KEYS).any():
        raise ValueError("大学身份输入存在重复选秀年份和顺位")
    ready = sample["college_features_ready"].astype("string").str.strip().str.lower()
    if not ready.eq("true").all():
        raise ValueError("输入中混入大学身份或旧特征未准备完成的球员")
    sample["college_last_season"] = pd.to_numeric(
        sample["college_last_season"], errors="raise"
    ).astype(int)
    sample["college_last_team_yards_share"] = pd.to_numeric(
        sample["college_last_team_yards_share"], errors="raise"
    )
    sample["normalized_cfbd_player_id"] = sample["college_cfbd_player_id"].map(
        normalize_player_id
    )
    if sample["normalized_cfbd_player_id"].eq("").any():
        raise ValueError("大学身份输入存在空 CFBD 编号")
    return sample


def srs_path_for_season(season: int) -> Path:
    """2020 年官方无扩展 SRS，使用仅覆盖 FBS 的标准 SRS 文件。"""
    file_stem = (
        "cfbd_srs_standard"
        if season in STANDARD_FBS_ONLY_SEASONS
        else "cfbd_srs_expanded"
    )
    return SRS_DIR / f"{file_stem}_{season}.csv"


def add_previous_season_strength_fallback(
    ratings: pd.DataFrame,
    fallback_seasons: dict[int, int] | None = None,
) -> pd.DataFrame:
    """只为当年没有 SRS 的学校复制前一年记录，并清楚保留来源赛季。

    已有当年记录的学校整行保持不变；前一年记录不会被重新解释为当年官方数据。
    """
    result = ratings.copy()
    result["srs_source_season"] = result["season"].astype(int)
    result["srs_fallback_used"] = False
    additions: list[pd.DataFrame] = []
    for season, previous_season in (fallback_seasons or {}).items():
        current_teams = set(result.loc[result["season"].eq(season), "team_key"])
        previous = result.loc[
            result["season"].eq(previous_season)
            & ~result["team_key"].isin(current_teams)
        ].copy()
        if previous.empty:
            continue
        previous["season"] = season
        previous["srs_source_season"] = previous_season
        previous["srs_fallback_used"] = True
        previous["srs_source"] = (
            "previous_season_" + previous["srs_source"].astype("string")
        )
        additions.append(previous)
    if additions:
        result = pd.concat([result, *additions], ignore_index=True)
    if result.duplicated(["season", "team_key"]).any():
        raise ValueError("前一年强度回填后出现同学年重复学校")
    return result.sort_values(["season", "team_key"]).reset_index(drop=True)


def prepare_strength_data() -> pd.DataFrame:
    """读取逐年官方 SRS，计算联赛均值，并按约定回填 2020 年缺失学校。"""
    frames: list[pd.DataFrame] = []
    for season in range(FIRST_COLLEGE_SEASON, LAST_COLLEGE_SEASON + 1):
        path = srs_path_for_season(season)
        if not path.exists():
            raise FileNotFoundError(f"缺少学校强度文件：{path}")
        frame = pd.read_csv(path, low_memory=False)
        require_columns(
            frame,
            {"year", "team", "classification", "conference", "division", "rating"},
            path.name,
        )
        frame["year"] = pd.to_numeric(frame["year"], errors="raise").astype(int)
        if not frame["year"].eq(season).all():
            raise ValueError(f"{path.name} 混入其他赛季")
        frame["srs_source"] = (
            "standard_fbs" if season in STANDARD_FBS_ONLY_SEASONS else "expanded"
        )
        frames.append(frame)

    ratings = pd.concat(frames, ignore_index=True)
    ratings = ratings.rename(
        columns={
            "year": "season",
            "classification": "srs_classification",
            "rating": "srs_rating",
            "conference": "srs_conference",
        }
    )
    ratings["srs_classification"] = (
        ratings["srs_classification"].astype("string").str.strip().str.lower()
    )
    ratings.loc[ratings["srs_classification"].eq(""), "srs_classification"] = pd.NA
    ratings["srs_rating"] = pd.to_numeric(ratings["srs_rating"], errors="raise")
    ratings["team_key"] = ratings["team"].map(normalize_text)
    ratings["srs_conference_key"] = ratings["srs_conference"].map(normalize_text)
    independent = ratings["srs_conference_key"].eq("") & ratings["srs_classification"].notna()
    ratings.loc[independent, "srs_conference_key"] = ratings.loc[
        independent, "srs_classification"
    ].map(lambda value: normalize_text(f"{value} Independents"))
    if ratings["team_key"].eq("").any():
        raise ValueError("SRS 中存在空学校名")
    if ratings.duplicated(["season", "team_key"]).any():
        raise ValueError("SRS 规范化后出现同学年重复学校，不能自动匹配")

    known_conference = ratings["srs_conference_key"].ne("")
    conference = (
        ratings.loc[known_conference]
        .groupby(["season", "srs_conference_key"])["srs_rating"]
        .agg(conference_srs_mean="mean", conference_srs_teams="size")
        .reset_index()
    )
    ratings = ratings.merge(
        conference,
        on=["season", "srs_conference_key"],
        how="left",
        validate="many_to_one",
    )
    return add_previous_season_strength_fallback(
        ratings, PREVIOUS_SEASON_STRENGTH_FALLBACKS
    )


def prepare_player_seasons() -> pd.DataFrame:
    """读取原有 CFBD 长表并转为每名球员每队每季一行。"""
    stats = load_college_stats(LAST_COLLEGE_SEASON)
    seasons = make_player_season_table(stats).copy()
    seasons["playerId"] = seasons["playerId"].map(normalize_player_id)
    seasons["team_key"] = seasons["team"].map(normalize_text)
    seasons["conference_key"] = seasons["conference"].map(normalize_text)
    for column in ["REC", "YDS", "TD"]:
        seasons[column] = pd.to_numeric(seasons[column], errors="coerce")
    return seasons


def apply_previous_season_efficiency_fallbacks(
    work: pd.DataFrame,
    peer: pd.DataFrame,
    conference_totals: pd.DataFrame,
    fbs_totals: pd.DataFrame,
) -> pd.DataFrame:
    """2020 基准池缺失或当年达阵基准为零时，仅沿用前一赛季基准。"""
    eligible = work["adjustment_eligible"].fillna(False).astype(bool)
    strength_fallback = work["srs_fallback_used"].fillna(False).astype(bool)
    missing_conference_pool = work["conference_REC_total"].isna()
    for metric in ["ypr", "td"]:
        current_valid = work[f"{metric}_adjustment_factor"].notna()
        work[f"{metric}_baseline_source_season"] = (
            work["season"].where(current_valid).astype("Int64")
        )
        work[f"{metric}_baseline_fallback_used"] = False

    ypr_candidates = (
        eligible
        & strength_fallback
        & missing_conference_pool
        & work["ypr_adjustment_factor"].isna()
    )
    td_candidates = (
        eligible
        & work["td_adjustment_factor"].isna()
        & (
            (strength_fallback & missing_conference_pool)
            | (
                work["conference_REC_other"].gt(0)
                & work["conference_TD_other"].eq(0)
            )
        )
    )
    candidates = ypr_candidates | td_candidates
    if not candidates.any():
        return work

    conference_lookup = conference_totals.set_index(
        ["season", "conference_key"]
    ).to_dict("index")
    fbs_lookup = fbs_totals.set_index("season").to_dict("index")
    own_conference = (
        peer.groupby(["season", "conference_key", "playerId"])[["REC", "YDS", "TD"]]
        .sum()
        .to_dict("index")
    )
    own_fbs = (
        peer.loc[peer["srs_classification"].eq("fbs")]
        .groupby(["season", "playerId"])[["REC", "YDS", "TD"]]
        .sum()
        .to_dict("index")
    )

    for index in work.index[candidates]:
        row = work.loc[index]
        previous_season = int(row["season"]) - 1
        player_id = row["playerId"]
        conference_key = row["conference_key"]
        conference = conference_lookup.get((previous_season, conference_key))
        fbs = fbs_lookup.get(previous_season)
        if conference is None or fbs is None:
            continue
        own_conference_previous = own_conference.get(
            (previous_season, conference_key, player_id), {}
        )
        own_fbs_previous = own_fbs.get((previous_season, player_id), {})
        conference_rec = (
            conference["conference_REC_total"]
            - own_conference_previous.get("REC", 0.0)
        )
        conference_yds = (
            conference["conference_YDS_total"]
            - own_conference_previous.get("YDS", 0.0)
        )
        conference_td = (
            conference["conference_TD_total"]
            - own_conference_previous.get("TD", 0.0)
        )
        fbs_rec = fbs["fbs_REC_total"] - own_fbs_previous.get("REC", 0.0)
        fbs_yds = fbs["fbs_YDS_total"] - own_fbs_previous.get("YDS", 0.0)
        fbs_td = fbs["fbs_TD_total"] - own_fbs_previous.get("TD", 0.0)
        if min(conference_rec, fbs_rec) <= 0:
            continue

        if bool(ypr_candidates.loc[index]) and min(conference_yds, fbs_yds) > 0:
            peer_ypr = conference_yds / conference_rec
            fbs_ypr = fbs_yds / fbs_rec
            work.at[index, "peer_receptions_other"] = conference_rec
            work.at[index, "peer_ypr_other"] = peer_ypr
            work.at[index, "fbs_ypr_other"] = fbs_ypr
            work.at[index, "ypr_adjustment_factor"] = fbs_ypr / peer_ypr
            work.at[index, "ypr_baseline_source_season"] = previous_season
            work.at[index, "ypr_baseline_fallback_used"] = True

        if bool(td_candidates.loc[index]) and min(conference_td, fbs_td) > 0:
            peer_td_rate = conference_td / conference_rec
            fbs_td_rate = fbs_td / fbs_rec
            if pd.isna(work.at[index, "peer_receptions_other"]):
                work.at[index, "peer_receptions_other"] = conference_rec
            work.at[index, "peer_td_per_reception_other"] = peer_td_rate
            work.at[index, "fbs_td_per_reception_other"] = fbs_td_rate
            work.at[index, "td_adjustment_factor"] = fbs_td_rate / peer_td_rate
            work.at[index, "td_baseline_source_season"] = previous_season
            work.at[index, "td_baseline_fallback_used"] = True
    return work


def add_strength_adjustments(
    player_seasons: pd.DataFrame,
    ratings: pd.DataFrame,
    target_player_ids: set[str] | None = None,
) -> pd.DataFrame:
    """按同年、同联赛其他 WR 与同年 FBS 的效率比计算逐季折算系数。

    基准池只含原始位置明确为 WR 的记录。选秀样本中的 QB／RB／TE／未知位置
    球员只要有真实接球数据，也计算自己的折算效率，但不进入 WR 基准池。
    对任意一个球员赛季，只有本人确实属于某个基准池时才从该池排除本人。
    """
    work = player_seasons.copy().reset_index(drop=True)
    target_ids = target_player_ids or set()
    strength_columns = [
        "season",
        "team_key",
        "srs_classification",
        "srs_source",
        "srs_source_season",
        "srs_fallback_used",
        "srs_rating",
        "srs_conference",
        "srs_conference_key",
        "conference_srs_mean",
        "conference_srs_teams",
    ]
    work = work.merge(
        ratings[strength_columns],
        on=["season", "team_key"],
        how="left",
        validate="many_to_one",
    )
    missing_conference = work["conference_key"].eq("")
    work.loc[missing_conference, "conference_key"] = work.loc[
        missing_conference, "srs_conference_key"
    ]

    context_mask = (
        work["REC"].gt(0)
        & work["YDS"].notna()
        & work["TD"].notna()
        & work["srs_classification"].notna()
        & work["srs_classification"].ne("")
        & work["conference_key"].notna()
        & work["conference_key"].ne("")
    )
    # 回填记录可计算目标球员自身特征，但不改变原有同年联赛／FBS 基准池。
    peer_mask = (
        context_mask
        & work["position"].eq("WR")
        & ~work["srs_fallback_used"].fillna(False).astype(bool)
    )
    sample_target_mask = work["playerId"].astype(str).isin(target_ids)
    target_mask = context_mask & (peer_mask | sample_target_mask)
    work["peer_pool_wr"] = peer_mask
    work["adjustment_eligible"] = target_mask
    if not peer_mask.any():
        raise ValueError("没有可用于联赛折算的大学 WR 记录")

    peer = work.loc[peer_mask].copy()
    conference_totals = (
        peer.groupby(["season", "conference_key"])[["REC", "YDS", "TD"]]
        .sum()
        .rename(
            columns={
                column: f"conference_{column}_total"
                for column in ["REC", "YDS", "TD"]
            }
        )
        .reset_index()
    )
    fbs_totals = (
        peer.loc[peer["srs_classification"].eq("fbs")]
        .groupby("season")[["REC", "YDS", "TD"]]
        .sum()
        .rename(
            columns={
                column: f"fbs_{column}_total" for column in ["REC", "YDS", "TD"]
            }
        )
        .reset_index()
    )
    work = work.merge(
        conference_totals,
        on=["season", "conference_key"],
        how="left",
        validate="many_to_one",
    )
    work = work.merge(fbs_totals, on="season", how="left", validate="many_to_one")

    for column in ["REC", "YDS", "TD"]:
        own_peer = work[column].where(peer_mask, 0.0)
        own_fbs_peer = own_peer.where(work["srs_classification"].eq("fbs"), 0.0)
        work.loc[target_mask, f"conference_{column}_other"] = (
            work.loc[target_mask, f"conference_{column}_total"]
            - own_peer.loc[target_mask]
        )
        work.loc[target_mask, f"fbs_{column}_other"] = (
            work.loc[target_mask, f"fbs_{column}_total"]
            - own_fbs_peer.loc[target_mask]
        )

    work["peer_receptions_other"] = work["conference_REC_other"]
    work["peer_ypr_other"] = (
        work["conference_YDS_other"] / work["conference_REC_other"]
    )
    work["peer_td_per_reception_other"] = (
        work["conference_TD_other"] / work["conference_REC_other"]
    )
    work["fbs_ypr_other"] = work["fbs_YDS_other"] / work["fbs_REC_other"]
    work["fbs_td_per_reception_other"] = (
        work["fbs_TD_other"] / work["fbs_REC_other"]
    )

    valid_ypr = (
        target_mask
        & work["conference_REC_other"].gt(0)
        & work["conference_YDS_other"].gt(0)
        & work["fbs_REC_other"].gt(0)
        & work["fbs_YDS_other"].gt(0)
    )
    valid_td = (
        target_mask
        & work["conference_REC_other"].gt(0)
        & work["conference_TD_other"].gt(0)
        & work["fbs_REC_other"].gt(0)
        & work["fbs_TD_other"].gt(0)
    )
    work["ypr_adjustment_factor"] = np.nan
    work["td_adjustment_factor"] = np.nan
    work.loc[valid_ypr, "ypr_adjustment_factor"] = (
        work.loc[valid_ypr, "fbs_ypr_other"]
        / work.loc[valid_ypr, "peer_ypr_other"]
    )
    work.loc[valid_td, "td_adjustment_factor"] = (
        work.loc[valid_td, "fbs_td_per_reception_other"]
        / work.loc[valid_td, "peer_td_per_reception_other"]
    )
    work = apply_previous_season_efficiency_fallbacks(
        work, peer, conference_totals, fbs_totals
    )
    work["adjusted_yards"] = work["YDS"] * work["ypr_adjustment_factor"]
    work["adjusted_tds"] = work["TD"] * work["td_adjustment_factor"]
    return work


def apply_manual_td_adjustments(work: pd.DataFrame) -> pd.DataFrame:
    """应用用户明确确认的两条折算达阵数，并校验原始达阵数防止错配。"""
    result = work.copy()
    result["td_manual_override"] = False
    result["td_override_note"] = ""
    matched: set[tuple[str, int]] = set()
    for (player_id, season), override in MANUAL_TD_ADJUSTED_OVERRIDES.items():
        mask = result["playerId"].astype(str).eq(player_id) & result["season"].eq(season)
        if int(mask.sum()) != 1:
            raise ValueError(
                f"人工达阵确认值必须恰好匹配一条记录：{player_id}／{season}"
            )
        raw_td = float(result.loc[mask, "TD"].iloc[0])
        if raw_td != float(override["raw_td"]):
            raise ValueError(
                f"人工达阵确认值与原始数据不符：{player_id}／{season} 原始 TD={raw_td}"
            )
        result.loc[mask, "adjusted_tds"] = float(override["adjusted_tds"])
        result.loc[mask, "td_manual_override"] = True
        result.loc[mask, "td_override_note"] = str(override["note"])
        matched.add((player_id, season))
    if matched != set(MANUAL_TD_ADJUSTED_OVERRIDES):
        raise RuntimeError("人工达阵确认值未全部应用")
    return result


def reception_weighted_average(rows: pd.DataFrame, value_column: str) -> float:
    """只按真实接球数加权；任一正接球赛季缺评级则不伪造完整均值。"""
    positive = rows["REC"].gt(0)
    if not positive.any() or rows.loc[positive, "REC"].isna().any():
        return float("nan")
    selected = rows.loc[positive]
    if selected[value_column].isna().any():
        return float("nan")
    weights = selected["REC"].astype(float)
    values = selected[value_column].astype(float)
    return float(np.average(values, weights=weights))


def pooled_ratio(rows: pd.DataFrame, numerator_column: str) -> float:
    """把分子按季相加后除以总接球数，避免简单平均放大一季少量接球。"""
    if rows["REC"].isna().any():
        return float("nan")
    positive = rows["REC"].gt(0)
    if not positive.any():
        return float("nan")
    if rows.loc[positive, numerator_column].isna().any():
        return float("nan")
    receptions = rows["REC"].sum()
    if receptions <= 0:
        return float("nan")
    return float(rows.loc[positive, numerator_column].sum() / receptions)


def period_metrics(rows: pd.DataFrame) -> dict[str, float]:
    """计算一个时期的原始／折算效率和学校、联赛强度。"""
    return {
        "ypr_raw": pooled_ratio(rows, "YDS"),
        "td_per_reception_raw": pooled_ratio(rows, "TD"),
        "ypr_strength_adjusted": pooled_ratio(rows, "adjusted_yards"),
        "td_per_reception_strength_adjusted": pooled_ratio(rows, "adjusted_tds"),
        "team_srs": reception_weighted_average(rows, "srs_rating"),
        "conference_srs_mean": reception_weighted_average(
            rows, "conference_srs_mean"
        ),
    }


def division_flags(rows: pd.DataFrame) -> tuple[str, float, float, float]:
    """最后赛季只有一个明确级别时才给分类标记。"""
    divisions = sorted(
        value
        for value in rows["srs_classification"].dropna().unique().tolist()
        if str(value).strip()
    )
    if len(divisions) != 1:
        return "", float("nan"), float("nan"), float("nan")
    division = divisions[0]
    return (
        division,
        float(division == "fbs"),
        float(division == "fcs"),
        float(division not in {"fbs", "fcs"}),
    )


def build_player_row(
    draft_row: pd.Series,
    player_seasons: pd.DataFrame,
) -> tuple[dict, pd.DataFrame]:
    """计算一名选秀球员的最后赛季与生涯特征，并返回逐季审计行。"""
    player_id = draft_row["normalized_cfbd_player_id"]
    last_season = int(draft_row["college_last_season"])
    career = player_seasons.loc[
        player_seasons["playerId"].eq(player_id)
        & player_seasons["season"].le(last_season)
    ].sort_values(["season", "team"])
    final = career.loc[career["season"].eq(last_season)]

    values: dict[str, object] = {
        "college_last_season": last_season,
        "college_cfbd_player_id": player_id,
        "college_cfbd_player_name": joined_unique(final, "player"),
        "college_cfbd_team": joined_unique(final, "team"),
        "college_cfbd_conference": joined_unique(final, "conference"),
        "college_last_team_yards_share": draft_row["college_last_team_yards_share"],
        "college_career_first_season": (
            int(career["season"].min()) if not career.empty else pd.NA
        ),
        "college_career_seasons": (
            int(career["season"].nunique()) if not career.empty else pd.NA
        ),
    }
    for prefix in ["college_last", "college_career"]:
        for metric in [
            "ypr_raw",
            "td_per_reception_raw",
            "ypr_strength_adjusted",
            "td_per_reception_strength_adjusted",
            "team_srs",
            "conference_srs_mean",
        ]:
            values[f"{prefix}_{metric}"] = float("nan")
    values["college_career_team_srs_rec_weighted"] = float("nan")
    values["college_career_conference_srs_rec_weighted"] = float("nan")

    if not final.empty:
        last_metrics = period_metrics(final)
        for metric, value in last_metrics.items():
            values[f"college_last_{metric}"] = value
        (
            division,
            is_fbs,
            is_fcs,
            is_below_fcs,
        ) = division_flags(final)
        values["college_last_division"] = division
        values["college_last_is_fbs"] = is_fbs
        values["college_last_is_fcs"] = is_fcs
        values["college_last_is_below_fcs"] = is_below_fcs
    else:
        values["college_last_division"] = ""
        values["college_last_is_fbs"] = float("nan")
        values["college_last_is_fcs"] = float("nan")
        values["college_last_is_below_fcs"] = float("nan")

    if not career.empty:
        career_metrics = period_metrics(career)
        values["college_career_ypr_raw"] = career_metrics["ypr_raw"]
        values["college_career_td_per_reception_raw"] = career_metrics[
            "td_per_reception_raw"
        ]
        values["college_career_ypr_strength_adjusted"] = career_metrics[
            "ypr_strength_adjusted"
        ]
        values["college_career_td_per_reception_strength_adjusted"] = career_metrics[
            "td_per_reception_strength_adjusted"
        ]
        values["college_career_team_srs_rec_weighted"] = career_metrics["team_srs"]
        values["college_career_conference_srs_rec_weighted"] = career_metrics[
            "conference_srs_mean"
        ]

    missing = [feature for feature in MODEL_FEATURES if pd.isna(values.get(feature))]
    values["college_features_ready_v2"] = not missing
    values["college_feature_status_v2"] = (
        "ready" if not missing else "missing_efficiency_or_strength"
    )
    values["college_missing_features_v2"] = ";".join(missing)

    audit = career.reindex(columns=SEASON_AUDIT_COLUMNS).copy()
    audit.insert(0, "draft_pick", int(draft_row["draft_pick"]))
    audit.insert(0, "draft_season", int(draft_row["draft_season"]))
    audit.insert(2, "player_name", draft_row["player_name"])
    audit["is_last_college_season"] = audit["season"].eq(last_season)
    return values, audit


def make_summary(features: pd.DataFrame) -> pd.DataFrame:
    """按选秀届汇总人数、可用率和学校级别，不用 NFL 标签。"""
    rows: list[dict] = []
    for season in sorted(features["draft_season"].unique()):
        group = features.loc[features["draft_season"].eq(season)]
        rows.append(
            {
                "draft_season": season,
                "players": len(group),
                "features_ready": int(group["college_features_ready_v2"].sum()),
                "needs_review": int((~group["college_features_ready_v2"]).sum()),
                "last_season_fbs": int(group["college_last_division"].eq("fbs").sum()),
                "last_season_fcs": int(group["college_last_division"].eq("fcs").sum()),
                "last_season_below_fcs": int(
                    (~group["college_last_division"].isin(["fbs", "fcs", ""])).sum()
                ),
                "division_missing": int(group["college_last_division"].eq("").sum()),
            }
        )
    return pd.DataFrame(rows)


def make_protocol() -> pd.DataFrame:
    """把计算口径写成机器可核查的独立记录。"""
    rows = [
        ("model_training", "not_performed"),
        ("nfl_labels_used_for_adjustment", "no"),
        ("model_total_yards_receptions_tds", "excluded"),
        ("efficiency_ypr", "sum(YDS)/sum(REC)"),
        ("efficiency_td_rate", "sum(TD)/sum(REC)"),
        ("peer_pool", "same_season_same_conference_other_WR_with_positive_REC"),
        ("target_position_rule", "sample_QB_RB_TE_unknown_allowed_for_own_adjustment_not_peer_pool"),
        ("reference_pool", "same_season_FBS_WR_with_positive_REC"),
        ("self_exclusion", "player_row_removed_from_conference_and_FBS_baselines"),
        ("ypr_factor", "FBS_YPR_other/conference_YPR_other"),
        ("td_factor", "FBS_TD_per_REC_other/conference_TD_per_REC_other"),
        ("adjusted_ypr", "sum(YDS*ypr_factor)/sum(REC)"),
        ("adjusted_td_rate", "sum(TD*td_factor)/sum(REC)"),
        ("school_strength", "CFBD expanded SRS; 2020 standard FBS-only SRS; missing 2020 teams use 2019"),
        ("classification_field", "CFBD classification; division is conference subdivision; missing 2020 uses 2019"),
        ("expanded_srs_2020", "missing_team_rows_filled_from_2019_with_source_season_marker"),
        ("strength_fallback_scope", "target_own_features_only_fallback_rows_excluded_from_peer_and_FBS_pools"),
        ("conference_strength", "mean member school SRS same season; missing 2020 uses 2019 conference mean"),
        ("missing_2020_efficiency_pool_fallback", "2019_same_conference_and_FBS_YPR_and_TD_rates_with_self_exclusion"),
        ("td_zero_baseline_fallback", "previous_season_same_conference_and_FBS_rates_with_self_exclusion"),
        ("efficiency_fallback_limit", "immediate_previous_season_only_no_recursive_fill"),
        ("manual_td_adjusted_overrides", "DeMarco Sampson 2005=1; Matt Hazel 2011=0; explicitly user approved"),
        ("career_strength_weight", "receptions"),
        ("missing_values", "approved_previous_season_fallback_other_missing_kept_never_zero_filled"),
        ("catch_rate", "not_available_no_targets_in_source"),
        ("source_files", "full_college_model_sample.csv and CFBD raw receiving/SRS"),
    ]
    return pd.DataFrame(rows, columns=["rule", "value"])


def main() -> None:
    sample = read_sample()
    ratings = prepare_strength_data()
    player_seasons = prepare_player_seasons()
    adjusted_seasons = add_strength_adjustments(
        player_seasons,
        ratings,
        set(sample["normalized_cfbd_player_id"]),
    )
    adjusted_seasons = apply_manual_td_adjustments(adjusted_seasons)

    feature_rows: list[dict] = []
    season_audits: list[pd.DataFrame] = []
    for row in sample.itertuples(index=False):
        draft_row = pd.Series(row._asdict())
        values, audit = build_player_row(draft_row, adjusted_seasons)
        feature_rows.append(
            {
                "draft_season": int(draft_row["draft_season"]),
                "draft_pick": int(draft_row["draft_pick"]),
                "player_name": draft_row["player_name"],
                "college": draft_row["college"],
                **values,
            }
        )
        season_audits.append(audit)

    features = pd.DataFrame(feature_rows)
    season_audit = pd.concat(season_audits, ignore_index=True)
    if len(features) != EXPECTED_SAMPLE_SIZE or features.duplicated(KEYS).any():
        raise RuntimeError("2.0 大学输出人数或主键异常")
    if season_audit.duplicated(
        KEYS + ["season", "playerId", "team"]
    ).any():
        raise RuntimeError("2.0 大学逐季审计表出现重复记录")

    model_columns = (
        KEYS
        + [
            "player_name",
            "college",
            "college_last_season",
            "college_cfbd_player_id",
            "college_cfbd_team",
            "college_cfbd_conference",
            "college_last_division",
        ]
        + MODEL_FEATURES
        + ["college_features_ready_v2", "college_feature_status_v2"]
    )
    model_features = features[model_columns].copy()
    review = features.loc[~features["college_features_ready_v2"]].copy()
    summary = make_summary(features)
    protocol = make_protocol()
    dictionary = pd.DataFrame(
        [
            {"feature": feature, "meaning": FEATURE_MEANINGS[feature]}
            for feature in MODEL_FEATURES
        ]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "v2_college_player_features.csv": features,
        "v2_college_model_features.csv": model_features,
        "v2_college_player_season_audit.csv": season_audit,
        "v2_college_feature_review.csv": review,
        "v2_college_feature_summary.csv": summary,
        "v2_college_feature_dictionary.csv": dictionary,
        "v2_college_protocol.csv": protocol,
    }
    for filename, frame in outputs.items():
        frame.to_csv(OUTPUT_DIR / filename, index=False)

    print("2.0 大学效率与学校／联赛强度特征已生成；未训练模型")
    print(f"输入球员：{len(features)} 人")
    print(f"新特征完整：{features['college_features_ready_v2'].sum()} 人")
    print(f"需要核查：{(~features['college_features_ready_v2']).sum()} 人")
    strength_fallback = season_audit["srs_fallback_used"].fillna(False).astype(bool)
    ypr_fallback = season_audit["ypr_baseline_fallback_used"].fillna(False).astype(bool)
    td_fallback = season_audit["td_baseline_fallback_used"].fillna(False).astype(bool)
    manual_td = season_audit["td_manual_override"].fillna(False).astype(bool)
    print(f"沿用前一年学校／联赛强度：{strength_fallback.sum()} 条球员赛季")
    print(f"沿用前一年每次接球码数折算基准：{ypr_fallback.sum()} 条球员赛季")
    print(f"沿用前一年达阵折算基准：{td_fallback.sum()} 条球员赛季")
    print(f"用户确认的人工达阵值：{manual_td.sum()} 条球员赛季")
    print("最后大学赛季级别分布：")
    print(features["college_last_division"].replace("", "missing").value_counts().to_string())
    print("\n分届汇总：")
    print(summary.to_string(index=False))
    print(f"\n输出目录：{OUTPUT_DIR.relative_to(PROJECT_ROOT)}")
    print("新模型特征不含大学总码数、总接球数、总达阵数；审计表保留计算分母。")


if __name__ == "__main__":
    main()
