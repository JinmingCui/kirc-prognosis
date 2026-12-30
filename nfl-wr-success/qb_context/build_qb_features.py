"""构建选秀前 QB 强度特征与新秀赛季真实 QB 环境审计表。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE = SCRIPT_DIR.parent
RAW_DIR = SCRIPT_DIR / "data" / "raw" / "nflverse" / "stats_player_reg"
OUTPUT_DIR = SCRIPT_DIR / "data" / "processed"
LABEL_PATH = WORKSPACE / "data" / "processed" / "career_800_labels" / "career_800_model_sample.csv"
ROOKIE_PATH = WORKSPACE / "data" / "processed" / "full_college_model_sample.csv"
KEYS = ["draft_season", "draft_pick"]
TEAM_ALIASES = {
    "LAR": "LA", "LVR": "LV", "NWE": "NE", "SDG": "LAC", "SFO": "SF",
    "NOR": "NO", "TAM": "TB", "GNB": "GB", "KAN": "KC",
    # 当前 nflverse 赛季文件把历史球队也回溯为现今代码。
    "STL": "LA", "SD": "LAC", "OAK": "LV",
}


def normalize_team(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().replace(TEAM_ALIASES)


def load_qb_player_seasons() -> pd.DataFrame:
    frames = []
    for season in range(2012, 2026):
        path = RAW_DIR / f"stats_player_reg_{season}.csv"
        if not path.exists():
            raise FileNotFoundError(f"先运行下载脚本；缺少 {path}")
        frame = pd.read_csv(path)
        frames.append(frame)
    players = pd.concat(frames, ignore_index=True)
    players = players.rename(columns={"recent_team": "team"})
    players["team"] = normalize_team(players["team"])
    numeric = ["attempts", "sacks_suffered", "passing_epa", "passing_yards", "passing_tds", "passing_interceptions"]
    for column in numeric:
        players[column] = pd.to_numeric(players[column], errors="raise")
    qb = players.loc[players["position"].eq("QB") & players["attempts"].gt(0)].copy()
    qb["qb_dropbacks"] = qb["attempts"] + qb["sacks_suffered"]
    qb = qb.loc[qb["qb_dropbacks"].gt(0)].copy()
    if qb["passing_epa"].isna().any() or qb.duplicated(["season", "player_id"]).any():
        raise ValueError("QB EPA 缺失或球员赛季键重复")
    if not qb["season"].between(2012, 2025).all():
        raise ValueError("QB 数据超出校验年份")
    return qb


def build_team_strength(qb: pd.DataFrame) -> pd.DataFrame:
    totals = qb.groupby(["season", "team"], as_index=False).agg(
        qb_team_attempts=("attempts", "sum"),
        qb_team_sacks=("sacks_suffered", "sum"),
        qb_team_dropbacks=("qb_dropbacks", "sum"),
        qb_team_passing_epa=("passing_epa", "sum"),
        qb_team_passing_yards=("passing_yards", "sum"),
        qb_team_passing_tds=("passing_tds", "sum"),
        qb_team_interceptions=("passing_interceptions", "sum"),
        qb_count=("player_id", "nunique"),
    )
    primary_index = qb.groupby(["season", "team"])["qb_dropbacks"].idxmax()
    primary = qb.loc[primary_index, [
        "season", "team", "player_id", "player_display_name", "attempts", "sacks_suffered",
        "qb_dropbacks", "passing_epa", "passing_yards", "passing_tds", "passing_interceptions",
    ]].copy()
    primary = primary.rename(columns={
        "player_id": "qb_primary_player_id",
        "player_display_name": "qb_primary_player_name",
        "attempts": "qb_primary_attempts",
        "sacks_suffered": "qb_primary_sacks",
        "qb_dropbacks": "qb_primary_dropbacks",
        "passing_epa": "qb_primary_passing_epa",
        "passing_yards": "qb_primary_passing_yards",
        "passing_tds": "qb_primary_passing_tds",
        "passing_interceptions": "qb_primary_interceptions",
    })
    team = totals.merge(primary, on=["season", "team"], how="inner", validate="one_to_one")
    team["qb_team_epa_per_dropback"] = team["qb_team_passing_epa"] / team["qb_team_dropbacks"]
    team["qb_primary_epa_per_dropback"] = team["qb_primary_passing_epa"] / team["qb_primary_dropbacks"]
    league = qb.groupby("season").agg(league_qb_epa=("passing_epa", "sum"), league_qb_dropbacks=("qb_dropbacks", "sum"))
    league["league_qb_epa_per_dropback"] = league["league_qb_epa"] / league["league_qb_dropbacks"]
    team = team.merge(league[["league_qb_epa_per_dropback"]], left_on="season", right_index=True, how="left", validate="many_to_one")
    team["qb_team_epa_per_dropback_era_adjusted"] = team["qb_team_epa_per_dropback"] - team["league_qb_epa_per_dropback"]
    team["qb_primary_epa_per_dropback_era_adjusted"] = team["qb_primary_epa_per_dropback"] - team["league_qb_epa_per_dropback"]
    team["qb_primary_dropback_share"] = team["qb_primary_dropbacks"] / team["qb_team_dropbacks"]
    if team.duplicated(["season", "team"]).any() or len(team) != 14 * 32:
        raise ValueError("球队 QB 赛季表不是 2012—2025 每年 32 队")
    if not np.isfinite(team[["qb_team_epa_per_dropback", "qb_primary_epa_per_dropback"]].to_numpy()).all():
        raise ValueError("球队 QB 效率含无效值")
    return team.sort_values(["season", "team"]).reset_index(drop=True)


def attach_context(base: pd.DataFrame, team: pd.DataFrame, *, season_column: str, team_column: str, prefix: str) -> pd.DataFrame:
    context = base.copy()
    context["_context_season"] = pd.to_numeric(context[season_column], errors="raise").astype(int)
    context["_context_team"] = normalize_team(context[team_column])
    renamed = team.rename(columns={
        "season": "_context_season", "team": "_context_team",
        **{column: f"{prefix}{column}" for column in team.columns if column not in ["season", "team"]},
    })
    merged = context.merge(renamed, on=["_context_season", "_context_team"], how="left", validate="many_to_one", indicator=True)
    return merged


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    qb = load_qb_player_seasons()
    team = build_team_strength(qb)
    qb.to_csv(OUTPUT_DIR / "qb_player_seasons_2012_2025.csv", index=False)
    team.to_csv(OUTPUT_DIR / "team_qb_strength_2012_2025.csv", index=False)

    labels = pd.read_csv(LABEL_PATH)
    rookie = pd.read_csv(ROOKIE_PATH)
    identity = labels[KEYS + ["player_name", "draft_team"]].copy()
    rookie_columns = KEYS + ["player_name", "nfl_y1_season", "nfl_y1_team", "nfl_y1_status"]
    identity = identity.merge(rookie[rookie_columns], on=KEYS, how="left", suffixes=("", "_rookie"), validate="one_to_one")
    matched_names = identity["player_name_rookie"].notna()
    name_mismatch = matched_names & ~identity["player_name"].eq(identity["player_name_rookie"])
    if len(identity) != 296 or name_mismatch.any():
        raise ValueError(f"标签与新秀球队输入匹配合并异常：合并 {len(identity)} 人，姓名冲突 {int(name_mismatch.sum())} 人")
    print(f"新秀审计输入缺少 {int((~matched_names).sum())} 人；不影响 296 人的选秀前球队特征")
    identity = identity.drop(columns="player_name_rookie")
    identity["qb_context_season"] = identity["draft_season"] - 1

    draft = attach_context(identity, team, season_column="qb_context_season", team_column="draft_team", prefix="draft_")
    if not draft["_merge"].eq("both").all():
        unmatched = draft.loc[draft["_merge"].ne("both"), KEYS + ["draft_team", "qb_context_season"]]
        raise ValueError(f"选秀前球队 QB 匹配不完整：\n{unmatched.to_string(index=False)}")
    draft = draft.drop(columns=["_merge", "_context_season", "_context_team"])
    if not draft["qb_context_season"].lt(draft["draft_season"]).all():
        raise AssertionError("选秀前 QB 特征发生时间穿越")
    draft.to_csv(OUTPUT_DIR / "draft_time_qb_features.csv", index=False)

    rookie_base = identity.loc[identity["nfl_y1_season"].notna() & identity["nfl_y1_team"].notna()].copy()
    rookie_actual = attach_context(rookie_base, team, season_column="nfl_y1_season", team_column="nfl_y1_team", prefix="rookie_")
    unmatched_rookie = rookie_actual["_merge"].ne("both")
    if unmatched_rookie.any():
        raise ValueError(f"新秀真实球队 QB 匹配不完整：{unmatched_rookie.sum()} 人")
    rookie_actual = rookie_actual.drop(columns=["_merge", "_context_season", "_context_team"])
    if not rookie_actual["nfl_y1_season"].ge(rookie_actual["draft_season"]).all():
        raise AssertionError("新秀赛季早于选秀赛季")
    audit_columns = KEYS + ["player_name", "draft_team", "nfl_y1_season", "nfl_y1_team", "nfl_y1_status"] + [
        column for column in rookie_actual.columns if column.startswith("rookie_qb_")
    ]
    rookie_actual[audit_columns].to_csv(OUTPUT_DIR / "rookie_qb_context_audit_only.csv", index=False)

    draft_model_columns = KEYS + [
        "draft_qb_team_epa_per_dropback_era_adjusted",
        "draft_qb_primary_epa_per_dropback_era_adjusted",
    ]
    modeling = pd.read_csv(WORKSPACE / "residual_modeling" / "data" / "residual_modeling_sample.csv")
    merged = modeling.merge(draft[draft_model_columns], on=KEYS, how="left", validate="one_to_one")
    if len(merged) != len(modeling) or merged[draft_model_columns[2:]].isna().any().any():
        raise ValueError("建模输入 QB 特征合并不完整")
    merged.to_csv(SCRIPT_DIR / "data" / "residual_modeling_with_draft_qb.csv", index=False)

    print("QB 特征构建完成；主特征严格使用选秀前一季")
    print(f"球队赛季：{len(team)} 行；选秀球员：{len(draft)} 人；新秀审计：{len(rookie_actual)} 人")
    print("\n选秀前 QB 特征范围：")
    print(draft[draft_model_columns[2:]].describe().loc[["min", "mean", "max"]].to_string())
    print("\n分届主力 QB（示例审计字段已完整保存）：")
    print(draft.groupby("draft_season").agg(players=("player_name", "size"), qb_feature_missing=("draft_qb_team_epa_per_dropback_era_adjusted", lambda x: int(x.isna().sum()))).to_string())
    print(f"\n输出目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
