"""构建入队前外接手竞争与新秀实际队内战术地位特征。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE = SCRIPT_DIR.parent
sys.path.insert(0, str(WORKSPACE / "qb_context"))
from build_qb_features import KEYS, RAW_DIR, normalize_team

OUTPUT_DIR = SCRIPT_DIR / "data" / "processed"
LABEL_PATH = WORKSPACE / "data" / "processed" / "career_800_labels" / "career_800_model_sample.csv"
ROOKIE_PATH = WORKSPACE / "data" / "processed" / "full_college_model_sample.csv"
RESIDUAL_PATH = WORKSPACE / "residual_modeling" / "data" / "residual_modeling_sample.csv"


def load_player_seasons() -> pd.DataFrame:
    frames = [pd.read_csv(RAW_DIR / f"stats_player_reg_{season}.csv") for season in range(2012, 2026)]
    players = pd.concat(frames, ignore_index=True).rename(columns={"recent_team": "team"})
    players["team"] = normalize_team(players["team"])
    numeric = ["games", "targets", "receptions", "receiving_yards", "receiving_tds", "target_share"]
    for column in numeric:
        players[column] = pd.to_numeric(players[column], errors="coerce")
    if players.duplicated(["season", "player_id"]).any():
        raise ValueError("球员赛季键重复")

    roster_dir = SCRIPT_DIR / "data" / "raw" / "nflverse" / "rosters"
    rosters = []
    for season in range(2012, 2026):
        roster = pd.read_csv(roster_dir / f"roster_{season}.csv")
        roster = roster.loc[roster["position"].isin(["WR", "TE", "RB"])]
        rosters.append(roster[["season", "gsis_id", "position"]])
    positions = pd.concat(rosters, ignore_index=True).dropna(subset=["gsis_id", "position"]).drop_duplicates()
    positions = positions.rename(columns={"gsis_id": "player_id", "position": "roster_position"})
    if positions.duplicated(["season", "player_id"]).any():
        conflicts = positions.loc[positions.duplicated(["season", "player_id"], keep=False)].sort_values(["season", "player_id"])
        raise ValueError(f"同一球员同年 roster 位置冲突：\n{conflicts.to_string(index=False)}")
    players = players.merge(positions, on=["season", "player_id"], how="left", validate="one_to_one")
    targeted = players["targets"].gt(0)
    unmatched = players.loc[targeted & players["roster_position"].isna()]
    players["position_source"] = players["roster_position"].notna().map({True: "season_roster", False: "stats_current_position_fallback"})
    players["receiver_position"] = players["roster_position"].fillna(players["position"])
    print(f"有 {len(unmatched)} 个有目标的球员赛季缺少 roster，保留并使用统计表位置回退")
    return players


def build_team_incumbents(players: pd.DataFrame) -> pd.DataFrame:
    wr = players.loc[players["receiver_position"].eq("WR")].copy()
    if wr[["receiving_yards", "targets", "target_share"]].isna().any().any():
        raise ValueError("外接手赛季数据存在意外缺失")
    wr = wr.sort_values(["season", "team", "receiving_yards", "targets"], ascending=[True, True, False, False])
    rows = []
    for (season, team), group in wr.groupby(["season", "team"], sort=True):
        ordered = group.sort_values(["receiving_yards", "targets"], ascending=False)
        top = ordered.iloc[0]
        second = ordered.iloc[1] if len(ordered) > 1 else top
        rows.append({
            "season": season,
            "team": team,
            "incumbent_wr1_player_id": top["player_id"],
            "incumbent_wr1_player_name": top["player_display_name"],
            "incumbent_wr1_yards": top["receiving_yards"],
            "incumbent_wr2_yards": second["receiving_yards"] if len(ordered) > 1 else 0,
            "incumbent_wr1_targets": top["targets"],
            "incumbent_wr1_target_share": top["target_share"],
            "incumbent_good_wr_count_800": int(ordered["receiving_yards"].ge(800).sum()),
            "incumbent_good_wr_count_1000": int(ordered["receiving_yards"].ge(1000).sum()),
            "incumbent_wr_total_yards": ordered["receiving_yards"].sum(),
            "incumbent_wr_total_targets": ordered["targets"].sum(),
        })
    team = pd.DataFrame(rows)
    era_mean = team.groupby("season")["incumbent_wr1_yards"].mean().rename("league_team_wr1_yards_mean")
    team = team.merge(era_mean, left_on="season", right_index=True, how="left", validate="many_to_one")
    team["incumbent_wr1_yards_era_adjusted"] = team["incumbent_wr1_yards"] - team["league_team_wr1_yards_mean"]
    if len(team) != 448 or team.duplicated(["season", "team"]).any():
        raise ValueError("外接手球队赛季覆盖异常")
    return team


def attach_incumbents(base: pd.DataFrame, team: pd.DataFrame, season_column: str, team_column: str) -> pd.DataFrame:
    context = base.copy()
    context["_context_season"] = pd.to_numeric(context[season_column], errors="raise").astype(int)
    context["_context_team"] = normalize_team(context[team_column])
    renamed = team.rename(columns={"season": "_context_season", "team": "_context_team"})
    merged = context.merge(renamed, on=["_context_season", "_context_team"], how="left", validate="many_to_one", indicator=True)
    if not merged["_merge"].eq("both").all():
        raise ValueError("入队前外接手球队匹配不完整")
    return merged.drop(columns=["_merge", "_context_season", "_context_team"])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    players = load_player_seasons()
    team = build_team_incumbents(players)
    team.to_csv(OUTPUT_DIR / "team_incumbent_wr_strength_2012_2025.csv", index=False)

    labels = pd.read_csv(LABEL_PATH)
    rookie = pd.read_csv(ROOKIE_PATH)
    base = labels[KEYS + ["player_name", "gsis_id", "draft_team", "success_800_season"]].merge(
        rookie[KEYS + ["nfl_y1_season", "nfl_y1_team", "nfl_y1_games", "nfl_y1_receiving_yards", "nfl_y1_targets" if "nfl_y1_targets" in rookie.columns else "nfl_y1_receptions"]],
        on=KEYS, how="left", validate="one_to_one"
    )
    base["incumbent_context_season"] = base["draft_season"] - 1
    draft = attach_incumbents(base, team, "incumbent_context_season", "draft_team")
    draft.columns = [f"draft_{column}" if column.startswith("incumbent_") else column for column in draft.columns]
    if not draft["draft_incumbent_context_season"].lt(draft["draft_season"]).all():
        raise AssertionError("入队前竞争特征发生时间穿越")
    draft.to_csv(OUTPUT_DIR / "draft_time_incumbent_wr_features.csv", index=False)

    residual = pd.read_csv(RESIDUAL_PATH)
    draft_features = KEYS + [
        "draft_incumbent_wr1_yards_era_adjusted",
        "draft_incumbent_good_wr_count_800",
        "draft_incumbent_wr1_target_share",
    ]
    modeling = residual.merge(draft[draft_features], on=KEYS, how="left", validate="one_to_one")
    if len(modeling) != len(residual) or modeling[draft_features[2:]].isna().any().any():
        raise ValueError("残差建模输入合并外接手竞争特征失败")
    modeling.to_csv(SCRIPT_DIR / "data" / "residual_modeling_with_incumbent_wr.csv", index=False)

    rookie_base = base.loc[base["nfl_y1_season"].notna() & base["nfl_y1_team"].notna()].copy()
    rookie_base["team"] = normalize_team(rookie_base["nfl_y1_team"])
    rookie_base["season"] = rookie_base["nfl_y1_season"].astype(int)
    wr_seasons = players.loc[players["receiver_position"].isin(["WR", "TE", "RB"])].copy()
    role = rookie_base.merge(
        wr_seasons[["season", "team", "player_id", "targets", "target_share", "receiving_yards", "receptions", "receiving_tds"]],
        left_on=["season", "team", "gsis_id"], right_on=["season", "team", "player_id"], how="left", validate="one_to_one"
    )
    if role["player_id"].isna().any():
        missing = role.loc[role["player_id"].isna(), KEYS + ["player_name", "gsis_id", "season", "team"]]
        raise ValueError(f"新秀外接手赛季记录匹配失败：\n{missing.to_string(index=False)}")
    team_wr = wr_seasons[["season", "team", "player_id", "targets", "receiving_yards", "target_share"]]
    role["rookie_wr_target_rank"] = role.groupby(["season", "team"])["targets"].rank(method="min", ascending=False)
    # 排名必须基于球队全部 WR，而非仅新秀样本，另行用完整球队表计算。
    target_ranks = team_wr.copy()
    target_ranks["rookie_wr_target_rank"] = target_ranks.groupby(["season", "team"])["targets"].rank(method="min", ascending=False)
    target_ranks["rookie_wr_yards_rank"] = target_ranks.groupby(["season", "team"])["receiving_yards"].rank(method="min", ascending=False)
    role = role.drop(columns="rookie_wr_target_rank").merge(
        target_ranks[["season", "team", "player_id", "rookie_wr_target_rank", "rookie_wr_yards_rank"]],
        on=["season", "team", "player_id"], how="left", validate="one_to_one"
    )
    role["rookie_wr_is_top2_targets"] = role["rookie_wr_target_rank"].le(2).astype(int)
    role["rookie_wr_team_total_targets"] = role.groupby(["season", "team"])["targets"].transform("sum")
    # 同样用完整球队表计算球队总量，避免只累计选秀样本。
    team_totals = team_wr.groupby(["season", "team"], as_index=False).agg(
        rookie_wr_team_total_targets_full=("targets", "sum"),
        rookie_wr_team_total_yards=("receiving_yards", "sum"),
    )
    role = role.drop(columns="rookie_wr_team_total_targets").merge(team_totals, on=["season", "team"], how="left", validate="many_to_one")
    role = role.rename(columns={"rookie_wr_team_total_targets_full": "rookie_wr_team_total_targets"})
    role = role.rename(columns={
        "targets": "rookie_wr_targets", "target_share": "rookie_wr_target_share",
        "receiving_yards": "rookie_wr_receiving_yards_official", "receptions": "rookie_wr_receptions_official",
        "receiving_tds": "rookie_wr_receiving_tds_official",
    })
    role = attach_incumbents(role, team, "incumbent_context_season", "draft_team")
    role["rookie_wr_target_share_minus_incumbent_wr1"] = role["rookie_wr_target_share"] - role["incumbent_wr1_target_share"]
    role.to_csv(OUTPUT_DIR / "rookie_wr_role_audit_only.csv", index=False)

    dynamic = modeling.merge(labels[KEYS + ["gsis_id", "success_800_season"]], on=KEYS, how="left", validate="one_to_one")
    role_columns = KEYS + ["rookie_wr_target_share", "rookie_wr_target_rank", "rookie_wr_yards_rank", "rookie_wr_is_top2_targets", "rookie_wr_targets"]
    dynamic = dynamic.merge(role[role_columns], on=KEYS, how="left", validate="one_to_one")
    dynamic = dynamic.merge(rookie[KEYS + ["nfl_y1_season", "nfl_y1_receiving_yards"]], on=KEYS, how="left", validate="one_to_one")
    dynamic["dynamic_context_season"] = dynamic["nfl_y1_season"].fillna(dynamic["draft_season"])
    rookie_success = dynamic["success_800_season"].notna() & dynamic["success_800_season"].le(dynamic["dynamic_context_season"])
    dynamic = dynamic.loc[~rookie_success].copy()
    dynamic["success_800_after_rookie_observed"] = (
        dynamic["success_800_season"].notna() & dynamic["success_800_season"].gt(dynamic["dynamic_context_season"])
    ).astype(int)
    dynamic["nfl_y1_receiving_yards"] = dynamic["nfl_y1_receiving_yards"].fillna(0)
    dynamic["rookie_wr_receiving_yards_log1p"] = np.log1p(dynamic["nfl_y1_receiving_yards"])
    for column in ["rookie_wr_target_share", "rookie_wr_targets", "rookie_wr_is_top2_targets"]:
        dynamic[column] = dynamic[column].fillna(0)
    dynamic["rookie_wr_target_rank"] = dynamic["rookie_wr_target_rank"].fillna(99)
    dynamic["rookie_wr_yards_rank"] = dynamic["rookie_wr_yards_rank"].fillna(99)
    dynamic.to_csv(SCRIPT_DIR / "data" / "rookie_wr_role_modeling_sample.csv", index=False)

    print("入队前竞争与新秀战术地位特征已生成")
    print(f"球队赛季 {len(team)} 行；选秀特征 {len(draft)} 人；实际战术地位审计 {len(role)} 人")
    print("\n入队前是否有 800 码外接手（296 人）：")
    print(draft["draft_incumbent_good_wr_count_800"].value_counts().sort_index().to_string())
    print("\n新秀目标排名分布（有官方新秀记录者）：")
    print(role["rookie_wr_target_rank"].value_counts().sort_index().head(12).to_string())
    print(f"\n输出目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
