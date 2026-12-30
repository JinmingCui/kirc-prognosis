"""生成“生涯中任意一季接球码数严格超过 800”的新标签，不覆盖旧标签。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parents[1]
INPUT_DIR = WORKSPACE / "data" / "processed" / "v2_snap_labels"
OUTPUT_DIR = WORKSPACE / "data" / "processed" / "career_800_labels"
BASE_PATH = INPUT_DIR / "v2_snap_model_sample.csv"
SEASONS_PATH = INPUT_DIR / "v2_snap_player_seasons.csv"
KEYS = ["draft_season", "draft_pick"]
LABEL = "success_800_ever_observed"
THRESHOLD_YARDS = 800
OBSERVED_THROUGH_SEASON = 2025
EXPECTED_PLAYERS = 296


def summarize_labels(base: pd.DataFrame, seasons: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if base.duplicated(KEYS).any():
        raise ValueError("选秀样本存在重复主键")
    required = KEYS + ["nfl_season", "career_season", "receiving_yards"]
    missing = [column for column in required if column not in seasons.columns]
    if missing:
        raise ValueError(f"逐季数据缺少字段：{missing}")
    selected = seasons.merge(base[KEYS], on=KEYS, how="inner", validate="many_to_one")
    if selected.duplicated(KEYS + ["nfl_season"]).any():
        raise ValueError("同一球员同一 NFL 赛季出现重复记录")
    selected = selected.copy()
    selected["receiving_yards"] = pd.to_numeric(selected["receiving_yards"], errors="coerce")
    selected["success_800_this_season"] = selected["receiving_yards"].gt(THRESHOLD_YARDS)
    if selected["nfl_season"].max() > OBSERVED_THROUGH_SEASON:
        raise ValueError("逐季数据超过声明的观察截止赛季")

    rows: list[dict] = []
    for key, group in selected.groupby(KEYS, sort=False):
        valid = group.loc[group["receiving_yards"].notna()].sort_values("nfl_season")
        successes = valid.loc[valid["receiving_yards"].gt(THRESHOLD_YARDS)]
        first_success = successes.iloc[0] if not successes.empty else None
        max_yards = valid["receiving_yards"].max() if not valid.empty else float("nan")
        max_row = valid.loc[valid["receiving_yards"].eq(max_yards)].iloc[0] if not valid.empty else None
        rows.append(
            {
                "draft_season": int(key[0]),
                "draft_pick": int(key[1]),
                LABEL: int(not successes.empty),
                "label_status_800": "success_observed" if not successes.empty else "not_yet_success_through_2025",
                "observed_through_season": OBSERVED_THROUGH_SEASON,
                "nfl_yard_seasons_observed": int(valid["nfl_season"].nunique()),
                "first_nfl_yard_season": int(valid["nfl_season"].min()) if not valid.empty else pd.NA,
                "last_nfl_yard_season": int(valid["nfl_season"].max()) if not valid.empty else pd.NA,
                "success_800_season": int(first_success["nfl_season"]) if first_success is not None else pd.NA,
                "success_800_career_season": int(first_success["career_season"]) if first_success is not None else pd.NA,
                "success_800_yards": float(first_success["receiving_yards"]) if first_success is not None else pd.NA,
                "max_career_season_yards_observed": float(max_yards) if not valid.empty else pd.NA,
                "max_career_yards_season": int(max_row["nfl_season"]) if max_row is not None else pd.NA,
            }
        )
    summaries = pd.DataFrame(rows)
    labels = base.merge(summaries, on=KEYS, how="left", validate="one_to_one")
    no_yard_record = labels[LABEL].isna()
    labels.loc[no_yard_record, LABEL] = 0
    labels.loc[no_yard_record, "label_status_800"] = "no_nfl_yard_record_through_2025"
    labels.loc[no_yard_record, "observed_through_season"] = OBSERVED_THROUGH_SEASON
    labels.loc[no_yard_record, "nfl_yard_seasons_observed"] = 0
    labels[LABEL] = labels[LABEL].astype(int)
    labels["nfl_yard_seasons_observed"] = labels["nfl_yard_seasons_observed"].astype(int)
    labels["label_changed_vs_snap_500"] = labels[LABEL].astype("Int64").ne(
        labels["success_500_snap_adjusted"].astype("Int64")
    )
    return labels, selected


def make_summary(labels: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for season, group in labels.groupby("draft_season", sort=True):
        old = group["success_500_snap_adjusted"]
        new = group[LABEL]
        rows.append(
            {
                "draft_season": int(season),
                "players": len(group),
                "success_800_observed": int(new.sum()),
                "not_yet_success_through_2025": int((1 - new).sum()),
                "success_rate_observed": float(new.mean()),
                "old_success_new_not_yet": int((old.eq(1) & new.eq(0)).sum()),
                "old_failure_new_success": int((old.eq(0) & new.eq(1)).sum()),
                "label_changed": int(new.ne(old).sum()),
                "last_nfl_yard_season_max": int(group["last_nfl_yard_season"].max()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(BASE_PATH)
    all_base = pd.read_csv(INPUT_DIR / "v2_snap_labels_all.csv")
    seasons = pd.read_csv(SEASONS_PATH)
    if len(base) != EXPECTED_PLAYERS or len(all_base) != 609:
        raise ValueError("输入人数与 2.0 定稿快照不一致")
    labels, selected = summarize_labels(base, seasons)
    all_labels, all_selected = summarize_labels(all_base, seasons)
    if len(labels) != EXPECTED_PLAYERS or not set(labels[LABEL].unique()).issubset({0, 1}):
        raise AssertionError("新标签人数或取值异常")
    if labels[LABEL].isna().any():
        raise AssertionError("新标签存在缺失")
    summary = make_summary(labels)
    changes = labels.loc[labels["label_changed_vs_snap_500"]].copy()

    labels.to_csv(OUTPUT_DIR / "career_800_model_sample.csv", index=False)
    selected.to_csv(OUTPUT_DIR / "career_800_player_seasons.csv", index=False)
    all_labels.to_csv(OUTPUT_DIR / "career_800_labels_all.csv", index=False)
    all_selected.to_csv(OUTPUT_DIR / "career_800_player_seasons_all.csv", index=False)
    changes.to_csv(OUTPUT_DIR / "career_800_label_changes.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "career_800_summary_by_draft.csv", index=False)
    pd.DataFrame(
        [
            ("rule", "any NFL season receiving yards strictly greater than 800"),
            ("threshold", ">800; exactly 800 is not success"),
            ("observation_window", "all available NFL seasons through 2025, not limited to first three"),
            ("zero_meaning", "no >800 season observed through 2025; active careers are not final failures"),
            ("snap_deferral", "not applied; new rule is career-ever single-season yardage"),
            ("college_features_used_for_label", "no"),
            ("old_labels_overwritten", "no"),
            ("all_label_players", len(all_labels)),
            ("all_label_successes_observed", int(all_labels[LABEL].sum())),
            ("controlled_model_sample_players", len(labels)),
            ("controlled_model_sample_successes_observed", int(labels[LABEL].sum())),
            ("controlled_sample_label_changes_vs_snap_500", int(labels["label_changed_vs_snap_500"].sum())),
        ],
        columns=["rule", "value"],
    ).to_csv(OUTPUT_DIR / "career_800_protocol.csv", index=False)

    print("生涯单季超过 800 码新标签已生成；旧标签未覆盖")
    print(f"完整标签：{len(all_labels)} 人；观察到成功：{all_labels[LABEL].sum()} 人")
    print(f"受控建模样本：{len(labels)} 人；观察到成功：{labels[LABEL].sum()}；截至 2025 尚未成功：{(1-labels[LABEL]).sum()}")
    print(f"相对旧标签变化：{labels['label_changed_vs_snap_500'].sum()} 人")
    print("\n分届汇总：")
    print(summary.to_string(index=False))
    print(f"\n输出目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
