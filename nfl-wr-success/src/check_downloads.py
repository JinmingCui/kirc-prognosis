"""检查原始数据是否完整，并生成简明的验证摘要。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NFL_DIR = PROJECT_ROOT / "data" / "raw" / "nflverse"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"


def require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{label} 缺少关键字段：{missing}")


def main() -> None:
    combine_path = NFL_DIR / "combine" / "combine.csv"
    draft_path = NFL_DIR / "draft_picks" / "draft_picks.csv"
    combine = pd.read_csv(combine_path, low_memory=False)
    draft = pd.read_csv(draft_path, low_memory=False)

    require_columns(
        combine,
        {
            "season",
            "pos",
            "pfr_id",
            "cfb_id",
            "player_name",
            "ht",
            "wt",
            "forty",
            "vertical",
        },
        "Combine 数据",
    )
    require_columns(
        draft,
        {
            "season",
            "round",
            "pick",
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

    expected_years = list(range(2005, 2026))
    season_summaries = []
    total_rows = 0
    total_wr_rows = 0

    for year in expected_years:
        path = NFL_DIR / "player_stats_reg" / f"stats_player_reg_{year}.csv"
        frame = pd.read_csv(path, low_memory=False)
        require_columns(
            frame,
            {
                "player_id",
                "player_display_name",
                "position",
                "season",
                "receptions",
                "receiving_yards",
            },
            f"NFL {year} 赛季数据",
        )
        if frame.empty:
            raise ValueError(f"NFL {year} 赛季数据为空")
        observed_years = set(frame["season"].dropna().astype(int).unique())
        if observed_years != {year}:
            raise ValueError(
                f"{path.name} 的年份异常：预期 {year}，实际 {observed_years}"
            )

        wr_rows = int(frame["position"].eq("WR").sum())
        total_rows += len(frame)
        total_wr_rows += wr_rows
        season_summaries.append(
            {
                "season": year,
                "rows": len(frame),
                "wr_rows": wr_rows,
                "columns": len(frame.columns),
            }
        )

    manifest_path = METADATA_DIR / "download_manifest.csv"
    manifest = pd.read_csv(manifest_path)
    expected_manifest_rows = 2 + len(expected_years)
    if len(manifest) != expected_manifest_rows:
        raise ValueError(
            f"下载清单应有 {expected_manifest_rows} 行，实际为 {len(manifest)} 行"
        )

    summary = {
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
        "csv_files_checked": expected_manifest_rows,
        "combine": {
            "rows": len(combine),
            "columns": len(combine.columns),
            "first_season": int(combine["season"].min()),
            "last_season": int(combine["season"].max()),
            "wr_rows": int(combine["pos"].eq("WR").sum()),
        },
        "draft_picks": {
            "rows": len(draft),
            "columns": len(draft.columns),
            "first_season": int(draft["season"].min()),
            "last_season": int(draft["season"].max()),
            "wr_rows_2005_2023": int(
                (
                    draft["season"].between(2005, 2023)
                    & draft["position"].eq("WR")
                ).sum()
            ),
        },
        "nfl_regular_season_stats": {
            "first_season": expected_years[0],
            "last_season": expected_years[-1],
            "total_rows": total_rows,
            "total_wr_rows": total_wr_rows,
            "by_season": season_summaries,
        },
    }

    output_path = METADATA_DIR / "validation_summary.json"
    output_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("验证通过")
    print(f"Combine：{len(combine):,} 行，{summary['combine']['wr_rows']:,} 行 WR")
    print(f"选秀：{len(draft):,} 行")
    print(
        f"NFL 2005—2025 常规赛：{total_rows:,} 行，"
        f"其中 WR {total_wr_rows:,} 行"
    )
    print(f"验证摘要：{output_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
