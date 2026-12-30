"""下载 2004—2022 年 CFBD 官方扩展 SRS 学校强度评级。

运行方式：在 PyCharm 中右键本文件，选择 Run 'download_college_strength'。
运行前：在环境变量 CFBD_API_KEY 中配置与原大学数据相同的免费 API 密钥。
已有 JSON 和 CSV 默认跳过；确需重新下载时使用命令行参数 --refresh。

输出：data/raw/cfbd/team_season_srs/cfbd_srs_expanded_2004.json/.csv 至 2022
      2020 年例外使用 cfbd_srs_standard_2020.json/.csv（仅 FBS）
      data/metadata/college_strength_download_manifest.csv

官方接口：https://api.collegefootballdata.com/ratings/srs/expanded?year={赛季}
扩展 SRS 包含 FBS 和 FCS；classification 是学校级别，division 是联盟内部分区。
官方数据可用性说明 2020 年没有扩展 SRS，因此该年改用标准 SRS，只覆盖 FBS。
本脚本只新增独立原始文件，不修改原大学接球数据或其他下载清单。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import requests

from download_data import build_session, make_csv_record

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "cfbd" / "team_season_srs"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
EXPANDED_API_URL = "https://api.collegefootballdata.com/ratings/srs/expanded"
STANDARD_API_URL = "https://api.collegefootballdata.com/ratings/srs"
FIRST_COLLEGE_SEASON = 2004
LAST_COLLEGE_SEASON = 2022
EXPANDED_UNAVAILABLE_SEASONS = {2020}
REQUIRED_COLUMNS = {
    "year",
    "team",
    "classification",
    "conference",
    "division",
    "ranking",
    "rating",
}


def source_settings(season: int) -> tuple[str, str, str, str]:
    """返回清单数据名、接口、文件名前缀和日志名称。"""
    if season in EXPANDED_UNAVAILABLE_SEASONS:
        return (
            "cfbd_team_season_standard_fbs_srs",
            STANDARD_API_URL,
            "cfbd_srs_standard",
            "标准 SRS（仅 FBS；官方无扩展 SRS）",
        )
    return (
        "cfbd_team_season_expanded_srs",
        EXPANDED_API_URL,
        "cfbd_srs_expanded",
        "扩展 SRS",
    )


def present_values(series: pd.Series) -> pd.Series:
    """返回非空且非纯空白值，不改变原始字段类型。"""
    text = series.astype("string").str.strip()
    present = (series.notna() & text.ne("")).fillna(False)
    return series.loc[present]


def coalesce_complementary_duplicates(
    frame: pd.DataFrame,
    season: int,
) -> pd.DataFrame:
    """仅合并所有非空字段均一致的重复学校，用完整行补齐另一行的空值。"""
    records: list[dict] = []
    merged_rows = 0
    for _, group in frame.groupby(["year", "team"], sort=False):
        if len(group) == 1:
            records.append(group.iloc[0].to_dict())
            continue
        for column in frame.columns:
            if present_values(group[column]).nunique() > 1:
                details = group[
                    [
                        "team",
                        "classification",
                        "conference",
                        "division",
                        "ranking",
                        "rating",
                    ]
                ].to_dict("records")
                raise RuntimeError(
                    f"CFBD {season} 年 SRS 存在内容冲突的重复学校，"
                    f"不能自动取舍：{details}"
                )
        merged = {}
        for column in frame.columns:
            values = present_values(group[column])
            merged[column] = values.iloc[0] if not values.empty else group.iloc[0][column]
        records.append(merged)
        merged_rows += len(group) - 1
    result = pd.DataFrame(records, columns=frame.columns)
    result.attrs["complementary_duplicates_merged"] = merged_rows
    return result


def validate_payload(
    payload: object,
    season: int,
    default_classification: str | None = None,
) -> pd.DataFrame:
    """检查结构；仅 FBS 专用接口可按接口范围补充级别并记录依据。"""
    if not isinstance(payload, list) or not payload:
        raise RuntimeError(f"CFBD {season} 年 SRS 返回为空或格式异常")
    frame = pd.json_normalize(payload)
    if default_classification is None:
        frame["classification_source"] = "cfbd_payload"
    else:
        if "classification" not in frame.columns:
            frame["classification"] = pd.NA
        classification_text = frame["classification"].astype("string").str.strip()
        missing_classification = (
            classification_text.isna() | classification_text.eq("")
        )
        frame.loc[missing_classification, "classification"] = default_classification
        unexpected = (
            frame["classification"].astype("string").str.strip().str.lower()
            != default_classification.lower()
        )
        if unexpected.any():
            raise RuntimeError(
                f"CFBD {season} 年 FBS 专用接口混入其他级别，不能自动转换"
            )
        frame["classification_source"] = "endpoint_scope_standard_fbs"
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise RuntimeError(f"CFBD {season} 年 SRS 缺少字段：{missing}")
    if frame.empty:
        raise RuntimeError(f"CFBD {season} 年 SRS 没有学校记录")
    if not pd.to_numeric(frame["year"], errors="coerce").eq(season).all():
        raise RuntimeError(f"CFBD {season} 年 SRS 混入其他赛季")
    if frame["team"].isna().any() or frame["team"].astype(str).str.strip().eq("").any():
        raise RuntimeError(f"CFBD {season} 年 SRS 存在空学校名")
    frame["year"] = pd.to_numeric(frame["year"], errors="raise").astype(int)
    frame["rating"] = pd.to_numeric(frame["rating"], errors="raise")
    if not frame["rating"].map(pd.notna).all():
        raise RuntimeError(f"CFBD {season} 年 SRS 存在非数值评级")
    exact_duplicates = int(frame.duplicated().sum())
    if exact_duplicates:
        frame = frame.drop_duplicates().reset_index(drop=True)
    frame = coalesce_complementary_duplicates(frame, season)
    frame.attrs["exact_duplicates_removed"] = exact_duplicates
    return frame


def read_existing(json_path: Path, csv_path: Path, season: int) -> pd.DataFrame:
    """读取已有文件并重新验证，损坏文件不会被静默跳过。"""
    with json_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    validated = validate_payload(
        payload,
        season,
        "fbs" if season in EXPANDED_UNAVAILABLE_SEASONS else None,
    )
    from_csv = pd.read_csv(csv_path, low_memory=False)
    if len(from_csv) != len(validated):
        raise RuntimeError(f"{csv_path.name} 与 JSON 行数不一致")
    return from_csv


def fetch_season(
    session: requests.Session,
    api_key: str,
    season: int,
    refresh: bool,
) -> tuple[pd.DataFrame, str, str, str]:
    """下载一个赛季，原子保存 JSON 和 CSV；失败时清理半成品并重试。"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    record_kind, api_url, file_stem, source_label = source_settings(season)
    json_path = RAW_DIR / f"{file_stem}_{season}.json"
    csv_path = RAW_DIR / f"{file_stem}_{season}.csv"
    source_url = f"{api_url}?{urlencode({'year': season})}"

    if json_path.exists() and csv_path.exists() and not refresh:
        try:
            frame = read_existing(json_path, csv_path, season)
            print(f"跳过（已存在并校验）：{csv_path.relative_to(PROJECT_ROOT)}")
            return frame, "already_exists", source_url, record_kind
        except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"已有 {season} 年 SRS 文件未通过校验：{error}。"
                "请使用 --refresh 重新下载，不要手工删改原始文件。"
            ) from error

    json_part = json_path.with_suffix(".json.part")
    csv_part = csv_path.with_suffix(".csv.part")
    for attempt in range(1, 4):
        try:
            print(
                f"下载 CFBD {season} 年{source_label}（第 {attempt} 次尝试）",
                flush=True,
            )
            response = session.get(
                api_url,
                params={"year": season},
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=(20, 60),
            )
            response.raise_for_status()
            payload = response.json()
            frame = validate_payload(
                payload,
                season,
                "fbs" if season in EXPANDED_UNAVAILABLE_SEASONS else None,
            )
            with json_part.open("w", encoding="utf-8") as file:
                json.dump(payload, file, ensure_ascii=False, indent=2)
                file.write("\n")
            frame.to_csv(csv_part, index=False)
            json_part.replace(json_path)
            csv_part.replace(csv_path)
            classifications = frame["classification"].value_counts().to_dict()
            classification_text = frame["classification"].astype("string").str.strip()
            missing_classifications = int(
                (classification_text.isna() | classification_text.eq("")).sum()
            )
            notes = []
            if missing_classifications:
                notes.append(f"空级别 {missing_classifications} 所，已保留缺失")
            exact_duplicates = frame.attrs.get("exact_duplicates_removed", 0)
            if exact_duplicates:
                notes.append(f"完全重复行已去重 {exact_duplicates} 行")
            complementary = frame.attrs.get("complementary_duplicates_merged", 0)
            if complementary:
                notes.append(f"互补重复行已合并 {complementary} 行")
            note_text = f"；{'；'.join(notes)}" if notes else ""
            print(
                f"已保存并校验：{csv_path.relative_to(PROJECT_ROOT)}"
                f"（{len(frame)} 所学校；级别分布 {classifications}{note_text}）",
                flush=True,
            )
            return frame, "downloaded", source_url, record_kind
        except (requests.RequestException, OSError, RuntimeError, ValueError) as error:
            json_part.unlink(missing_ok=True)
            csv_part.unlink(missing_ok=True)
            if attempt == 3 or isinstance(error, RuntimeError):
                raise
            wait_seconds = 2**attempt
            print(f"下载或校验中断：{error}\n{wait_seconds} 秒后重试。", flush=True)
            time.sleep(wait_seconds)

    raise RuntimeError(f"无法下载 CFBD {season} 年 SRS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="重新下载并覆盖已有 SRS 文件；默认跳过完整且通过校验的文件",
    )
    args = parser.parse_args()

    api_key = os.environ.get("CFBD_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "未读取到 CFBD_API_KEY。请在 PyCharm 运行配置的环境变量中设置，"
            "不要把密钥写进脚本或 CSV。"
        )

    records: list[dict] = []
    with build_session() as session:
        for season in range(FIRST_COLLEGE_SEASON, LAST_COLLEGE_SEASON + 1):
            _, status, source_url, record_kind = fetch_season(
                session, api_key, season, args.refresh
            )
            file_stem = source_settings(season)[2]
            csv_path = RAW_DIR / f"{file_stem}_{season}.csv"
            records.append(
                make_csv_record(
                    record_kind,
                    season,
                    csv_path,
                    source_url,
                    status,
                )
            )
            time.sleep(0.25)

    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = METADATA_DIR / "college_strength_download_manifest.csv"
    pd.DataFrame(records).to_csv(manifest_path, index=False)
    print("\n学校强度数据下载完成")
    print(f"赛季范围：{FIRST_COLLEGE_SEASON}—{LAST_COLLEGE_SEASON}")
    print(f"文件数量：{len(records)} 个 JSON＋{len(records)} 个 CSV")
    print(f"保存目录：{RAW_DIR.relative_to(PROJECT_ROOT)}")
    print(f"独立下载清单：{manifest_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
