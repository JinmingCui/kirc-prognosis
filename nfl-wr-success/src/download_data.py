"""下载 NFL 外接手新秀预测项目所需的原始数据。

直接在 PyCharm 中运行本文件即可。已有文件默认跳过；使用 --refresh 可重新下载。
大学球员数据需要免费的 CFBD API 密钥，并通过环境变量 CFBD_API_KEY 提供。
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

NFLVERSE_BASE = (
    "https://github.com/nflverse/nflverse-data/releases/download"
)
CFBD_API_BASE = "https://api.collegefootballdata.com"

FIRST_DRAFT_YEAR = 2005
LAST_DRAFT_YEAR = 2023
FIRST_COLLEGE_YEAR = 2004


def build_session() -> requests.Session:
    """创建带有限重试和退避的 HTTP 会话。"""
    session = requests.Session()
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        status=3,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers.update(
        {"User-Agent": "nfl-wr-success-research/1.0 (academic project)"}
    )
    return session


def sha256sum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_csv(
    session: requests.Session,
    url: str,
    destination: Path,
    refresh: bool,
) -> str:
    """下载 gzip 压缩的 CSV，解压后原子写入；失败时整文件重试。"""
    if destination.exists() and destination.stat().st_size > 0 and not refresh:
        print(f"跳过（已存在）：{destination.relative_to(PROJECT_ROOT)}")
        return "already_exists"

    destination.parent.mkdir(parents=True, exist_ok=True)
    gzip_path = destination.with_suffix(destination.suffix + ".gz.part")
    temporary_path = destination.with_suffix(destination.suffix + ".part")

    for attempt in range(1, 4):
        try:
            print(f"下载（第 {attempt} 次尝试）：{url}")
            with session.get(url, stream=True, timeout=(20, 90)) as response:
                response.raise_for_status()
                with gzip_path.open("wb") as file:
                    for chunk in response.iter_content(chunk_size=256 * 1024):
                        if chunk:
                            file.write(chunk)

            if gzip_path.stat().st_size == 0:
                raise RuntimeError(f"下载结果为空：{url}")

            with gzip.open(gzip_path, "rb") as source, temporary_path.open(
                "wb"
            ) as target:
                shutil.copyfileobj(source, target)

            if temporary_path.stat().st_size == 0:
                raise RuntimeError(f"解压结果为空：{url}")

            temporary_path.replace(destination)
            gzip_path.unlink(missing_ok=True)
            size_mb = destination.stat().st_size / (1024 * 1024)
            print(
                f"已保存：{destination.relative_to(PROJECT_ROOT)}"
                f"（{size_mb:.2f} MB）"
            )
            return "downloaded"
        except (requests.RequestException, OSError, RuntimeError, EOFError) as error:
            # 网络中断还可能表现为 gzip 文件缺少结束标记（EOFError）。
            # 与传输异常一样清除半成品并重试，绝不能把截断文件当成完整数据。
            gzip_path.unlink(missing_ok=True)
            temporary_path.unlink(missing_ok=True)
            if attempt == 3:
                raise
            wait_seconds = 2**attempt
            print(f"传输中断：{error}\n{wait_seconds} 秒后重试。")
            time.sleep(wait_seconds)

    raise RuntimeError(f"无法下载：{url}")


def make_csv_record(
    dataset: str,
    season: int | None,
    path: Path,
    source_url: str,
    status: str,
) -> dict:
    """读取 CSV 并生成可核查的下载清单记录。"""
    frame = pd.read_csv(path, low_memory=False)
    return {
        "dataset": dataset,
        "season": season,
        "status": status,
        "rows": len(frame),
        "columns": len(frame.columns),
        "bytes": path.stat().st_size,
        "sha256": sha256sum(path),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "relative_path": path.relative_to(PROJECT_ROOT).as_posix(),
        "source_url": source_url,
    }


def download_nfl_data(refresh: bool) -> list[dict]:
    """并行下载 Combine、选秀及 2005—2025 NFL 常规赛球员数据。"""
    nfl_dir = RAW_DATA_DIR / "nflverse"
    specifications = [
        (
            "combine",
            None,
            f"{NFLVERSE_BASE}/combine/combine.csv.gz",
            nfl_dir / "combine" / "combine.csv",
        ),
        (
            "draft_picks",
            None,
            f"{NFLVERSE_BASE}/draft_picks/draft_picks.csv.gz",
            nfl_dir / "draft_picks" / "draft_picks.csv",
        ),
    ]

    # 2005—2023 届球员的前三个 NFL 赛季，最晚为 2025 赛季。
    for season in range(FIRST_DRAFT_YEAR, LAST_DRAFT_YEAR + 3):
        filename = f"stats_player_reg_{season}.csv"
        specifications.append(
            (
                "nfl_player_stats_reg",
                season,
                f"{NFLVERSE_BASE}/stats_player/{filename}.gz",
                nfl_dir / "player_stats_reg" / filename,
            )
        )

    def fetch(specification: tuple) -> dict:
        dataset, season, url, path = specification
        # 每个工作线程使用独立会话，避免共享 Session 的线程安全问题。
        with build_session() as thread_session:
            status = download_csv(thread_session, url, path, refresh)
        return make_csv_record(dataset, season, path, url, status)

    records: list[dict] = []
    errors: list[Exception] = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(fetch, item) for item in specifications]
        for future in as_completed(futures):
            try:
                records.append(future.result())
            except Exception as error:  # 汇总失败文件，同时让其他下载完成。
                errors.append(error)
                print(f"文件下载失败：{error}")

    if errors:
        raise RuntimeError(f"共有 {len(errors)} 个文件下载失败") from errors[0]
    return records


def download_college_data(session: requests.Session, refresh: bool) -> list[dict]:
    """有 CFBD_API_KEY 时，下载 2004—2022 年大学球员接球赛季数据。"""
    api_key = os.getenv("CFBD_API_KEY")
    if not api_key:
        print(
            "\n大学球员赛季数据暂未下载：未检测到 CFBD_API_KEY。\n"
            "可在 collegefootballdata.com 免费申请密钥，并在 PyCharm 的\n"
            "Run/Debug Configurations → Environment variables 中设置：\n"
            "CFBD_API_KEY=你的密钥\n"
            "设置后重新运行本文件即可；NFL 文件不会重复下载。"
        )
        return []

    records: list[dict] = []
    college_dir = RAW_DATA_DIR / "cfbd" / "player_season_receiving"
    college_dir.mkdir(parents=True, exist_ok=True)

    for season in range(FIRST_COLLEGE_YEAR, LAST_DRAFT_YEAR):
        params = {
            "year": season,
            "category": "receiving",
            "seasonType": "both",
        }
        url = f"{CFBD_API_BASE}/stats/player/season?{urlencode(params)}"
        json_path = college_dir / f"cfbd_receiving_{season}.json"
        csv_path = college_dir / f"cfbd_receiving_{season}.csv"

        if (
            not refresh
            and json_path.exists()
            and json_path.stat().st_size > 0
            and csv_path.exists()
            and csv_path.stat().st_size > 0
        ):
            print(f"跳过（已存在）：{csv_path.relative_to(PROJECT_ROOT)}")
            status = "already_exists"
        else:
            print(f"下载：CFBD {season} 年大学球员接球数据")
            response = session.get(
                f"{CFBD_API_BASE}/stats/player/season",
                params=params,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=(20, 120),
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, list) or not payload:
                raise RuntimeError(f"CFBD {season} 年返回了空数据或异常格式")

            json_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            pd.DataFrame(payload).to_csv(csv_path, index=False)
            status = "downloaded"
            time.sleep(0.25)

        records.append(
            make_csv_record(
                "cfbd_player_season_receiving",
                season,
                csv_path,
                url,
                status,
            )
        )

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="重新下载并覆盖已有原始文件",
    )
    parser.add_argument(
        "--nfl-only",
        action="store_true",
        help="只下载 NFL、Combine 和选秀数据",
    )
    args = parser.parse_args()

    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    session = build_session()

    print(f"项目目录：{PROJECT_ROOT}")
    print(f"原始数据目录：{RAW_DATA_DIR}\n")

    records = download_nfl_data(args.refresh)
    if not args.nfl_only:
        records.extend(download_college_data(session, args.refresh))

    manifest_path = METADATA_DIR / "download_manifest.csv"
    manifest = pd.DataFrame(records).sort_values(
        ["dataset", "season"], na_position="first"
    )
    manifest.to_csv(manifest_path, index=False)

    print("\n下载任务完成")
    print(f"本次清单包含 {len(records)} 个 CSV 文件。")
    print(f"文件总数据量：{manifest['rows'].sum():,} 行。")
    print(f"下载清单：{manifest_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
