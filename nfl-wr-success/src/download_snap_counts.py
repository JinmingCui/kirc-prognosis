"""通过 GitHub 官方 API 下载 2013—2025 年 nflverse 档数 CSV。

运行方式：在 PyCharm 中右键本文件，选择 Run 'download_snap_counts'。
已有文件默认跳过；确需重新下载时使用命令行参数 --refresh。

输入：网络公开数据，不需要 API 密钥。
输出：data/raw/nflverse/snap_counts/snap_counts_2013.csv 至 2025.csv
      data/metadata/snap_counts_download_manifest.csv

数据来源：Pro Football Reference，经 nflverse 整理。
2012 年发布文件只有表头，没有球员记录，因此实际计算从 2013 年开始。
本脚本通过 api.github.com 的官方 Release Asset 通道下载未压缩 CSV，避开
当前网络无法连接的 github.com 网页入口，并核对发布清单中的字节数和 SHA-256。
只新增档数原始文件，不修改原有下载清单和其他原始数据。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

from download_data import build_session, make_csv_record, sha256sum

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "nflverse" / "snap_counts"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
RELEASE_API = "https://api.github.com/repos/nflverse/nflverse-data/releases/tags/snap_counts"
FIRST_SNAP_SEASON = 2013
LAST_COMPLETE_SEASON = 2025
REQUIRED_COLUMNS = {
    "game_id",
    "season",
    "game_type",
    "player",
    "pfr_player_id",
    "position",
    "team",
    "offense_snaps",
}


def fetch_release_assets(session: requests.Session) -> dict[str, dict]:
    """读取官方发布清单，以文件名为键返回资源地址和完整性摘要。"""
    for attempt in range(1, 4):
        try:
            print(f"读取官方发布清单（第 {attempt} 次尝试）：{RELEASE_API}")
            response = session.get(RELEASE_API, timeout=(30, 90))
            response.raise_for_status()
            payload = response.json()
            assets = payload.get("assets")
            if not isinstance(assets, list) or not assets:
                raise RuntimeError("官方发布清单为空或格式异常")
            return {asset["name"]: asset for asset in assets}
        except (requests.RequestException, RuntimeError, ValueError) as error:
            if attempt == 3:
                raise
            wait_seconds = 2**attempt
            print(f"清单读取中断：{error}\n{wait_seconds} 秒后重试。")
            time.sleep(wait_seconds)
    raise RuntimeError("无法读取官方发布清单")


def download_plain_csv(
    session: requests.Session,
    asset: dict,
    destination: Path,
    refresh: bool,
) -> str:
    """经官方 Asset API 下载，并核对大小、SHA-256、表头和赛季内容。"""
    if destination.exists() and destination.stat().st_size > 0 and not refresh:
        print(f"跳过（已存在）：{destination.relative_to(PROJECT_ROOT)}")
        return "already_exists"

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".part")
    api_url = asset["url"]
    expected_bytes = int(asset["size"])
    expected_digest = asset.get("digest") or ""
    for attempt in range(1, 4):
        try:
            print(f"下载（第 {attempt} 次尝试）：{api_url}", flush=True)
            with session.get(
                api_url,
                headers={"Accept": "application/octet-stream"},
                stream=True,
                timeout=(20, 45),
            ) as response:
                response.raise_for_status()
                written = 0
                next_progress = 1024 * 1024
                with temporary_path.open("wb") as file:
                    for chunk in response.iter_content(chunk_size=256 * 1024):
                        if chunk:
                            file.write(chunk)
                            written += len(chunk)
                            if written >= next_progress:
                                print(
                                    f"  已接收 {written / (1024 * 1024):.2f}／"
                                    f"{expected_bytes / (1024 * 1024):.2f} MB",
                                    flush=True,
                                )
                                next_progress += 1024 * 1024

            if written != expected_bytes:
                raise RuntimeError(
                    f"文件大小不符：官方清单为 {expected_bytes}，实际为 {written}"
                )
            if expected_digest.startswith("sha256:"):
                actual_digest = sha256sum(temporary_path)
                if actual_digest != expected_digest.removeprefix("sha256:"):
                    raise RuntimeError("SHA-256 不符，文件可能损坏或内容已变化")

            header = pd.read_csv(temporary_path, nrows=0)
            missing = sorted(REQUIRED_COLUMNS - set(header.columns))
            if missing:
                raise RuntimeError(f"下载文件表头缺字段：{missing}")
            checked = pd.read_csv(temporary_path, usecols=["season", "game_type"])
            expected_season = int(destination.stem.rsplit("_", 1)[1])
            if checked.empty:
                raise RuntimeError("下载文件只有表头，没有球员记录")
            if not checked["season"].eq(expected_season).all():
                raise RuntimeError("下载文件混入其他赛季")
            if not checked["game_type"].eq("REG").any():
                raise RuntimeError("下载文件没有任何常规赛记录")
            # 官方赛季文件可同时包含常规赛和季后赛；后续计算会只保留 REG。

            temporary_path.replace(destination)
            size_mb = destination.stat().st_size / (1024 * 1024)
            print(
                f"已保存并校验：{destination.relative_to(PROJECT_ROOT)}"
                f"（{size_mb:.2f} MB）"
            )
            return "downloaded"
        except (requests.RequestException, OSError, RuntimeError, ValueError, EOFError) as error:
            temporary_path.unlink(missing_ok=True)
            if attempt == 3:
                raise
            wait_seconds = 2**attempt
            print(f"下载或校验中断：{error}\n{wait_seconds} 秒后重试。")
            time.sleep(wait_seconds)

    raise RuntimeError(f"无法下载：{api_url}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="重新下载并覆盖已有档数文件；默认跳过已有文件",
    )
    args = parser.parse_args()

    records: list[dict] = []
    with build_session() as session:
        assets = fetch_release_assets(session)
        for season in range(FIRST_SNAP_SEASON, LAST_COMPLETE_SEASON + 1):
            filename = f"snap_counts_{season}.csv"
            if filename not in assets:
                raise RuntimeError(f"官方发布清单缺少 {filename}")
            destination = RAW_DIR / filename
            asset = assets[filename]
            status = download_plain_csv(session, asset, destination, args.refresh)
            records.append(
                make_csv_record(
                    "nflverse_snap_counts",
                    season,
                    destination,
                    asset["browser_download_url"],
                    status,
                )
            )

    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = METADATA_DIR / "snap_counts_download_manifest.csv"
    pd.DataFrame(records).to_csv(manifest_path, index=False)

    print("\n档数数据下载完成")
    print(f"赛季范围：{FIRST_SNAP_SEASON}—{LAST_COMPLETE_SEASON}")
    print(f"文件数量：{len(records)}")
    print(f"保存目录：{RAW_DIR.relative_to(PROJECT_ROOT)}")
    print(f"独立下载清单：{manifest_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
