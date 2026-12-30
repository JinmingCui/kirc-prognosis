"""下载并校验对应年份的 nflverse roster，修复统计表当前位置回溯问题。"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import requests

SCRIPT_DIR = Path(__file__).resolve().parent
RAW_DIR = SCRIPT_DIR / "data" / "raw" / "nflverse" / "rosters"
RELEASE_URL = "https://api.github.com/repos/nflverse/nflverse-data/releases/tags/rosters"


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def get(session: requests.Session, url: str) -> bytes:
    last_error = None
    for attempt in range(3):
        try:
            response = session.get(url, timeout=(15, 45))
            response.raise_for_status()
            return response.content
        except requests.RequestException as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"下载失败：{url}；{last_error}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=2012)
    parser.add_argument("--end", type=int, default=2025)
    args = parser.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "career-800-wr-role-research/1.0", "X-GitHub-Api-Version": "2022-11-28"})
    metadata_path = SCRIPT_DIR / "data" / "rosters_release_metadata.json"
    if metadata_path.exists():
        content = metadata_path.read_bytes()
    else:
        content = get(session, RELEASE_URL)
        metadata_path.write_bytes(content)
    release = json.loads(content.decode("utf-8"))
    assets = {asset["name"]: asset for asset in release["assets"] if asset["name"].endswith(".csv.gz")}
    rows = []
    for season in range(args.start, args.end + 1):
        name = f"roster_{season}.csv.gz"
        if name not in assets:
            raise RuntimeError(f"官方 roster 发布缺少 {name}")
        asset = assets[name]
        destination = RAW_DIR / f"roster_{season}.csv"
        archive = RAW_DIR / name
        if destination.exists():
            frame = pd.read_csv(destination)
            status = "reused"
        else:
            if archive.exists():
                compressed = archive.read_bytes()
            else:
                print(f"下载：{asset['browser_download_url']}", flush=True)
                compressed = get(session, asset["browser_download_url"])
            expected = asset.get("digest", "").removeprefix("sha256:")
            if len(compressed) != asset["size"] or digest(compressed) != expected:
                raise RuntimeError(f"{name} 大小或 SHA-256 校验失败")
            content = gzip.decompress(compressed)
            temporary = destination.with_suffix(".csv.tmp")
            temporary.write_bytes(content)
            frame = pd.read_csv(temporary)
            temporary.replace(destination)
            status = "downloaded_gzip"
        required = {"season", "team", "position", "gsis_id", "full_name"}
        missing = required.difference(frame.columns)
        if missing:
            raise RuntimeError(f"roster {season} 缺少字段：{sorted(missing)}")
        if not frame["season"].eq(season).all() or frame["gsis_id"].isna().all():
            raise RuntimeError(f"roster {season} 内容异常")
        wr = frame.loc[frame["position"].eq("WR") & frame["gsis_id"].notna()]
        rows.append({"season": season, "rows": len(frame), "wr_rows": len(wr), "unique_wr_players": wr["gsis_id"].nunique(), "status": status})
        print(f"已校验：{destination.name}（{len(frame)} 行；WR {len(wr)} 行）", flush=True)
    manifest = pd.DataFrame(rows)
    manifest.to_csv(SCRIPT_DIR / "data" / "roster_download_manifest.csv", index=False)
    print(manifest.to_string(index=False))


if __name__ == "__main__":
    main()
