"""下载并校验 nflverse 常规赛球员赛季数据，供选秀前 QB 特征使用。"""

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
RAW_DIR = SCRIPT_DIR / "data" / "raw" / "nflverse" / "stats_player_reg"
RELEASE_URL = "https://api.github.com/repos/nflverse/nflverse-data/releases/tags/stats_player"
USER_AGENT = "career-800-qb-context-research/1.0"


def request_bytes(session: requests.Session, url: str, *, octet_stream: bool = False) -> bytes:
    headers = {"Accept": "application/octet-stream"} if octet_stream else {}
    last_error = None
    for attempt in range(1, 4):
        try:
            response = session.get(url, headers=headers, timeout=(15, 45))
            response.raise_for_status()
            return response.content
        except (requests.RequestException, OSError) as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError(f"下载失败：{url}；{last_error}")


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=2012)
    parser.add_argument("--end", type=int, default=2025)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "X-GitHub-Api-Version": "2022-11-28"})

    metadata_path = SCRIPT_DIR / "data" / "stats_player_release_metadata.json"
    if metadata_path.exists() and not args.refresh:
        release_content = metadata_path.read_bytes()
    else:
        release_content = request_bytes(session, RELEASE_URL)
        metadata_path.write_bytes(release_content)
    release = json.loads(release_content.decode("utf-8"))
    assets = {
        asset["name"]: asset
        for asset in release["assets"]
        if asset["name"].endswith(".csv") and not asset["name"].endswith(".csv.gz")
    }
    gzip_assets = {
        asset["name"]: asset
        for asset in release["assets"]
        if asset["name"].endswith(".csv.gz")
    }
    manifest_rows = []
    for season in range(args.start, args.end + 1):
        name = f"stats_player_reg_{season}.csv"
        if name not in assets:
            raise RuntimeError(f"官方发布清单缺少 {name}")
        asset = assets[name]
        gzip_asset = gzip_assets.get(f"{name}.gz")
        if gzip_asset is None:
            raise RuntimeError(f"官方发布清单缺少 {name}.gz")
        destination = RAW_DIR / name
        temporary = destination.with_suffix(".csv.tmp")
        expected_digest = asset.get("digest", "").removeprefix("sha256:")
        cache = destination if destination.exists() else temporary if temporary.exists() else None
        source_asset = asset
        if cache is not None and not args.refresh:
            content = cache.read_bytes()
            if len(content) == asset["size"] and sha256(content) == expected_digest:
                status = "reused_verified"
            else:
                cache = None
        if cache is None:
            source_asset = gzip_asset
            print(f"下载：{gzip_asset['browser_download_url']}", flush=True)
            compressed = request_bytes(session, gzip_asset["browser_download_url"])
            gzip_digest = gzip_asset.get("digest", "").removeprefix("sha256:")
            if len(compressed) != gzip_asset["size"] or sha256(compressed) != gzip_digest:
                raise RuntimeError(f"{name}.gz 字节数或 SHA-256 校验失败")
            content = gzip.decompress(compressed)
            status = "redownloaded_invalid_cache" if destination.exists() or temporary.exists() else "downloaded_gzip"
        if len(content) != asset["size"]:
            raise RuntimeError(f"{name} 字节数不符：{len(content)} != {asset['size']}")
        if sha256(content) != expected_digest:
            raise RuntimeError(f"{name} SHA-256 校验失败")
        temporary.write_bytes(content)
        frame = pd.read_csv(temporary)
        required = {
            "season", "player_id", "player_display_name", "position", "recent_team",
            "attempts", "passing_epa", "sacks_suffered",
        }
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise RuntimeError(f"{name} 缺少字段：{missing}；实际字段：{list(frame.columns)}")
        frame = frame.rename(columns={"recent_team": "team"})
        if frame.empty or not frame["season"].eq(season).all():
            raise RuntimeError(f"{name} 赛季字段异常")
        if frame["player_id"].isna().any() or frame.duplicated(["season", "player_id"]).any():
            raise RuntimeError(f"{name} 球员赛季键不唯一")
        if frame["team"].isna().any() or frame["position"].isna().any():
            raise RuntimeError(f"{name} 球队或位置缺失")
        for column in ["attempts", "passing_epa", "sacks_suffered"]:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        if frame["attempts"].lt(0).any() or frame["sacks_suffered"].lt(0).any():
            raise RuntimeError(f"{name} 传球或被擒杀次数为负")
        temporary.replace(destination)
        qb = frame.loc[frame["position"].eq("QB") & frame["attempts"].gt(0)]
        manifest_rows.append(
            {
                "season": season,
                "file": name,
                "status": status,
                "bytes": len(content),
                "sha256": expected_digest,
                "asset_url": source_asset["url"],
                "browser_download_url": source_asset["browser_download_url"],
                "rows": len(frame),
                "qb_rows_with_attempts": len(qb),
                "teams_with_qb_attempts": int(qb["team"].nunique()),
                "qb_attempts": int(qb["attempts"].sum()),
                "qb_with_epa": int(qb["passing_epa"].notna().sum()),
            }
        )
        print(f"已保存并校验：{destination.relative_to(SCRIPT_DIR)}（{len(content) / 1e6:.2f} MB；{status}）", flush=True)
    manifest = pd.DataFrame(manifest_rows)
    if manifest["teams_with_qb_attempts"].lt(32).any() or manifest["qb_with_epa"].lt(manifest["qb_rows_with_attempts"]).any():
        raise RuntimeError("部分赛季 QB 球队覆盖或 EPA 不完整")
    manifest.to_csv(SCRIPT_DIR / "data" / "download_manifest.csv", index=False)
    print("\n逐年覆盖：")
    print(manifest[["season", "qb_rows_with_attempts", "teams_with_qb_attempts", "qb_attempts", "qb_with_epa"]].to_string(index=False))


if __name__ == "__main__":
    main()
