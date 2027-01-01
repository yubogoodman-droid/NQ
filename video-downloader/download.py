#!/usr/bin/env python3
"""Command-line video downloader.

Usage:
  python download.py "https://example.com/video.mp4"
  python download.py --info "https://example.com/watch?v=..."
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from downloader import DOWNLOAD_DIR, DownloadError, download, format_bytes, format_duration, probe


def _print_progress(data: dict) -> None:
    percent = data.get("percent")
    status = data.get("status")
    if status == "finished":
        print("\n完成")
        return
    if percent is None:
        print(f"\r{data.get('message') or '下載中…'}", end="", flush=True)
        return
    downloaded = data.get("downloaded")
    total = data.get("total")
    extra = ""
    if downloaded and total:
        extra = f"  {format_bytes(downloaded)} / {format_bytes(total)}"
    print(f"\r下載中 {percent:5.1f}%{extra}   ", end="", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="給網址，下載影片到 downloads 資料夾")
    parser.add_argument("url", help="影片網址")
    parser.add_argument("-o", "--output", default=str(DOWNLOAD_DIR), help="輸出資料夾")
    parser.add_argument("--info", action="store_true", help="只顯示影片資訊，不下載")
    args = parser.parse_args()

    try:
        info = probe(args.url)
        print(f"標題：{info.get('title')}")
        print(f"來源：{info.get('source')}")
        print(f"長度：{format_duration(info.get('duration'))}")
        print(f"大小：{format_bytes(info.get('filesize'))}")
        if args.info:
            return 0
        print(f"存到：{Path(args.output).resolve()}")
        path = download(args.url, Path(args.output), _print_progress)
        print(f"檔案：{path}")
        return 0
    except DownloadError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已取消", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
