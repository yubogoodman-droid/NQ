#!/usr/bin/env python3
"""下載每月股票池與 Yahoo 1h K 線到 cache/。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data import CACHE, build_monthly_universes, download_bars

ROOT = Path(__file__).resolve().parent


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2025-01-01")
    p.add_argument("--end", default="2026-12-18")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    universes = build_monthly_universes(args.start, args.end)
    symbols = ["^TWII"]
    for uni in universes:
        symbols.extend(row["symbol"] for row in uni["rows"])
    symbols = list(dict.fromkeys(symbols))
    meta = {
        "start": args.start,
        "end": args.end,
        "months": [
            {
                "asof": u["asof"],
                "n": u["n"],
                "cutoff_amount": u["cutoff_amount"],
                "first": u["rows"][0]["code"] if u["rows"] else None,
                "last": u["rows"][-1]["code"] if u["rows"] else None,
            }
            for u in universes
        ],
        "unique_symbols": len(symbols) - 1,
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "universe_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"unique symbols={meta['unique_symbols']}", flush=True)
    stats = download_bars(symbols, workers=args.workers)
    print("download", stats, flush=True)
    (CACHE / "download_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0 if stats["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
