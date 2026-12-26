#!/usr/bin/env python3
"""績效統計。"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def _safe_div(a: float, b: float) -> Optional[float]:
    if b == 0:
        return None
    return a / b


def summarize(df: pd.DataFrame, ret_col: str = "net") -> dict:
    if df is None or df.empty:
        return {
            "n": 0,
            "names": 0,
            "days": 0,
            "win_rate": None,
            "avg": None,
            "median": None,
            "payoff": None,
            "profit_factor": None,
            "total": 0.0,
            "mdd": 0.0,
            "worst": None,
            "best": None,
            "avg_win": None,
            "avg_loss": None,
            "gross_avg": None,
            "gross_total": 0.0,
        }
    r = df[ret_col].astype(float)
    wins = r[r > 0]
    losses = r[r <= 0]
    equity = r.cumsum()
    peak = equity.cummax()
    dd = equity - peak
    avg_win = float(wins.mean()) if len(wins) else None
    avg_loss = float(losses.mean()) if len(losses) else None
    payoff = None
    if avg_win is not None and avg_loss is not None and avg_loss != 0:
        payoff = abs(avg_win / avg_loss)
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float((-losses).sum()) if len(losses) else 0.0
    pf = _safe_div(gp, gl) if gl > 0 else (None if gp == 0 else float("inf"))
    return {
        "n": int(len(df)),
        "names": int(df["code"].nunique()) if "code" in df.columns else 0,
        "days": int(pd.to_datetime(df["signal_time"]).dt.date.nunique()) if "signal_time" in df.columns else 0,
        "win_rate": float((r > 0).mean()),
        "avg": float(r.mean()),
        "median": float(r.median()),
        "payoff": payoff,
        "profit_factor": pf,
        "total": float(r.sum()),
        "mdd": float(dd.min()) if len(dd) else 0.0,
        "worst": float(r.min()),
        "best": float(r.max()),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "gross_avg": float(df["gross"].mean()) if "gross" in df.columns else None,
        "gross_total": float(df["gross"].sum()) if "gross" in df.columns else 0.0,
        "gross_win_rate": float((df["gross"] > 0).mean()) if "gross" in df.columns else None,
    }


def concentration(df: pd.DataFrame, ret_col: str = "net") -> dict:
    if df is None or df.empty:
        return {}
    by_day = df.groupby(pd.to_datetime(df["signal_time"]).dt.date)[ret_col].sum().sort_values(ascending=False)
    by_name = df.groupby("code")[ret_col].sum().sort_values(ascending=False)
    total = float(df[ret_col].sum())
    top5_day = float(by_day.head(5).sum())
    top5_name = float(by_name.head(5).sum())
    worst5_day = float(by_day.tail(5).sum())
    return {
        "top5_day_pnl": top5_day,
        "top5_day_share": None if total == 0 else top5_day / total,
        "top5_name_pnl": top5_name,
        "top5_name_share": None if total == 0 else top5_name / total,
        "worst5_day_pnl": worst5_day,
        "best_day": str(by_day.index[0]) if len(by_day) else None,
        "best_day_pnl": float(by_day.iloc[0]) if len(by_day) else None,
        "worst_day": str(by_day.index[-1]) if len(by_day) else None,
        "worst_day_pnl": float(by_day.iloc[-1]) if len(by_day) else None,
        "top_days": [
            {"date": str(i), "pnl": float(v), "n": int((pd.to_datetime(df["signal_time"]).dt.date == i).sum())}
            for i, v in by_day.head(8).items()
        ],
        "worst_days": [
            {"date": str(i), "pnl": float(v), "n": int((pd.to_datetime(df["signal_time"]).dt.date == i).sum())}
            for i, v in by_day.tail(8).items()
        ],
        "top_names": [
            {"code": str(i), "pnl": float(v), "n": int((df["code"] == i).sum())}
            for i, v in by_name.head(8).items()
        ],
        "worst_names": [
            {"code": str(i), "pnl": float(v), "n": int((df["code"] == i).sum())}
            for i, v in by_name.tail(8).items()
        ],
        "day_count_top5_share": float(by_day.head(5).index.size) and float(
            df[pd.to_datetime(df["signal_time"]).dt.date.isin(by_day.abs().sort_values(ascending=False).head(5).index)].shape[0]
            / len(df)
        ),
    }


def bucket_table(df: pd.DataFrame, col: str, bins, labels, ret_col: str = "net") -> list[dict]:
    if df is None or df.empty:
        return []
    cat = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True)
    rows = []
    for lab in labels:
        part = df[cat == lab]
        s = summarize(part, ret_col)
        rows.append({"bucket": str(lab), **s})
    return rows


def monthly_table(df: pd.DataFrame, ret_col: str = "net") -> list[dict]:
    if df is None or df.empty:
        return []
    rows = []
    for month, part in df.groupby("month"):
        s = summarize(part, ret_col)
        rows.append({"month": month, **s})
    return rows
