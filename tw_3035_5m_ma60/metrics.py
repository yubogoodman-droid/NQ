"""績效統計。"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def _arr(xs: Iterable[float]) -> np.ndarray:
    a = np.asarray(list(xs), dtype=float)
    return a[np.isfinite(a)]


def max_drawdown(returns: Iterable[float]) -> float:
    r = _arr(returns)
    if r.size == 0:
        return 0.0
    equity = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(equity)
    dd = equity / peak - 1.0
    return float(dd.min()) if dd.size else 0.0


def equity_curve(returns: Iterable[float]) -> np.ndarray:
    r = _arr(returns)
    if r.size == 0:
        return np.array([1.0])
    return np.concatenate([[1.0], np.cumprod(1.0 + r)])


def summarize_returns(returns: Iterable[float], label: str = "") -> dict:
    r = _arr(returns)
    n = int(r.size)
    if n == 0:
        return {
            "label": label,
            "n": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": None,
            "avg": None,
            "median": None,
            "sum": 0.0,
            "compound": 0.0,
            "payoff": None,
            "profit_factor": None,
            "mdd": 0.0,
            "worst": None,
            "best": None,
            "avg_win": None,
            "avg_loss": None,
            "expectancy": None,
        }
    wins = r[r > 0]
    losses = r[r <= 0]
    avg_win = float(wins.mean()) if wins.size else 0.0
    avg_loss = float(losses.mean()) if losses.size else 0.0
    payoff = (avg_win / abs(avg_loss)) if avg_loss < 0 else (None if wins.size == 0 else float("inf"))
    gp = float(wins.sum()) if wins.size else 0.0
    gl = float(abs(losses.sum())) if losses.size else 0.0
    pf = (gp / gl) if gl > 0 else (None if gp == 0 else float("inf"))
    return {
        "label": label,
        "n": n,
        "wins": int(wins.size),
        "losses": int(losses.size),
        "win_rate": float(wins.size / n),
        "avg": float(r.mean()),
        "median": float(np.median(r)),
        "sum": float(r.sum()),
        "compound": float(np.prod(1.0 + r) - 1.0),
        "payoff": None if payoff is None else float(payoff),
        "profit_factor": None if pf is None else float(pf),
        "mdd": max_drawdown(r),
        "worst": float(r.min()),
        "best": float(r.max()),
        "avg_win": avg_win if wins.size else None,
        "avg_loss": avg_loss if losses.size else None,
        "expectancy": float(r.mean()),
    }


def bootstrap_mean_ci(returns: Iterable[float], n_boot: int = 4000, seed: int = 3035) -> dict:
    r = _arr(returns)
    if r.size == 0:
        return {"mean": None, "p05": None, "p50": None, "p95": None, "prob_mean_gt_0": None}
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(n_boot):
        sample = rng.choice(r, size=r.size, replace=True)
        means[i] = sample.mean()
    return {
        "mean": float(r.mean()),
        "p05": float(np.quantile(means, 0.05)),
        "p50": float(np.quantile(means, 0.50)),
        "p95": float(np.quantile(means, 0.95)),
        "prob_mean_gt_0": float((means > 0).mean()),
    }


def trades_to_frame(trades: list[dict]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame()
    return pd.DataFrame(trades)
