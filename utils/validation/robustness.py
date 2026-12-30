"""Robustness tests for a single iteration's trade list (R multiples).

All tests work on the stored trades only, so they need no new backtest.
"""
import numpy as np
import pandas as pd


def _max_drawdown(r):
    equity = np.cumsum(r)
    return float((equity - np.maximum.accumulate(equity)).min()) if len(r) else 0.0


def profit_factor(r):
    r = np.asarray(r, dtype=float)
    loss = -r[r < 0].sum()
    return float(r[r > 0].sum() / loss) if loss > 0 else np.nan


def bootstrap_trades(r, n_boot=5000, block=1, seed=0):
    """Bootstrap the trade sequence (block > 1 keeps streaks). Reports the distribution of expectancy and of the
    maximum drawdown in R. NOTE: resampling answers 'how lucky was this path', it is not an edge test."""
    r = np.asarray(r, dtype=float)
    n = len(r)
    if n < 5:
        return {"n_trades": n}
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(n_boot, -1)[:, :n]
    sample = r[idx]
    expectancy = sample.mean(axis=1)
    equity = sample.cumsum(axis=1)
    dd = (equity - np.maximum.accumulate(equity, axis=1)).min(axis=1)
    return {
        "n_trades": n,
        "expectancy_R": float(r.mean()),
        "expectancy_p05": float(np.percentile(expectancy, 5)),
        "expectancy_p50": float(np.percentile(expectancy, 50)),
        "prob_expectancy_le_0": float((expectancy <= 0).mean()),
        "max_drawdown_R_observed": _max_drawdown(r),
        "max_drawdown_R_p95": float(np.percentile(dd, 5)),   # 5th percentile of (negative) drawdowns = bad case
    }


def cost_stress(trades, pip_size, extra_pips=(0.0, 0.5, 1.0, 2.0, 3.0)):
    """Re-price a trade list with extra round-trip cost (spread + slippage) in pips.

    Extra cost in R = extra_pips * pip_size / |entry - SL|. Treats the position as one leg, so partial-close and
    trailing variants are approximated (cost is proportional to total size).
    """
    risk_dist = (trades["entry_price"] - trades["SL_price"]).abs().replace(0, np.nan)
    base_r = (trades["profit"] / trades["Riskamount"]).to_numpy()
    rows = []
    for pips in extra_pips:
        adj = base_r - (pips * pip_size / risk_dist).fillna(0.0).to_numpy()
        rows.append({"extra_pips_round_trip": pips, "expectancy_R": float(adj.mean()), "total_R": float(adj.sum()),
                     "profit_factor": profit_factor(adj), "max_drawdown_R": _max_drawdown(adj)})
    return pd.DataFrame(rows)


def default_pip_size(symbol):
    return 0.01 if "JPY" in str(symbol).upper() else 0.0001
