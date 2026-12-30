"""Persist every optimization iteration's trade list so validation can run later without re-running backtests.

Layout of a store (a folder):
    trades.parquet   long table of all iterations (column "Identifier" links to params)
    params.parquet   one row per iteration: Identifier + parameter values
    meta.json        period, symbol, interval, optimisation metric, number of grid points, ...
"""
import json
import os
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

KEEP_COLUMNS = ["Identifier", "trade_id", "entry_date", "exit_date", "trade_type_", "entry_price", "exit_price",
                "SL_price", "profit", "commission", "reason", "Riskamount", "size"]


def _naive(series):
    series = pd.to_datetime(series)
    return series.dt.tz_localize(None) if getattr(series.dt, "tz", None) is not None else series


def trades_to_long(trades_by_id):
    """dict {identifier: aggregated_trades DataFrame} -> one long DataFrame with the KEEP_COLUMNS."""
    frames = []
    for identifier, trades in trades_by_id.items():
        if trades is None or len(trades) == 0:
            continue
        frame = trades.reset_index(drop=True)
        frame = frame[[c for c in KEEP_COLUMNS if c in frame.columns and c != "Identifier"]].copy()
        frame.insert(0, "Identifier", identifier)
        for col in ("entry_date", "exit_date"):
            frame[col] = _naive(frame[col])
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=KEEP_COLUMNS)


def _parquet_safe(params):
    params = params.copy()
    for col in params.columns:
        if params[col].dtype == object and params[col].map(lambda v: not isinstance(v, (str, bool, int, float))).any():
            params[col] = params[col].map(str)
    return params


def save_trial_store(trades_by_id, params_df, meta, folder):
    """Write the store; returns the folder path."""
    os.makedirs(folder, exist_ok=True)
    long = trades_to_long(trades_by_id)
    long.to_parquet(os.path.join(folder, "trades.parquet"), index=False)
    _parquet_safe(params_df).to_parquet(os.path.join(folder, "params.parquet"), index=False)
    meta = dict(meta, saved_at=datetime.now().isoformat(timespec="seconds"), n_iterations=int(len(params_df)))
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, default=str)
    return folder


@dataclass
class TrialStore:
    trades: pd.DataFrame
    params: pd.DataFrame
    meta: dict = field(default_factory=dict)

    @property
    def start(self):
        return pd.Timestamp(self.meta["start_date"]).tz_localize(None)

    @property
    def end(self):
        return pd.Timestamp(self.meta["end_date"]).tz_localize(None)

    def with_window(self, start=None, end=None):
        """Keep trades that both entered at/after start and exited before end (purged window)."""
        t = self.trades
        if start is not None:
            t = t[t["entry_date"] >= pd.Timestamp(start)]
        if end is not None:
            t = t[t["exit_date"] < pd.Timestamp(end)]
        meta = dict(self.meta)
        if start is not None:
            meta["start_date"] = str(pd.Timestamp(start))
        if end is not None:
            meta["end_date"] = str(pd.Timestamp(end))
        return TrialStore(t.copy(), self.params, meta)

    def split_holdout(self, holdout_start):
        """Return (development store, holdout store). A trade belongs to the holdout if it ENTERED on/after holdout_start;
        development trades must also have exited before it (trades straddling the cut are dropped from both)."""
        cut = pd.Timestamp(holdout_start)
        dev = self.with_window(end=cut)
        hold = self.with_window(start=cut)
        return dev, hold

    def r_multiples(self):
        """Per-trade R multiple (profit / risk amount)."""
        risk = self.trades["Riskamount"] if "Riskamount" in self.trades else 1.0
        return self.trades["profit"] / risk

    def daily_matrix(self, unit="R"):
        """T (business days) x N (iterations) matrix by exit day: P&L in R multiples (default) or account currency,
        or the number of trades closed that day (unit="count")."""
        t = self.trades[["Identifier", "exit_date", "profit"]].copy()
        if unit == "count":
            t["value"] = 1.0
        else:
            t["value"] = self.r_multiples() if unit == "R" else t["profit"]
        days = pd.DatetimeIndex(t["exit_date"].dt.normalize()) + pd.offsets.BDay(0)  # weekend exits roll to Monday
        t["day"] = days
        grid = pd.bdate_range(self.start.normalize(), (self.end - pd.Timedelta(days=1)).normalize())
        wide = t.pivot_table(index="day", columns="Identifier", values="value", aggfunc="sum", fill_value=0.0)
        wide = wide.reindex(grid, fill_value=0.0)
        return wide.reindex(columns=self.params["Identifier"].tolist(), fill_value=0.0)


def load_trial_store(folder):
    trades = pd.read_parquet(os.path.join(folder, "trades.parquet"))
    params = pd.read_parquet(os.path.join(folder, "params.parquet"))
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as handle:
        meta = json.load(handle)
    return TrialStore(trades, params, meta)
