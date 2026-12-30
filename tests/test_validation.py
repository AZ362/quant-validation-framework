import itertools
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.validation import gauntlet, robustness, selection, stats  # noqa: E402
from utils.validation.trial_store import (TrialStore, load_trial_store, save_trial_store)  # noqa: E402


def make_store(structured, seed=0, n_opps=380):
    """Synthetic grid of iterations sharing opportunities. structured=True: edge grows with TP_reward (real signal in the
    parameter space); False: every iteration has zero edge (pure noise selection)."""
    rng = np.random.default_rng(seed)
    start, days = pd.Timestamp("2024-04-01"), 790
    opp_time = start + pd.to_timedelta(np.sort(rng.integers(0, 24 * days, n_opps)), unit="h")
    base = rng.normal(size=n_opps)
    entry_price = 150 + rng.normal(0, 2, n_opps)
    risk_dist = rng.uniform(0.2, 0.6, n_opps)
    grid = list(itertools.product([2.0, 3.0, 4.0], [0.1, 0.2, 0.3], [5, 7], [False, True]))
    params, trades_by_id = [], {}
    for ident, (tp, slmin, swing, flt) in enumerate(grid, start=1):
        params.append({"Identifier": ident, "TP_reward": tp, "sl_min": slmin, "swing_length": swing, "filter": flt})
        edge = 0.25 * (tp - 2.0) if structured else 0.0
        keep = rng.random(n_opps) < 0.9
        r = edge + 0.8 * base[keep] + 0.6 * rng.normal(size=keep.sum())
        entry = opp_time[keep]
        exit_ = entry + pd.to_timedelta(rng.integers(1, 48, keep.sum()), unit="h")
        frame = pd.DataFrame({
            "entry_date": entry, "exit_date": exit_, "trade_id": [f"{ident}_{i}" for i in range(keep.sum())],
            "trade_type_": 1, "entry_price": entry_price[keep], "exit_price": entry_price[keep],
            "SL_price": entry_price[keep] - risk_dist[keep], "profit": r * 1000.0, "commission": 0.0,
            "reason": "tp", "Riskamount": 1000.0, "size": 1.0})
        trades_by_id[ident] = frame.set_index("exit_date", drop=False)
    meta = {"symbol": "XXXJPY", "interval": "1h", "start_date": "2024-04-01", "end_date": "2026-06-01"}
    return trades_by_id, pd.DataFrame(params), meta


@pytest.fixture(scope="module")
def noise_store(tmp_path_factory):
    folder = save_trial_store(*make_store(False, seed=1), str(tmp_path_factory.mktemp("noise") / "store"))
    return load_trial_store(folder)


@pytest.fixture(scope="module")
def edge_store(tmp_path_factory):
    folder = save_trial_store(*make_store(True, seed=2), str(tmp_path_factory.mktemp("edge") / "store"))
    return load_trial_store(folder)


def test_psr_dsr_basics():
    rng = np.random.default_rng(0)
    x = rng.normal(0.1, 1.0, 500)
    sr = stats.sharpe(x)
    assert stats.psr(sr, 0.0, 500) == pytest.approx(0.5 + 0.5 * __import__("math").erf(sr * np.sqrt(499) / np.sqrt(2)),
                                                    abs=0.02)
    assert stats.expected_max_sharpe(0.01, 1) == 0.0
    assert stats.expected_max_sharpe(0.01, 100) > stats.expected_max_sharpe(0.01, 10) > 0
    deflated, _, _ = stats.dsr(x, sr_variance=0.002, n_trials=200)
    plain = stats.psr(sr, 0.0, 500, float(0), 3.0)
    assert deflated < plain                                    # more trials -> lower confidence


def test_pbo_noise_is_about_half_and_signal_is_lower(noise_store, edge_store):
    pbo_noise = stats.pbo_cscv(noise_store.daily_matrix("R").to_numpy(), n_blocks=16)["pbo"]
    pbo_edge = stats.pbo_cscv(edge_store.daily_matrix("R").to_numpy(), n_blocks=16)["pbo"]
    assert 0.3 <= pbo_noise <= 0.8
    assert pbo_edge < pbo_noise and pbo_edge < 0.35


def test_effective_trials_collapses_duplicates():
    rng = np.random.default_rng(3)
    base = rng.normal(size=(400, 3))
    wide = np.hstack([base + 0.05 * rng.normal(size=(400, 3)) for _ in range(10)])   # 30 columns, 3 real streams
    n_eff, n_active = stats.effective_trials(wide, corr_threshold=0.7)
    assert n_active == 30 and n_eff <= 6


def test_neighbours_adjacent_numeric_and_any_categorical(edge_store):
    nb = selection.neighbours(edge_store.params)
    p = edge_store.params.set_index("Identifier")
    ident = p[(p.TP_reward == 3.0) & (p.sl_min == 0.2) & (p.swing_length == 5) & (~p["filter"])].index[0]
    near = p.loc[nb[ident]]
    assert len(near) == 2 + 2 + 1 + 1                           # TP 2/4, sl_min 0.1/0.3, swing 7, filter True
    own = p.loc[ident]
    assert ident not in nb[ident]
    assert all((near.loc[i] != own).sum() == 1 for i in near.index)
    corner = p[(p.TP_reward == 2.0) & (p.sl_min == 0.1) & (p.swing_length == 5) & (~p["filter"])].index[0]
    assert len(nb[corner]) == 1 + 1 + 1 + 1                     # only adjacent grid values exist at a corner


def test_walk_forward_selection_has_skill_only_when_signal_exists(noise_store, edge_store):
    def run(store):
        return selection.walk_forward(store.daily_matrix("R"), store.daily_matrix("count"), train_days=300,
                                      test_days=80, purge_days=4, min_trades=20)["summary"]
    s_noise, s_edge = run(noise_store), run(edge_store)
    assert s_edge["n_folds"] >= 4
    assert s_edge["mean_oos_rank_pct"] > s_noise["mean_oos_rank_pct"]
    assert s_edge["oos_total_R"] > 0


def test_walk_forward_purge_gap_separates_windows(edge_store):
    wf = selection.walk_forward(edge_store.daily_matrix("R"), edge_store.daily_matrix("count"), train_days=300,
                                test_days=80, purge_days=10, min_trades=20)
    gap = (wf["folds"]["test_start"] - wf["folds"]["train_end"]).dt.days
    assert (gap >= 10).all()


def test_cost_stress_reduces_r_monotonically(edge_store):
    trades = edge_store.trades[edge_store.trades.Identifier == 5]
    out = robustness.cost_stress(trades, pip_size=0.01, extra_pips=(0.0, 1.0, 2.0))
    assert out["expectancy_R"].is_monotonic_decreasing
    # 1 pip on a 0.4 yen stop is 0.025 R per trade at most
    assert out.loc[0, "expectancy_R"] - out.loc[1, "expectancy_R"] < 0.01 / 0.2 + 1e-9


def test_trial_store_roundtrip_and_holdout(edge_store):
    dev, hold = edge_store.split_holdout("2026-01-01")
    assert dev.trades["exit_date"].max() < pd.Timestamp("2026-01-01")
    assert hold.trades["entry_date"].min() >= pd.Timestamp("2026-01-01")
    assert len(dev.trades) + len(hold.trades) <= len(edge_store.trades)
    assert dev.daily_matrix("R").shape[1] == len(edge_store.params)


def test_grade_thresholds():
    g = gauntlet.DEFAULT_CONFIG["gates"]
    assert gauntlet.grade(0.97, g["dsr"]) == "PASS"
    assert gauntlet.grade(0.7, g["dsr"]) == "WARN"
    assert gauntlet.grade(0.3, g["dsr"]) == "FAIL"
    assert gauntlet.grade(0.45, g["pbo"]) == "WARN" and gauntlet.grade(0.6, g["pbo"]) == "FAIL"
    assert gauntlet.grade(0.0, g["cost_plus1_R"]) == "FAIL" and gauntlet.grade(0.01, g["cost_plus1_R"]) == "PASS"
    assert gauntlet.grade(float("nan"), g["dsr"]) == "N/A"


def test_gauntlet_flags_noise_and_accepts_signal(noise_store, edge_store, tmp_path):
    noise = gauntlet.run_validation(noise_store, {"top_k": 3}, str(tmp_path / "noise.xlsx"), verbose=False)
    edge = gauntlet.run_validation(edge_store, {"top_k": 3}, str(tmp_path / "edge.xlsx"), verbose=False)
    assert (tmp_path / "noise.xlsx").exists()
    assert not (noise["verdict"]["VERDICT"] == "PASS").any()          # best-of-noise must never be a clean pass
    assert noise["summary"]["effective_trials"] <= noise["summary"]["nominal_trials"]
    assert edge["candidates"]["DSR_effective"].max() > noise["candidates"]["DSR_effective"].max()
    assert edge["summary"]["PBO"] < noise["summary"]["PBO"]


def test_linked_switch_and_dependents_count_as_one_step():
    rows, ident = [], 0
    for swing, close, rsi_on in itertools.product([5, 7], [False, True], [False, True]):
        ident += 1
        rows.append({"Identifier": ident, "swing_length": swing, "entry_at_close": close, "RSI_1_active": rsi_on,
                     "RSI_1_interval": "2h" if rsi_on else "None", "RSI_1_levels": "(50, 50)" if rsi_on else "(0, 0)"})
    params = pd.DataFrame(rows)
    assert selection.detect_links(params) == {"RSI_1_active": ["RSI_1_interval", "RSI_1_levels"]}
    p = params.set_index("Identifier")
    base = p[(p.swing_length == 5) & (~p.entry_at_close) & (~p.RSI_1_active)].index[0]
    rsi_twin = p[(p.swing_length == 5) & (~p.entry_at_close) & (p.RSI_1_active)].index[0]
    two_changes = p[(p.swing_length == 7) & (~p.entry_at_close) & (p.RSI_1_active)].index[0]
    assert rsi_twin in selection.neighbours(params)[base]                      # RSI toggle = one step
    assert rsi_twin not in selection.neighbours(params, links={})[base]        # old behaviour: three columns differ
    assert two_changes not in selection.neighbours(params)[base]               # swing + RSI = two steps
    assert len(selection.neighbours(params)[base]) == 3                        # swing, entry_at_close, RSI toggle


def test_dependents_alone_need_adjacent_values_and_independent_columns_are_not_linked():
    rows, ident = [], 0
    for on, level in [(False, 0), (True, 1.0), (True, 2.0), (True, 3.0)]:
        for close in (False, True):
            ident += 1
            rows.append({"Identifier": ident, "trail_active": on, "trail_level": level, "entry_at_close": close})
    params = pd.DataFrame(rows)
    assert selection.detect_links(params) == {"trail_active": ["trail_level"]}
    nb = selection.neighbours(params)
    p = params.set_index("Identifier")
    one = p[(p.trail_level == 1.0) & (~p.entry_at_close)].index[0]
    names = {(p.loc[n, "trail_level"], p.loc[n, "entry_at_close"]) for n in nb[one]}
    assert names == {(0, False), (2.0, False), (1.0, True)}                    # 3.0 is not adjacent; off is one step
    off = p[(p.trail_level == 0) & (~p.entry_at_close)].index[0]
    assert {p.loc[n, "trail_level"] for n in nb[off] if not p.loc[n, "entry_at_close"]} == {1.0, 2.0, 3.0}


def test_gauntlet_records_detected_links(edge_store):
    result = gauntlet.run_validation(edge_store, {"top_k": 2}, verbose=False)
    assert result["summary"]["param_links"] == "none"                          # fully independent synthetic grid


def test_backtester_hook_saves_store_and_report(edge_store, tmp_path, monkeypatch):
    Backtester = pytest.importorskip("utils.backtester").Backtester   # needs the (private) backtesting engine
    trades_by_id, params, meta = make_store(True, seed=2)
    settings = {"symbol": "AUDJPY", "interval": "1h", "Riskamount": 1000, "init_capital": 100000,
                "broker_info": {"exchange": "Test"}}
    period = {"start_date": "2024-04-01", "end_date": "2026-06-01", "cross_validation_map": {}}
    bt = Backtester(period, settings, {"optimization": True, "metric": "Calmar Ratio"})
    bt.optimizer.trial_trades = trades_by_id
    monkeypatch.chdir(tmp_path)
    bt._save_and_validate_trials(params)
    folders = [p for p in tmp_path.iterdir() if p.is_dir() and p.name.startswith("SMC_trials_")]
    assert len(folders) == 1 and (folders[0] / "validation.xlsx").exists() and (folders[0] / "trades.parquet").exists()

    bt.Optimization["validation"] = {"save_trials": False}
    before = len(list(tmp_path.iterdir()))
    bt._save_and_validate_trials(params)
    assert len(list(tmp_path.iterdir())) == before


def test_split_boundary_rules_assign_straddling_trades():
    Backtester = pytest.importorskip("utils.backtester").Backtester   # needs the (private) backtesting engine
    entry = pd.to_datetime(["2024-04-10", "2024-05-10", "2024-06-10", "2024-07-10", "2024-08-10",
                            "2024-10-28",                                          # straddles the 2024-11-01 split
                            "2024-12-05", "2025-01-10", "2025-02-10", "2025-03-10", "2025-04-10"])
    exit_ = entry + pd.Timedelta(days=2)
    exit_ = exit_.where(entry != pd.Timestamp("2024-10-28"), pd.Timestamp("2024-11-05"))
    trades = pd.DataFrame({
        "entry_date": entry, "exit_date": exit_, "ID_": range(11), "trade_id": [f"t{i}" for i in range(11)],
        "trade_type_": 1, "entry_price": 150.0, "exit_price": 150.0, "SL_price": 149.7, "SL_perc": 0.2,
        "Riskamount": 1000.0, "size": 1.0, "profit": [1000.0, -1000.0] * 5 + [500.0], "commission": 0.0,
        "reason": "tp"}).set_index("exit_date", drop=False)
    cv = {"m": {"method": "percent", "ratios": [50, 50]}}
    counts = {}
    for rule in ("exit", "entry", "purge"):
        period = {"start_date": "2024-04-01", "end_date": "2025-06-01", "cross_validation_map": cv,
                  "split_boundary_rule": rule}
        bt = Backtester(period, {"init_capital": 100000, "inst_lot": 100000}, {"optimization": False})
        res = bt.get_stats_with_splits(trades, pd.Timestamp("2024-04-01"), pd.Timestamp("2025-06-01"), cv)["m"]
        counts[rule] = (len(res["map1_percent_back"]["aggregated_trades"]),
                        len(res["map1_percent_forward"]["aggregated_trades"]))
    assert counts == {"exit": (5, 6), "entry": (6, 5), "purge": (5, 5)}

    with pytest.raises(ValueError):
        Backtester(dict(period, split_boundary_rule="bogus"), {"init_capital": 1, "inst_lot": 1},
                   {"optimization": False}).get_stats_with_splits(
            trades, pd.Timestamp("2024-04-01"), pd.Timestamp("2025-06-01"), cv)
