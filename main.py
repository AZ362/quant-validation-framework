"""Entry point: run the backtest or the parameter optimization, then validate the saved trials.

The backtesting engine (data handling, indicators, structure detection, optimizer) is not part of this repository.
Place it next to `utils/validation` (utils/backtester.py, utils/Indicator.py, utils/dataprocessor.py) to run this
script end to end. Without the engine, the validation framework runs standalone on any saved trial store:

    python -m utils.validation.gauntlet <trial_store_folder>
    python examples/demo_synthetic.py
"""
import copy
import warnings
from datetime import time

import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
pd.set_option("display.max_columns", None)

CONFIGS = {
    "period_info": {
        "start_date": "2021-04-01",
        "end_date": "2026-06-01",
        # How back/forward windows take trades: "exit" | "entry" | "purge" (drop trades straddling a boundary)
        "split_boundary_rule": "purge",
        "cross_validation_map": {
            "map1": {"method": "percent", "ratios": [80, 20]},   # back / forward, % of the period
            "map2": {"method": "percent", "ratios": [60, 40]},
            "map4": {"method": "rolling", "back_window_size": 200, "forw_window_size": 100},   # days
        },
    },
    "settings": {
        "symbols": ["AUDJPY"],
        "intervals": ["1h"],
        "Exe_interval": "1m",
        "broker_info": {
            "exchange": "broker-demo",   # name of your configured MT5 broker profile, or "binance"
            "market_type": "future",     # "spot" | "future"
            "db": False,
        },
        "init_capital": 100000,
        "spread": 0.0,        # round-trip spread in price units (0.01 = 1 pip on JPY pairs); set to your live spread
        "commission": 6,      # per lot
        "Riskamount": 1000,   # cash risked per trade
        "inst_lot": 100000,
        "charts": True,
        "chart_timeframe": "high",

        "SHL_set": {
            "swing_length": 5,
            "keep_consecutive_points": True,
            "use_reindex_SHL": True,
        },

        "SMC_set": {
            "start_entry_date": None,
            "TP_reward": 3.0,                    # take-profit as a multiple of the stop distance (R)
            "entry_at_close": False,
            "use_bos": True,
            "use_choch": False,
            "long_entry": True,
            "short_entry": True,
            "close_opposite_position": True,
            "exit_at_opposite_signal": False,
            "multiple_positions_in_same_direction": False,
            "start_entry_time": time(1, 31, 0),
            "end_entry_time": time(23, 29, 0),
            "start_exit_time": time(1, 0, 0),
            "end_exit_time": time(23, 59, 0),
            "ignore_midnight_structure": True,

            "sl_min": 0.15,                      # stop distance limits, % of price
            "sl_max": 0.7,
            "sl_min_candles": 2,
            "threshold_filter": 0.03,            # break buffer beyond the pivot, %
            "hammer_filter": False,
            "color_filter": False,
            "gap_filter": False,
            "ham_col_gap_filter": False,
            "ham_col_filter": False,
            "gap_col_filter": False,
            "gap_ham_filter": False,
            "shl_label_bos_filter": False,
            "shl_label_choch_filter": False,
        },

        "partial_close": {
            "active": False,
            "min_sl_for_tp1": 0.5,               # minimum stop (%) for the partial close to apply
            "partial_multiplier_level": 0.75,    # close the partial size after a move of this multiple of the stop
            "partial_size": 50,                  # % of the initial size closed
            "move_sl_toentry": False,
        },
        "trailingSL": {
            "active": False,                     # off in stage 1; tested as a separate feature in stage 2
            "min_sl_for_trailing": 0.4,          # minimum stop (%) for trailing to apply
            "trailing_multiplier_level": 1.5,    # start trailing after a move of this multiple of the stop
            "price_move": 0.05,                  # % favourable move that triggers each trailing step
            "SL_increase": 0.05,                 # % the stop is tightened per step
        },

        "indicator_config": {
            "RSI_1": {"interval": "4h", "level": 14, "live": True,
                      "Entry": {"active": False, "oversold": 50, "overbought": 50}},
            "RSI_2": {"interval": "4h", "level": 14, "live": True,
                      "Entry": {"active": False, "oversold": 50, "overbought": 50}},
        },
    },
    "Optimization": {
        "optimization": True,
        "metric": "Calmar Ratio",    # or "Return (%)", "Sortino Ratio", "Sharpe Ratio"

        # Stage 1: core structure grid, 5 x 3 x 2 x 3 = 90 iterations. Everything not varied below is fixed to the
        # value in "settings", so the validated iteration is the live configuration.
        # Later stages vary one feature at a time around the stage 1 plateau (trailing stop, partial close,
        # exit at opposite signal, filters, RSI); declare every earlier iteration in "extra_trials".
        # Every iteration's trades are saved (folder SMC_trials_*) and validation.xlsx is written (PBO, DSR,
        # walk-forward, plateau, cost stress). Validation never affects the optimization. See utils/validation/gauntlet.py
        "validation": {
            "save_trials": True,
            "run_validation": True,
            "config": {
                "holdout_start": None,   # the holdout is the period after end_date, opened once at the end
                "extra_trials": 48,      # earlier runs on this data, manual variants and earlier stages
                "candidates": None,      # e.g. [12, 40] = identifiers to judge; None = top_k by Sharpe
                "top_k": 8,
                "min_trades": 50,        # an iteration needs this many trades to be ranked
                "walk_forward": {"train_days": 730, "test_days": 150, "purge_days": None,
                                 "anchored": False, "metric": "sharpe"},
                "bootstrap": {"n": 5000, "block": 3, "seed": 0},
                "cost_pips": [0.0, 1.0, 2.0, 3.0, 5.0],
            },
        },

        "SHL_set": {
            "swing_length": [4, 5, 6, 7, 8],
            "keep_consecutive_points": [True],
        },

        "SMC_set": {
            "TP_reward": [2.0, 3.0, 4.0],
            "entry_at_close": [False, True],
            "use_bos": [True],
            "use_choch": [False],
            "long_entry": [True],
            "short_entry": [True],
            "close_opposite_position": [True],
            "multiple_positions_in_same_direction": [False],

            "sl_min": [0.15],
            "sl_max": [0.7, 1.5, 4.0],
            "sl_min_candles": [2],

            "threshold_filter": [0.03],
            "gap_filter": [False],
            "hammer_filter": [False],
            "color_filter": [False],
            "ham_col_gap_filter": [False],
            "ham_col_filter": [False],
            "gap_col_filter": [False],
            "gap_ham_filter": [False],
            "exit_at_opposite_signal": [False],
            "shl_label_bos_filter": [False],
            "shl_label_choch_filter": [False],
        },

        "partial_close": {
            "partial_close_active": [False],
            "min_sl_for_tp1": [0.4, 0.5],
            "partial_multiplier_level": [1.0, 2.0],
            "partial_size": [50],
            "move_sl_toentry": [False, True],
        },

        "trailingSL": {
            "trailingSL_active": [False],
            "min_sl_for_trailing": [0.4, 0.6],
            "trailing_multiplier_level": [1.0, 2.0],
            "price_move": [0.1, 0.15],
            "SL_increase": [0.1, 0.2],
        },

        "indicator_config": {
            "RSI_1": {"interval": ["1h"], "level": [14],
                      "Entry": {"active_RSI1": [False], "levels": [(50, 50)]}},
            "RSI_2": {"interval": ["2h"], "level": [14],
                      "Entry": {"active_RSI2": [False], "levels": [(50, 50)]}},
        },
    },
}


def load_engine():
    """Import the backtesting engine, which is distributed separately from this repository."""
    try:
        from utils.backtester import Backtester, Visualizer
        from utils.dataprocessor import DataHandler
        from utils.Indicator import IndicatorManager
    except ImportError as exc:
        raise SystemExit(
            f"Backtesting engine not found ({exc}).\n"
            "This repository ships the validation framework only. Run it on a saved trial store with:\n"
            "    python -m utils.validation.gauntlet <trial_store_folder>\n"
            "or see examples/demo_synthetic.py.")
    return Backtester, Visualizer, DataHandler, IndicatorManager


def run(symbol, interval, engine):
    Backtester, Visualizer, DataHandler, IndicatorManager = engine
    print(f"\n{'-' * 64}\n>>>>>> Processing {symbol} on {interval} timeframe <<<<<<\n{'-' * 64}\n")

    configs = copy.deepcopy(CONFIGS)
    configs["settings"]["symbol"] = symbol
    configs["settings"]["interval"] = interval
    period, settings, optimization = configs["period_info"], configs["settings"], configs["Optimization"]

    data_handler = DataHandler(period_info=period, settings=settings)
    indicators = IndicatorManager(period_info=period, settings=settings)
    backtester = Backtester(period_info=period, settings=settings, Optimization=optimization)
    visualizer = Visualizer(settings=settings)

    data, data_lw, exchange_data, exchange_data_lw = data_handler.get_data()
    data, data_lw = indicators.prepare_exchange_rate(df=data, exchange_data=exchange_data, df_lw=data_lw,
                                                     exchange_data_lw=exchange_data_lw)

    single_run = not optimization["optimization"]
    if single_run:
        print(settings)
    df, df_lw, signals_data, df_results, split_results = backtester._main_(data, data_lw)

    if single_run and settings["charts"]:
        df_chart = df_lw.copy() if settings["chart_timeframe"] == "low" else df.copy()
        visualizer.get_trade_chart_ob(
            lower_df=df_chart,
            df_trades=df_results,
            signal_data=signals_data[signals_data["HighLow"].notna()],
            width=1400, height=800, precision=2, notebook=False,
            show_swing_high_low=True, show_bos=True, show_choch=True,
        )
        visualizer.plot_drawdown_with_points_interactive(split_results["map0_"]["full_backtest"]["aggregated_trades"])


if __name__ == "__main__":
    engine = load_engine()
    for sym in CONFIGS["settings"]["symbols"]:
        for tf in CONFIGS["settings"]["intervals"]:
            run(sym, tf, engine)
    print("\nProcessing complete for all symbols and intervals.")
