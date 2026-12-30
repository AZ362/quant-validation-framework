"""Automated validation gauntlet over a saved trial store.

    python -m utils.validation.gauntlet <trial_store_folder> [--candidates 12 40] [--holdout-start 2026-01-01]

Stages (all computed from the stored trade lists, no re-backtesting):
  1. Trial accounting      nominal / effective number of trials (return-stream clustering)
  2. Selection procedure   PBO (CSCV) and a purged walk-forward re-selection test
  3. Candidate statistics  PSR, DSR (deflated for the trial count), MinTRL, expectancy, trade count
  4. Candidate robustness  parameter-neighbourhood plateau, trade bootstrap, cost / slippage stress
  5. Verdict               PASS / WARN / FAIL per candidate from configurable gates

Threshold defaults are conventions from the literature / practice, not laws: calibrate them on your own data.
"""
import argparse
import copy
import json
import os

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import robustness, selection, stats
from .trial_store import TrialStore, load_trial_store

DEFAULT_CONFIG = {
    "holdout_start": None,          # 'YYYY-MM-DD'; trades entering on/after it are excluded from every stage
    "open_holdout": False,          # True = evaluate candidates on the holdout once (logged)
    "candidates": None,             # list of Identifiers to judge; None -> top_k by development Sharpe
    "top_k": 5,
    "min_trades": 30,               # an iteration needs this many trades to be selectable / eligible
    "extra_trials": 0,              # earlier runs / manual variants explored before this one (counted in DSR)
    "param_links": "auto",          # on/off switches and their dependents count as one neighbour step: "auto" (detected
                                    # from the params table), {} (off) or {switch: [dependents]}
    "pbo_blocks": 16,
    "corr_threshold": 0.7,          # return-stream correlation above which iterations count as one trial
    "walk_forward": {"train_days": None, "test_days": None, "purge_days": None, "anchored": False,
                     "metric": "sharpe"},   # None -> auto: 40% / 10% of the span, purge = longest trade duration
    "bootstrap": {"n": 5000, "block": 1, "seed": 0},
    "cost_pips": [0.0, 0.5, 1.0, 2.0, 3.0],
    "pip_size": None,               # None -> 0.01 for *JPY symbols, else 0.0001
    "gates": {
        "trades":            {"pass": 100,  "fail": 30,   "higher_is_better": True},
        "dsr":               {"pass": 0.95, "fail": 0.50, "higher_is_better": True},
        "neighbour_share":   {"pass": 0.70, "fail": 0.50, "higher_is_better": True},
        "bootstrap_p_le_0":  {"pass": 0.05, "fail": 0.20, "higher_is_better": False},
        "cost_plus2_R":      {"pass": 0.0,  "fail": None, "higher_is_better": True, "strict": True},
        "cost_plus1_R":      {"pass": 0.0,  "fail": 0.0,  "higher_is_better": True, "strict": True,
                              "fail_inclusive": True},
        "pbo":               {"pass": 0.30, "fail": 0.50, "higher_is_better": False},
        "wfe":               {"pass": 0.50, "fail": 0.0,  "higher_is_better": True},
        "wf_profitable":     {"pass": 0.60, "fail": 0.40, "higher_is_better": True},
        "wf_rank":           {"pass": 0.60, "fail": 0.50, "higher_is_better": True},
    },
}


def _merge(base, update):
    out = copy.deepcopy(base)
    for key, value in (update or {}).items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def grade(value, spec):
    """PASS / WARN / FAIL / N/A for one metric. spec: pass, fail (None = never fails), higher_is_better, strict
    (pass needs > / < instead of >= / <=), fail_inclusive (value equal to the fail level also fails)."""
    if value is None or (isinstance(value, (float, np.floating)) and np.isnan(value)):
        return "N/A"
    higher = spec.get("higher_is_better", True)
    strict = spec.get("strict", False)
    thr = spec["pass"]
    meets = (value > thr if strict else value >= thr) if higher else (value < thr if strict else value <= thr)
    if meets:
        return "PASS"
    fail = spec.get("fail")
    if fail is None:
        return "WARN"
    worse = value < fail if higher else value > fail
    if spec.get("fail_inclusive"):
        worse = worse or value == fail
    return "FAIL" if worse else "WARN"


def _overall(grades):
    if "FAIL" in grades:
        return "FAIL"
    return "WARN" if any(g in ("WARN", "N/A") for g in grades) else "PASS"


def _auto_purge_days(trades):
    if trades.empty:
        return 1
    days = (trades["exit_date"] - trades["entry_date"]).dt.total_seconds() / 86400.0
    return int(np.ceil(np.nanpercentile(days, 99))) + 1


def run_validation(store, config=None, output_path=None, verbose=True):
    """Run all stages. `store` is a TrialStore or the path of a saved store. Returns a dict of results."""
    cfg = _merge(DEFAULT_CONFIG, config)
    if isinstance(store, (str, os.PathLike)):
        folder = str(store)
        store = load_trial_store(folder)
    else:
        folder = None

    holdout = None
    if cfg["holdout_start"]:
        store, holdout = store.split_holdout(cfg["holdout_start"])

    pnl = store.daily_matrix("R")
    counts = store.daily_matrix("count")
    n_trades_all = counts.sum(axis=0)
    span_days = max((store.end - store.start).days, 1)

    # ---- 1. trial accounting -------------------------------------------------------------------------------
    n_eff, n_active = stats.effective_trials(pnl.to_numpy(), cfg["corr_threshold"])
    n_nominal = n_active + cfg["extra_trials"]
    n_effective = n_eff + cfg["extra_trials"]
    daily_sr = pnl.apply(lambda c: stats.sharpe(c.to_numpy()))
    eligible = n_trades_all >= cfg["min_trades"]
    sr_var = float(np.nanvar(daily_sr[pnl.std(axis=0) > 0], ddof=1)) if n_active > 1 else np.nan

    # ---- 2. selection procedure ----------------------------------------------------------------------------
    pbo = stats.pbo_cscv(pnl.loc[:, eligible].to_numpy() if eligible.sum() > 1 else pnl.to_numpy(),
                         n_blocks=cfg["pbo_blocks"])
    links = selection.detect_links(store.params) if cfg["param_links"] == "auto" else cfg["param_links"]
    wf_cfg = cfg["walk_forward"]
    train_days = wf_cfg["train_days"] or int(round(0.4 * span_days))
    test_days = wf_cfg["test_days"] or int(round(0.1 * span_days))
    purge_days = wf_cfg["purge_days"] if wf_cfg["purge_days"] is not None else _auto_purge_days(store.trades)
    wf = selection.walk_forward(pnl, counts, train_days, test_days, purge_days, anchored=wf_cfg["anchored"],
                                metric=wf_cfg["metric"], min_trades=max(cfg["min_trades"] // 2, 5))
    wf["summary"]["selection_consistency"] = selection.selection_consistency(wf["folds"], store.params, links) \
        if len(wf["folds"]) else np.nan
    wf["summary"].update({"train_days": train_days, "test_days": test_days, "purge_days": purge_days})

    # ---- 3/4. candidates -----------------------------------------------------------------------------------
    if cfg["candidates"]:
        candidates = [c for c in cfg["candidates"] if c in pnl.columns]
    else:
        ranked = daily_sr[eligible].sort_values(ascending=False)
        candidates = ranked.head(cfg["top_k"]).index.tolist()

    total_r = pnl.sum(axis=0)
    nb_table = selection.neighbourhood_table(store.params, total_r, candidates, links).set_index("Identifier")
    symbol = store.meta.get("symbol", "")
    pip_size = cfg["pip_size"] or robustness.default_pip_size(symbol)

    cand_rows, boot_rows, cost_frames = [], [], []
    for ident in candidates:
        trades = store.trades[store.trades["Identifier"] == ident].sort_values("exit_date")
        r = (trades["profit"] / trades["Riskamount"]).to_numpy()
        series = pnl[ident].to_numpy()
        dsr_eff, sr_hat, sr0_eff = stats.dsr(series, sr_var, n_effective)
        dsr_nom, _, sr0_nom = stats.dsr(series, sr_var, n_nominal)
        psr0 = stats.psr(sr_hat, 0.0, len(series), float(sps.skew(series)),
                         float(sps.kurtosis(series, fisher=False)))
        min_trl = stats.min_track_record_length(series, 0.0)
        boot = robustness.bootstrap_trades(r, cfg["bootstrap"]["n"], cfg["bootstrap"]["block"], cfg["bootstrap"]["seed"])
        cost = robustness.cost_stress(trades, pip_size, cfg["cost_pips"])
        cost.insert(0, "Identifier", ident)
        cost_frames.append(cost)
        cost_at = lambda p: float(cost.loc[np.isclose(cost["extra_pips_round_trip"], p), "expectancy_R"].iloc[0]) \
            if np.isclose(cost["extra_pips_round_trip"], p).any() else np.nan
        boot_rows.append({"Identifier": ident, **boot})
        nb = nb_table.loc[ident]
        cand_rows.append({
            "Identifier": ident, "n_trades": len(r), "total_R": float(r.sum()), "expectancy_R": float(r.mean()),
            "profit_factor": robustness.profit_factor(r), "daily_sharpe": sr_hat,
            "annual_sharpe": sr_hat * np.sqrt(252) if np.isfinite(sr_hat) else np.nan,
            "PSR_vs_0": psr0, "SR0_effective": sr0_eff, "DSR_effective": dsr_eff, "DSR_nominal": dsr_nom,
            "MinTRL_days": min_trl, "observed_days": len(series),
            "n_neighbours": nb["n_neighbours"], "neighbour_median_R": nb["neighbour_median"],
            "neighbour_positive_share": nb["neighbour_positive_share"], "plateau_ratio": nb["plateau_ratio"],
            "bootstrap_p_expectancy_le_0": boot.get("prob_expectancy_le_0", np.nan),
            "bootstrap_expectancy_p05": boot.get("expectancy_p05", np.nan),
            "expectancy_R_plus1pip": cost_at(1.0), "expectancy_R_plus2pip": cost_at(2.0),
        })
    candidates_df = pd.DataFrame(cand_rows)

    # ---- 5. verdict ----------------------------------------------------------------------------------------
    g = cfg["gates"]
    procedure = {
        "pbo": grade(pbo["pbo"], g["pbo"]),
        "wfe": grade(wf["summary"].get("wfe"), g["wfe"]),
        "wf_profitable": grade(wf["summary"].get("profitable_fold_share"), g["wf_profitable"]),
        "wf_rank": grade(wf["summary"].get("mean_oos_rank_pct"), g["wf_rank"]),
    }
    if wf["summary"]["n_folds"] < 3:
        procedure.update({k: "N/A" for k in ("wfe", "wf_profitable", "wf_rank")})
    verdict_rows = []
    for row in candidates_df.to_dict("records"):
        grades = {
            "trades": grade(row["n_trades"], g["trades"]),
            "dsr": grade(row["DSR_effective"], g["dsr"]),
            "neighbour_share": grade(row["neighbour_positive_share"], g["neighbour_share"]),
            "bootstrap_p_le_0": grade(row["bootstrap_p_expectancy_le_0"], g["bootstrap_p_le_0"]),
            "cost_plus2_R": grade(row["expectancy_R_plus2pip"], g["cost_plus2_R"]),
            "cost_plus1_R": grade(row["expectancy_R_plus1pip"], g["cost_plus1_R"]),
        }
        # a +1 pip failure is decisive; +2 pip is only informational when +1 passes
        verdict_rows.append({"Identifier": row["Identifier"], **grades, **{f"proc_{k}": v for k, v in procedure.items()},
                             "VERDICT": _overall(list(grades.values()) + list(procedure.values()))})
    verdict_df = pd.DataFrame(verdict_rows)

    summary = {
        "symbol": symbol, "interval": store.meta.get("interval"), "start": str(store.start.date()),
        "end": str(store.end.date()), "span_days": span_days, "holdout_start": cfg["holdout_start"],
        "iterations_saved": int(len(store.params)), "iterations_with_trades": int(n_active),
        "eligible_iterations": int(eligible.sum()), "nominal_trials": int(n_nominal),
        "effective_trials": int(n_effective), "extra_trials": cfg["extra_trials"],
        "param_links": "; ".join(f"{s} -> {', '.join(d)}" for s, d in links.items()) or "none",
        "cross_trial_sr_variance": sr_var, "PBO": pbo["pbo"], "PBO_combinations": pbo["n_combinations"],
        "PBO_prob_oos_loss": pbo["prob_oos_loss"], "pip_size": pip_size,
        **{f"WF_{k}": v for k, v in wf["summary"].items()},
        **{f"gate_{k}": v for k, v in procedure.items()},
    }

    results = {"summary": summary, "verdict": verdict_df, "candidates": candidates_df, "neighbourhood": nb_table.reset_index(),
               "walk_forward_folds": wf["folds"], "walk_forward_stitched": wf["stitched"],
               "bootstrap": pd.DataFrame(boot_rows), "cost_stress": pd.concat(cost_frames, ignore_index=True)
               if cost_frames else pd.DataFrame(), "pbo": pbo, "config": cfg}

    if holdout is not None and cfg["open_holdout"]:
        results["holdout"] = _open_holdout(holdout, candidates, folder)

    if output_path:
        write_report(results, output_path)
    if verbose:
        print_summary(results)
    return results


def _open_holdout(holdout, candidates, folder):
    """Evaluate candidates on the untouched holdout. The act is logged next to the store: opening it twice is a smell."""
    if folder:
        log_path = os.path.join(folder, "holdout_log.json")
        previous = json.load(open(log_path, encoding="utf-8")) if os.path.exists(log_path) else []
        if previous:
            print(f"WARNING: holdout was already opened {len(previous)} time(s); it is no longer unseen.")
    rows = []
    for ident in candidates:
        t = holdout.trades[holdout.trades["Identifier"] == ident]
        r = (t["profit"] / t["Riskamount"]).to_numpy()
        rows.append({"Identifier": ident, "holdout_trades": len(r), "holdout_total_R": float(r.sum()),
                     "holdout_expectancy_R": float(r.mean()) if len(r) else np.nan,
                     "holdout_profit_factor": robustness.profit_factor(r) if len(r) else np.nan})
    if folder:
        previous.append({"opened": pd.Timestamp.now().isoformat(timespec="seconds"), "candidates": [int(c) if str(c).isdigit() else str(c) for c in candidates]})
        with open(log_path, "w", encoding="utf-8") as handle:
            json.dump(previous, handle, indent=2)
    return pd.DataFrame(rows)


def write_report(results, path):
    summary = pd.DataFrame({"metric": list(results["summary"].keys()),
                            "value": [str(v) if isinstance(v, (dict, list)) else v for v in results["summary"].values()]})
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        results["verdict"].to_excel(writer, sheet_name="Verdict", index=False)
        summary.to_excel(writer, sheet_name="Summary", index=False)
        results["candidates"].to_excel(writer, sheet_name="Candidates", index=False)
        results["neighbourhood"].to_excel(writer, sheet_name="Neighbourhood", index=False)
        results["walk_forward_folds"].to_excel(writer, sheet_name="WalkForward", index=False)
        results["bootstrap"].to_excel(writer, sheet_name="Bootstrap", index=False)
        results["cost_stress"].to_excel(writer, sheet_name="CostStress", index=False)
        if "holdout" in results:
            results["holdout"].to_excel(writer, sheet_name="Holdout", index=False)
        pd.DataFrame([{"gate": k, **v} for k, v in results["config"]["gates"].items()]).to_excel(
            writer, sheet_name="Gates", index=False)
    return path


def print_summary(results):
    s = results["summary"]
    print("\n=== Validation summary ===")
    print(f"{s['symbol']} {s['interval']}  {s['start']} -> {s['end']}  iterations={s['iterations_saved']} "
          f"(with trades {s['iterations_with_trades']}), nominal trials={s['nominal_trials']}, "
          f"effective trials={s['effective_trials']}")
    print(f"PBO={s['PBO']:.2f} ({s['gate_pbo']}), WFE={s.get('WF_wfe', float('nan')):.2f} ({s['gate_wfe']}), "
          f"folds={s['WF_n_folds']}, profitable folds={s.get('WF_profitable_fold_share', float('nan')):.2f} "
          f"({s['gate_wf_profitable']}), mean OOS rank={s.get('WF_mean_oos_rank_pct', float('nan')):.2f} ({s['gate_wf_rank']})")
    if not results["verdict"].empty:
        print(results["verdict"].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Run the validation gauntlet on a saved trial store.")
    parser.add_argument("store", help="trial store folder written by the optimizer")
    parser.add_argument("--candidates", nargs="*", type=int, help="Identifiers to judge (default: top-k by Sharpe)")
    parser.add_argument("--holdout-start")
    parser.add_argument("--extra-trials", type=int, default=0)
    parser.add_argument("--open-holdout", action="store_true")
    parser.add_argument("--out", help="output .xlsx (default: <store>/validation.xlsx)")
    args = parser.parse_args()
    config = {"candidates": args.candidates, "holdout_start": args.holdout_start,
              "extra_trials": args.extra_trials, "open_holdout": args.open_holdout}
    run_validation(args.store, config, args.out or os.path.join(args.store, "validation.xlsx"))


if __name__ == "__main__":
    main()
