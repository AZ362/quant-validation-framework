# Quant Validation Framework

Strategy-agnostic statistical validation of backtest / optimization results. It answers one question:
**is the best configuration of a parameter search distinguishable from selection bias?**

It works on a *trial store*: the saved trade list of every optimization iteration. Nothing is re-backtested, so
validation can never influence the optimizer, and the same store can be re-judged with different gates.

## Pipeline

| Stage | Question | Method |
|---|---|---|
| 1. Trial accounting | How many independent things did I try? | nominal vs effective trials (return-stream clustering), earlier runs declared as `extra_trials` |
| 2. Selection procedure | Does picking the in-sample best work out of sample? | PBO via CSCV; purged walk-forward re-selection (WFE, profitable folds, OOS rank, selection consistency) |
| 3. Candidate statistics | Is the Sharpe real after deflation? | PSR, Deflated Sharpe Ratio, MinTRL, expectancy, profit factor |
| 4. Candidate robustness | Is it a spike or a plateau? Does it survive friction? | parameter-neighbourhood plateau, block bootstrap, cost / slippage stress |
| 5. Verdict | PASS / WARN / FAIL | configurable gates per metric; holdout opened once and logged |

Gate defaults are conventions from the literature and practice, not laws: calibrate them on your own data
(`DEFAULT_CONFIG["gates"]` in [`utils/validation/gauntlet.py`](utils/validation/gauntlet.py)).

## Quick start

```bash
pip install -r requirements.txt
python examples/demo_synthetic.py          # zero-edge grid vs planted-edge grid
python -m pytest tests -q                  # unit tests
python -m utils.validation.gauntlet <trial_store_folder> --extra-trials 48 --candidates 12 40
```

```python
from utils.validation import run_validation

results = run_validation("path/to/trial_store", {
    "top_k": 8,
    "min_trades": 50,
    "extra_trials": 48,
    "walk_forward": {"train_days": 730, "test_days": 150},
    "bootstrap": {"n": 5000, "block": 3, "seed": 0},
    "cost_pips": [0, 1, 2, 3, 5],
}, output_path="validation.xlsx")
results["verdict"]
```

## Trial store format

A folder with:

- `trades.parquet`: one row per trade: `Identifier, trade_id, entry_date, exit_date, trade_type_, entry_price,
  exit_price, SL_price, profit, commission, reason, Riskamount, size`. R-multiple = `profit / Riskamount`.
- `params.parquet`: one row per iteration: `Identifier` plus one column per parameter.
- `meta.json`: `symbol, interval, start_date, end_date`.

`utils.validation.trial_store.save_trial_store(trades_by_id, params_df, meta, folder)` writes it.

## Does the validator work?

The unit tests run the whole gauntlet on synthetic grids with known ground truth: a grid of zero-edge iterations
must never produce a clean PASS and must show PBO around 0.5, while a grid with a planted edge must rank higher
on DSR and lower on PBO. See [`tests/test_validation.py`](tests/test_validation.py).

## Layout

```
utils/validation/   gauntlet.py (orchestration, gates, report)   stats.py (PSR, DSR, MinTRL, PBO)
                    selection.py (walk-forward, neighbourhood)   robustness.py (bootstrap, cost stress)
                    trial_store.py (persistence, holdout split)  legacy_workbook.py (back/forward check on an Excel export)
tests/              unit tests
examples/           synthetic demo
main.py             entry point and configuration of the research run (see below)
```

## main.py and the backtesting engine

`main.py` is the entry point of the research workflow: it holds the full run configuration (period, splits, strategy
parameters, optimization grid, validation settings) and drives backtest, optimization and validation. The
backtesting engine it calls is **not part of this repository**, so `main.py` exits with a pointer to the standalone
commands above unless the engine is installed next to `utils/validation`. The validation framework itself has no
dependency on the engine.

## References

- Bailey, Borwein, López de Prado, Zhu (2014), *The Probability of Backtest Overfitting*
- Bailey, López de Prado (2014), *The Deflated Sharpe Ratio*
- López de Prado (2018), *Advances in Financial Machine Learning* (purging, walk-forward, trial clustering)

## License

MIT, see [LICENSE](LICENSE). Research code. Nothing here is investment advice.
