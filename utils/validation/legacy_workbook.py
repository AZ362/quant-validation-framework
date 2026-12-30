"""Back -> forward predictiveness check on an EXISTING optimization workbook (sheet 'OPT_summary_row').

    python -m utils.validation.legacy_workbook <optimization_workbook.xlsx> [--metrics RoMaD Profit_Factor]

For every cross-validation map the workbook holds one back and one forward column per metric. Because the same trades
feed both, this only tells you whether being good on the back part says anything about the forward part:
  * spearman         rank correlation across all iterations (about 0 = the optimisation has no predictive value)
  * winner_fwd_pct   percentile of the back-best iteration on the forward column (0.5 = a coin flip)
  * top10_fwd_median median forward value of the best 10% by back vs the median of all iterations
Selecting from these columns and then looking at the forward numbers is still selection on the forward data: use the
result as a diagnostic of the procedure, not as an out-of-sample estimate.
"""
import argparse
import re

import numpy as np
import pandas as pd
from scipy import stats as sps

DEFAULT_METRICS = ["RoMaD", "Profit_Factor", "Profit($)"]


def back_forward_check(workbook, metrics=None, sheet="OPT_summary_row", min_rows=10):
    df = pd.read_excel(workbook, sheet_name=sheet)
    rows = []
    for metric in metrics or DEFAULT_METRICS:
        pattern = re.compile(rf"^{re.escape(metric)}_(map\d+_[a-z]+)_back$")
        for col in df.columns:
            m = pattern.match(str(col))
            if not m:
                continue
            fwd_col = f"{metric}_{m.group(1)}_forward"
            if fwd_col not in df.columns:
                continue
            pair = df[[col, fwd_col]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if len(pair) < min_rows:
                continue
            back, fwd = pair[col].to_numpy(), pair[fwd_col].to_numpy()
            winner = int(np.argmax(back))
            top = back >= np.quantile(back, 0.9)
            rows.append({
                "map": m.group(1), "metric": metric, "n_iterations": len(pair),
                "spearman": float(sps.spearmanr(back, fwd)[0]),
                "winner_fwd_pct": float((fwd < fwd[winner]).mean() + 0.5 * (fwd == fwd[winner]).mean()),
                "top10_fwd_median": float(np.median(fwd[top])), "all_fwd_median": float(np.median(fwd)),
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("workbook")
    parser.add_argument("--metrics", nargs="*")
    args = parser.parse_args()
    result = back_forward_check(args.workbook, args.metrics)
    print(result.to_string(index=False) if len(result) else "No back/forward column pairs found.")


if __name__ == "__main__":
    main()
