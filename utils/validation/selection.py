"""Parameter-space and time-based selection diagnostics that work on saved trial results.

- neighbours / neighbourhood_table : is the chosen parameter set on a plateau or a spike?
- walk_forward                     : re-select the best iteration inside each training window and score it on the
                                     following (purged) test window; stitches the out-of-sample results.
"""
import numpy as np
import pandas as pd

from .stats import sharpe


# ----------------------------------------------------------------------------------------------------------------
# Parameter neighbourhood
# ----------------------------------------------------------------------------------------------------------------
def _varying_columns(params):
    return [c for c in params.columns if c != "Identifier" and params[c].astype(str).nunique() > 1]


def _is_switch(values):
    return set(pd.unique(values)) <= {True, False}


def detect_links(params, min_off_rows=2):
    """Find on/off switches and their dependent parameters, from the data alone.

    A boolean column S is a switch for column D when D takes a single value on every row where S is False while D
    varies overall (typical: RSI_1_active=False forces RSI_1_interval='None' and RSI_1_levels=(0, 0), the optimizer
    resets dependents of an inactive feature). Returns {switch: [dependent, ...]} for switches that have dependents.
    """
    cols = _varying_columns(params)
    links = {}
    for s in cols:
        if not _is_switch(params[s]):
            continue
        off = ~params[s].astype(bool).to_numpy()
        if off.sum() < min_off_rows:
            continue
        deps = [d for d in cols if d != s and params.loc[off, d].astype(str).nunique() == 1]
        if deps:
            links[s] = deps
    return links


def _encode_params(params):
    """Integer code per varying parameter; returns (names, codes, is_ordinal)."""
    names, codes, ordinal = [], [], []
    for col in _varying_columns(params):
        values = params[col]
        unique = pd.unique(values)
        is_numeric = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
        order = {v: i for i, v in enumerate(sorted(unique) if is_numeric else sorted(unique, key=str))}
        names.append(col)
        codes.append(values.map(order).to_numpy())
        ordinal.append(is_numeric)
    if not codes:
        return names, np.zeros((len(params), 0), dtype=int), np.zeros(0, dtype=bool)
    return names, np.column_stack(codes), np.array(ordinal)


def neighbours(params, links="auto"):
    """Neighbours of an iteration = iterations one *step* away.

    A step is either
      * a change of one parameter: adjacent grid value for numeric parameters, any other value for boolean or
        categorical ones; or
      * toggling an on/off switch together with all of its dependent parameters (they change as a consequence, so
        RSI_1_active False->True with interval None->2h and levels (0,0)->(50,50) is ONE step).
    Changing two independent parameters, or two dependents at once without toggling their switch, is not a step.

    links: "auto" (detect_links), {} (no links, every column is its own step) or {switch: [dependents]}.
    Returns {Identifier: [Identifier, ...]}.
    """
    ids = params["Identifier"].to_numpy()
    names, codes, ordinal = _encode_params(params)
    out = {ident: [] for ident in ids}
    if codes.shape[1] == 0:
        return out
    if links == "auto":
        links = detect_links(params)
    pos = {n: k for k, n in enumerate(names)}
    groups = [(pos[s], [pos[s]] + [pos[d] for d in deps if d in pos]) for s, deps in links.items() if s in pos]
    groups += [(None, [k]) for k in range(len(names))]
    n, k = codes.shape
    for i in range(n):
        diff = codes != codes[i]
        gap = np.abs(codes - codes[i])
        ok = np.zeros(n, dtype=bool)
        for switch, members in groups:
            member_mask = np.zeros(k, dtype=bool)
            member_mask[members] = True
            outside = diff[:, ~member_mask].any(axis=1)
            inside = diff[:, member_mask]
            if switch is not None:
                toggled = diff[:, switch]
            else:
                toggled = np.zeros(n, dtype=bool)
            single = inside.sum(axis=1) == 1
            which = np.array(members)[inside.argmax(axis=1)]
            adjacent = ~ordinal[which] | (gap[np.arange(n), which] == 1)
            ok |= ~outside & (toggled | (single & adjacent)) & inside.any(axis=1)
        ok[i] = False
        out[ids[i]] = list(ids[ok])
    return out

def neighbourhood_table(params, score, candidates=None, links="auto"):
    """Compare each candidate's score with its parameter-space neighbours (see neighbours() for what a step is).

    score: pd.Series indexed by Identifier (e.g. total R). plateau_ratio = neighbour median / own score.
    """
    nb = neighbours(params, links)
    rows = []
    for ident in (candidates if candidates is not None else params["Identifier"]):
        near = [n for n in nb.get(ident, []) if n in score.index]
        own = score.get(ident, np.nan)
        values = score.loc[near].to_numpy() if near else np.array([])
        rows.append({
            "Identifier": ident,
            "score": own,
            "n_neighbours": len(near),
            "neighbour_median": float(np.median(values)) if values.size else np.nan,
            "neighbour_min": float(values.min()) if values.size else np.nan,
            "neighbour_positive_share": float((values > 0).mean()) if values.size else np.nan,
            "plateau_ratio": float(np.median(values) / own) if values.size and own > 0 else np.nan,
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------
# Walk-forward on stored trials
# ----------------------------------------------------------------------------------------------------------------
def _is_metric(window, metric):
    if metric == "total":
        return window.sum(axis=0)
    mean, sd = window.mean(axis=0), window.std(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = mean / sd
    return out.where(np.isfinite(out), -np.inf)


def walk_forward(pnl, counts, train_days, test_days, purge_days, anchored=False, metric="sharpe", min_trades=30):
    """Select the best iteration in each training window, evaluate it on the next test window.

    pnl, counts: day x Identifier DataFrames (R per day, trades closed per day) on the same business-day index.
    purge_days: calendar days skipped between training and test (use >= the longest trade duration).
    Returns dict(folds=DataFrame, stitched=Series of out-of-sample daily R, summary=dict).
    """
    index = pnl.index
    first, last = index[0], index[-1]
    folds, stitched = [], []
    start = first
    while True:
        train_end = start + pd.Timedelta(days=train_days)
        test_start = train_end + pd.Timedelta(days=purge_days)
        test_end = test_start + pd.Timedelta(days=test_days)
        if test_end > last + pd.Timedelta(days=1):
            break
        train_mask = (index >= (first if anchored else start)) & (index < train_end)
        test_mask = (index >= test_start) & (index < test_end)
        train, test = pnl[train_mask], pnl[test_mask]
        eligible = counts[train_mask].sum(axis=0) >= min_trades
        if eligible.any() and len(test):
            score = _is_metric(train.loc[:, eligible], metric)
            winner = score.idxmax()
            test_total = test.sum(axis=0)
            pool = test_total[eligible]
            oos = test[winner]
            stitched.append(oos)
            folds.append({
                "train_start": train.index[0], "train_end": train.index[-1],
                "test_start": test.index[0], "test_end": test.index[-1],
                "selected": winner, "is_score": float(score[winner]),
                "is_mean_daily_R": float(train[winner].mean()), "oos_mean_daily_R": float(oos.mean()),
                "oos_total_R": float(oos.sum()), "oos_trades": int(counts[test_mask][winner].sum()),
                "oos_rank_pct": float((pool < test_total[winner]).mean() + 0.5 * ((pool == test_total[winner]).mean())),
                "pool_median_oos_R": float(pool.median()),
            })
        start = start + pd.Timedelta(days=test_days)
    folds = pd.DataFrame(folds)
    stitched = pd.concat(stitched) if stitched else pd.Series(dtype=float)
    summary = {"n_folds": int(len(folds))}
    if len(folds):
        is_mean, oos_mean = folds["is_mean_daily_R"].mean(), folds["oos_mean_daily_R"].mean()
        equity = stitched.cumsum()
        summary.update({
            "wfe": float(oos_mean / is_mean) if is_mean > 0 else np.nan,
            "oos_total_R": float(stitched.sum()),
            "oos_sharpe_daily": float(sharpe(stitched.to_numpy())),
            "oos_max_drawdown_R": float((equity - equity.cummax()).min()),
            "profitable_fold_share": float((folds["oos_total_R"] > 0).mean()),
            "mean_oos_rank_pct": float(folds["oos_rank_pct"].mean()),
            "beats_pool_median_share": float((folds["oos_total_R"] > folds["pool_median_oos_R"]).mean()),
            "distinct_selected": int(folds["selected"].nunique()),
        })
    return {"folds": folds, "stitched": stitched, "summary": summary}


def selection_consistency(folds, params, links="auto"):
    """Share of consecutive folds whose selected iterations are identical or parameter-space neighbours."""
    if len(folds) < 2:
        return np.nan
    nb = neighbours(params, links)
    chosen = folds["selected"].tolist()
    hits = sum(1 for a, b in zip(chosen[:-1], chosen[1:]) if a == b or b in nb.get(a, []))
    return hits / (len(chosen) - 1)
