"""Selection-bias statistics: PSR, DSR, MinTRL, PBO (CSCV), effective number of trials.

References
- Bailey & Lopez de Prado (2012) "The Sharpe Ratio Efficient Frontier", J. Risk
- Bailey & Lopez de Prado (2014) "The Deflated Sharpe Ratio", J. Portfolio Management
- Bailey, Borwein, Lopez de Prado, Zhu (2016) "The Probability of Backtest Overfitting", J. Comput. Finance
- Lopez de Prado & Lewis (2018) "Detection of False Investment Strategies Using Unsupervised Learning"

All Sharpe ratios here are per-period (not annualised); T is the number of periods they were measured on.
"""
from itertools import combinations

import numpy as np
from scipy import stats as sps
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

EULER_GAMMA = 0.5772156649015329


def sharpe(x):
    """Per-period Sharpe of a 1-D array (NaN if fewer than 2 points or zero variance)."""
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return np.nan
    sd = x.std(ddof=1)
    return x.mean() / sd if sd > 0 else np.nan


def psr(sr, sr_benchmark, n_obs, skew=0.0, kurt=3.0):
    """Probabilistic Sharpe Ratio: P(true SR > sr_benchmark) given the observed sr over n_obs periods."""
    if not np.isfinite(sr) or n_obs < 3:
        return np.nan
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    if denom <= 0:
        return np.nan
    return float(sps.norm.cdf((sr - sr_benchmark) * np.sqrt(n_obs - 1) / np.sqrt(denom)))


def expected_max_sharpe(sr_variance, n_trials):
    """Expected maximum Sharpe among n_trials independent trials whose true SR is 0 (SR0 in the DSR paper)."""
    if n_trials < 2 or not np.isfinite(sr_variance) or sr_variance <= 0:
        return 0.0
    return float(np.sqrt(sr_variance) * ((1 - EULER_GAMMA) * sps.norm.ppf(1 - 1.0 / n_trials)
                                         + EULER_GAMMA * sps.norm.ppf(1 - 1.0 / (n_trials * np.e))))


def dsr(x, sr_variance, n_trials):
    """Deflated Sharpe Ratio of return series x, given the cross-trial variance of per-period Sharpes and the
    (effective) number of trials. Returns (dsr, sr_hat, sr0)."""
    x = np.asarray(x, dtype=float)
    sr_hat = sharpe(x)
    if not np.isfinite(sr_hat):
        return np.nan, sr_hat, np.nan
    sr0 = expected_max_sharpe(sr_variance, n_trials)
    value = psr(sr_hat, sr0, x.size, skew=float(sps.skew(x)), kurt=float(sps.kurtosis(x, fisher=False)))
    return value, sr_hat, sr0


def min_track_record_length(x, sr_benchmark=0.0, confidence=0.95):
    """Minimum number of periods for the observed Sharpe to exceed sr_benchmark at the given confidence."""
    x = np.asarray(x, dtype=float)
    sr_hat = sharpe(x)
    if not np.isfinite(sr_hat) or sr_hat <= sr_benchmark:
        return np.inf
    skew, kurt = float(sps.skew(x)), float(sps.kurtosis(x, fisher=False))
    z = sps.norm.ppf(confidence)
    return float(1 + (1 - skew * sr_hat + (kurt - 1) / 4.0 * sr_hat ** 2) * (z / (sr_hat - sr_benchmark)) ** 2)


def effective_trials(pnl, corr_threshold=0.7):
    """Estimate the number of effectively independent trials by clustering trial return streams.

    Average-linkage clustering on d = sqrt(0.5 * (1 - rho)); trials with rho above corr_threshold end up in the same
    cluster. Constant (no-trade) columns are ignored. Returns (n_effective, n_active).
    """
    values = np.asarray(pnl, dtype=float)
    active = values.std(axis=0) > 0
    values = values[:, active]
    n_active = values.shape[1]
    if n_active < 2:
        return max(n_active, 1), n_active
    rho = np.nan_to_num(np.corrcoef(values, rowvar=False), nan=0.0)
    dist = np.sqrt(np.clip(0.5 * (1.0 - rho), 0.0, None))
    np.fill_diagonal(dist, 0.0)
    tree = linkage(squareform(dist, checks=False), method="average")
    cut = np.sqrt(0.5 * (1.0 - corr_threshold))
    return int(fcluster(tree, t=cut, criterion="distance").max()), n_active


def _block_stats(pnl, n_blocks):
    t = pnl.shape[0]
    edges = np.linspace(0, t, n_blocks + 1).astype(int)
    count = np.diff(edges).astype(float)
    sums = np.stack([pnl[a:b].sum(axis=0) for a, b in zip(edges[:-1], edges[1:])])
    sumsq = np.stack([(pnl[a:b] ** 2).sum(axis=0) for a, b in zip(edges[:-1], edges[1:])])
    return count, sums, sumsq


def _sharpe_from_moments(n, s, ss):
    mean = s / n
    var = (ss - n * mean ** 2) / max(n - 1, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = mean / np.sqrt(var)
    out[~np.isfinite(out)] = -np.inf
    return out


def pbo_cscv(pnl, n_blocks=16, max_combinations=20000, seed=0, chunk=512):
    """Probability of Backtest Overfitting via Combinatorial Symmetric Cross-Validation.

    pnl: array (T periods x N trials) of per-period returns. Time is cut into n_blocks equal blocks; for every
    choice of n_blocks/2 blocks as in-sample, the trial with the best in-sample Sharpe is ranked out of sample.
    Returns dict with pbo, logits, oos_rank (relative rank of the IS winner, close to 1 = best), is_perf/oos_perf
    of the winners, prob_oos_loss and the number of combinations used.
    """
    pnl = np.nan_to_num(np.asarray(pnl, dtype=float))
    n_trials = pnl.shape[1]
    if n_blocks % 2:
        n_blocks -= 1
    empty = {"pbo": np.nan, "n_combinations": 0, "n_trials": n_trials, "logits": np.array([]),
             "oos_rank": np.array([]), "is_perf": np.array([]), "oos_perf": np.array([]),
             "prob_oos_loss": np.nan}
    if n_trials < 2 or pnl.shape[0] < n_blocks * 2:
        return empty

    count, sums, sumsq = _block_stats(pnl, n_blocks)
    all_combos = list(combinations(range(n_blocks), n_blocks // 2))
    if len(all_combos) > max_combinations:
        rng = np.random.default_rng(seed)
        all_combos = [all_combos[i] for i in rng.choice(len(all_combos), max_combinations, replace=False)]
    combos = np.array(all_combos)
    mask = np.zeros((len(combos), n_blocks), dtype=bool)
    mask[np.arange(len(combos))[:, None], combos] = True

    total_n, total_s, total_ss = count.sum(), sums.sum(axis=0), sumsq.sum(axis=0)
    logits, ranks, is_perf, oos_perf = [], [], [], []
    for lo in range(0, len(combos), chunk):
        m = mask[lo:lo + chunk].astype(float)                      # c x B
        n_is = m @ count                                            # c
        s_is, ss_is = m @ sums, m @ sumsq                           # c x N
        sr_is = np.stack([_sharpe_from_moments(n_is[i], s_is[i], ss_is[i]) for i in range(len(m))])
        sr_oos = np.stack([_sharpe_from_moments(total_n - n_is[i], total_s - s_is[i], total_ss - ss_is[i])
                           for i in range(len(m))])
        winner = np.argmax(sr_is, axis=1)
        w_oos = sr_oos[np.arange(len(m)), winner]
        less = (sr_oos < w_oos[:, None]).sum(axis=1)
        equal = (sr_oos == w_oos[:, None]).sum(axis=1)
        rank = less + 1 + 0.5 * (equal - 1)                         # mid-rank: 1 = worst, N = best
        w = rank / (n_trials + 1)
        logits.append(np.log(w / (1 - w)))
        ranks.append(w)
        is_perf.append(sr_is[np.arange(len(m)), winner])
        oos_perf.append(w_oos)

    logits, ranks = np.concatenate(logits), np.concatenate(ranks)
    is_perf, oos_perf = np.concatenate(is_perf), np.concatenate(oos_perf)
    finite = np.isfinite(oos_perf)
    return {
        "pbo": float(np.mean(logits <= 0)),
        "n_combinations": int(len(combos)),
        "n_trials": int(n_trials),
        "logits": logits,
        "oos_rank": ranks,
        "is_perf": is_perf,
        "oos_perf": oos_perf,
        "prob_oos_loss": float(np.mean(oos_perf[finite] < 0)) if finite.any() else np.nan,
    }
