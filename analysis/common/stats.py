import math
import numpy as np

SEED_NEW = 20261125
N_BOOT, CI = 1000, 0.95

def _q(a, ci=CI):
    lo = (1 - ci) / 2 * 100
    return float(np.percentile(a, lo)), float(np.percentile(a, 100 - lo))

def clopper_pearson(k, n, ci=CI):
    from scipy.stats import beta
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    alpha = 1 - ci
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return k / n, lo, hi

def mean_ci(values, n_boot=N_BOOT, seed=SEED_NEW):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    step = max(1, int(4e7 // max(v.size, 1)))
    for s0 in range(0, n_boot, step):
        s1 = min(n_boot, s0 + step)
        idx = rng.integers(0, v.size, size=(s1 - s0, v.size))
        means[s0:s1] = v[idx].mean(axis=1)
    lo, hi = _q(means)
    return float(v.mean()), lo, hi, int(v.size)

def paired_delta_ci(a, b, n_boot=N_BOOT, seed=SEED_NEW):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    assert a.size == b.size, (a.size, b.size)
    m = ~(np.isnan(a) | np.isnan(b))
    a, b = a[m], b[m]
    if a.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    d = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    lo, hi = _q(d)
    return float(a.mean() - b.mean()), lo, hi, int(a.size)

def unpaired_delta_ci(a, b, n_boot=N_BOOT, seed=SEED_NEW):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
    if a.size == 0 or b.size == 0:
        return float("nan"), float("nan"), float("nan"), 0, 0
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, a.size, size=(n_boot, a.size))
    ib = rng.integers(0, b.size, size=(n_boot, b.size))
    d = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    lo, hi = _q(d)
    return float(a.mean() - b.mean()), lo, hi, int(a.size), int(b.size)

def rate_ratio_ci(post, pre, n_boot=N_BOOT, seed=SEED_NEW):
    a = np.asarray(post, dtype=float); b = np.asarray(pre, dtype=float)
    a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
    if a.size == 0 or b.size == 0 or b.mean() == 0:
        return float("nan"), float("nan"), float("nan"), int(a.size), int(b.size)
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, a.size, size=(n_boot, a.size))
    ib = rng.integers(0, b.size, size=(n_boot, b.size))
    mb = b[ib].mean(axis=1)
    r = np.where(mb != 0, a[ia].mean(axis=1) / np.where(mb == 0, 1, mb), np.nan)
    lo, hi = _q(r[~np.isnan(r)])
    return float(a.mean() / b.mean()), lo, hi, int(a.size), int(b.size)

def mannwhitney_rank_biserial(a, b):
    from scipy.stats import mannwhitneyu
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
    if a.size == 0 or b.size == 0:
        return float("nan"), float("nan"), float("nan")
    U, p = mannwhitneyu(a, b, alternative="two-sided")
    r = 2.0 * U / (a.size * b.size) - 1.0
    return float(U), float(p), float(r)

def _conf_matrix(x, y, labels):
    li = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=float)
    for a, b in zip(x, y):
        m[li[a], li[b]] += 1
    return m

def kappa(x, y, labels, weights="unweighted"):
    m = _conf_matrix(x, y, labels)
    n = m.sum()
    if n == 0:
        return float("nan")
    po_m = m / n
    r = po_m.sum(axis=1); c = po_m.sum(axis=0)
    pe_m = np.outer(r, c)
    k = len(labels)
    if weights == "unweighted":
        w = 1.0 - np.eye(k)
    elif weights == "linear":
        w = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1)
    else:
        raise ValueError(weights)
    num = (w * po_m).sum(); den = (w * pe_m).sum()
    return float(1 - num / den) if den else float("nan")

def gwet_ac1(x, y, labels):
    m = _conf_matrix(x, y, labels)
    n = m.sum()
    if n == 0:
        return float("nan")
    pa = np.trace(m) / n
    pi = (m.sum(axis=1) + m.sum(axis=0)) / (2 * n)
    k = len(labels)
    pe = (pi * (1 - pi)).sum() / (k - 1)
    return float((pa - pe) / (1 - pe)) if pe != 1 else float("nan")

def observed_agreement(x, y):
    x = list(x); y = list(y)
    if not x:
        return float("nan")
    return sum(1 for a, b in zip(x, y) if a == b) / len(x)

def fmt_pct(m, lo, hi, nd=1):
    if m != m:
        return "--"
    return f"{m*100:.{nd}f} [{lo*100:.{nd}f}, {hi*100:.{nd}f}]"

def fmt(m, lo, hi, scale=100, nd=2):
    if m != m:
        return "--"
    return f"{m*scale:.{nd}f} [{lo*scale:.{nd}f}, {hi*scale:.{nd}f}]"
