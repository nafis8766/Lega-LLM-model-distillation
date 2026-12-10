"""Paired statistics in the form the paper already uses:
mean difference with a 95% t-interval, wins/losses/ties, Wilcoxon signed-rank."""
import math
import statistics

EPS = 1e-12


def wilcoxon_z(diffs):
    """Normal-approximation z for the Wilcoxon signed-rank test (zeros dropped, tie-corrected)."""
    d = [x for x in diffs if abs(x) > EPS]
    n = len(d)
    if n == 0:
        return float("nan")
    absd = sorted((abs(x), i) for i, x in enumerate(d))
    ranks = [0.0] * n
    tie_term = 0.0
    j = 0
    while j < n:
        k = j
        while k + 1 < n and abs(absd[k + 1][0] - absd[j][0]) <= EPS:
            k += 1
        avg = (j + k + 2) / 2.0
        t = k - j + 1
        tie_term += t ** 3 - t
        for m in range(j, k + 1):
            ranks[absd[m][1]] = avg
        j = k + 1
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    mu = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_term / 48.0
    return (w_plus - mu) / math.sqrt(var) if var > 0 else float("nan")


def paired(a, b):
    """a, b: equal-length lists of per-question scores for system A and system B."""
    n = len(a)
    d = [x - y for x, y in zip(a, b)]
    res = {"n": n, "mean_a": _mean(a), "mean_b": _mean(b), "diff": _mean(d),
           "ci_low": float("nan"), "ci_high": float("nan"),
           "wins": sum(x > EPS for x in d), "losses": sum(x < -EPS for x in d),
           "ties": sum(abs(x) <= EPS for x in d), "wilcoxon_p": float("nan"),
           "wilcoxon_z": wilcoxon_z(d)}
    if n > 1:
        from scipy import stats
        sd = statistics.stdev(d)
        half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
        res["ci_low"], res["ci_high"] = res["diff"] - half, res["diff"] + half
        nz = [x for x in d if abs(x) > EPS]
        if nz:
            res["wilcoxon_p"] = float(stats.wilcoxon(nz).pvalue)
    return res


def cohen_kappa(x, y):
    """Binary labels (0/1) from two annotators."""
    n = len(x)
    if n == 0:
        return float("nan")
    po = sum(1 for a, b in zip(x, y) if a == b) / n
    pa1, pb1 = sum(x) / n, sum(y) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def _mean(v):
    return sum(v) / len(v) if v else float("nan")


def describe(v):
    v = [x for x in v if x is not None]
    if not v:
        return {"n": 0}
    s = sorted(v)
    q = lambda p: s[min(len(s) - 1, int(round(p * (len(s) - 1))))]
    return {"n": len(v), "mean": _mean(v), "sd": statistics.stdev(v) if len(v) > 1 else 0.0,
            "min": s[0], "p10": q(0.10), "median": q(0.5), "p90": q(0.90), "max": s[-1]}
