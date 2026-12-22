"""Statistical tests of the article.

  python -m analysis.statistics        print the results of the primary hypotheses for the data tables in the folder data, the
                                       main comparison paired by seed and with other thresholds, and the comparisons for longer
                                       training and for separate optimizers of the attention and MLP blocks

The primary hypotheses:
  H1  Under AdamW, freezing attention lowers the number of networks that acquire the degree-4 term.
  H2  The effect of freezing attention depends on the optimizer.
  H3  The learning order is equivalent under two optimizers (three pairs).
  H4  The degree-4 term depends more on the MLP block of layer 1 than on the attention block of layer 1.
  H5  Under Muon, freezing attention raises the number of networks that acquire the highest-degree term with 24 bits
      and with a fifth degree.
"""

import json
import math
import sys
import zlib
from itertools import combinations

import numpy as np
from scipy import stats

from .data import ACQUIRED, OPTS, PAIR, Runs
from .data import BLOCKS as COMP

ALPHA = 0.05
SI_MARGIN = 1.5  # largest difference between mean staircase indices that counts as equivalent
SPACING_MARGIN = math.log(2)  # the same for the logarithm of the ratio t3 / t2
EARLY = 0.10  # largest share of runs that may have learned degree 2 by the first evaluation
THRESHOLDS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45)  # other values for the final correlation of a learned term
BOOT, SEED = 10_000, 146773
PAIRS = (("adamw", "muon"), ("adamw", "sgdm"), ("muon", "sgdm"))


# ------------------------------------------------------------------ proportions


def acquired(runs):
    return sum(r.status == "acquired" for r in runs), len(runs)


def fisher(a, n, b, m):
    return float(stats.fisher_exact([[a, n - a], [b, m - b]])[1])


def wilson(k, n, level=0.95):
    z = stats.norm.ppf(0.5 + level / 2)
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def newcombe(a, n, b, m):
    """Difference b/m - a/n with its hybrid score interval."""
    p, q = a / n, b / m
    (lp, up), (lq, uq) = wilson(a, n), wilson(b, m)
    return q - p, q - p - math.hypot(q - lq, up - p), q - p + math.hypot(uq - q, p - lp)


def holm(ps):
    out, largest = [0.0] * len(ps), 0.0
    for rank, j in enumerate(np.argsort(ps)):
        largest = max(largest, (len(ps) - rank) * ps[j])
        out[j] = min(1.0, largest)
    return out


def _penalized(X, y, m, b):
    eta = X @ b
    mu = 1 / (1 + np.exp(-eta))
    info = X.T @ ((m * mu * (1 - mu))[:, None] * X)
    return float(np.sum(y * eta - m * np.logaddexp(0, eta))) + 0.5 * np.linalg.slogdet(info)[1], mu, info


def firth(X, y, m, zero=()):
    """Logistic regression with Firth's penalty for y successes in m trials per row. Coefficients in `zero` are held at 0.
    Returns the coefficients, the penalized log-likelihood and the covariance matrix."""
    X, y, m = np.asarray(X, float), np.asarray(y, float), np.asarray(m, float)
    free = [j for j in range(X.shape[1]) if j not in zero]
    b = np.zeros(X.shape[1])
    value, mu, info = _penalized(X, y, m, b)
    for _ in range(500):
        h = m * mu * (1 - mu) * np.einsum("ij,jk,ik->i", X, np.linalg.inv(info), X)
        step = np.zeros_like(b)
        step[free] = np.linalg.solve(info[np.ix_(free, free)], (X.T @ (y - m * mu + h * (0.5 - mu)))[free])
        step *= min(1.0, 5.0 / max(np.abs(step).max(), 1e-12))
        while True:
            new = _penalized(X, y, m, b + step)
            if new[0] >= value - 1e-12 or np.abs(step).max() < 1e-10:
                break
            step /= 2
        b, (value, mu, info) = b + step, new
        if np.abs(step).max() < 1e-9:
            break
    return b, value, np.linalg.inv(info)


def firth_test(X, y, m, j):
    """Coefficient j with the statistic and the p-value of its penalized likelihood ratio test (one degree of freedom)."""
    full, null = firth(X, y, m), firth(X, y, m, zero=(j,))
    chi2 = max(0.0, 2 * (full[1] - null[1]))
    return float(full[0][j]), float(chi2), float(stats.chi2.sf(chi2, 1))


def factorial(src):
    """Log-odds of acquiring degree 4: effects of freezing single blocks and their interactions, with 95% intervals."""
    out = {}
    names = ["intercept", *COMP, *("x".join(c) for c in combinations(COMP, 2))]
    for o in PAIR:
        X, y, m = [], [], []
        for _, frozen, runs in sorted(("".join(b for b in COMP if b in f) or "none", f, r) for f, r in src.blocks[o].items()):
            x = [float(b in frozen) for b in COMP]
            X.append([1.0, *x, *(x[i] * x[j] for i, j in combinations(range(4), 2))])
            k, n = acquired(runs)
            y.append(k)
            m.append(n)
        b, _, cov = firth(X, y, m)
        se = 1.96 * np.sqrt(np.diag(cov))
        out[o] = {"log_odds": {n: [float(v), float(v - s), float(v + s)] for n, v, s in zip(names, b, se)}}
    return out


def freezing_test(none, frozen):
    (a, n), (b, m) = acquired(none), acquired(frozen)
    return {"unfrozen": [a, n], "frozen": [b, m], "p": fisher(a, n, b, m), "change": newcombe(a, n, b, m)}


def paired(none, frozen):
    """The same comparison for networks with the same seed: how many lost or gained the term when blocks were frozen."""
    a, b = ({r.seed: float(r.top) for r in runs} for runs in (none, frozen))
    return {
        "seeds": len(a.keys() & b.keys()),
        "lost": sum(a[s] >= ACQUIRED > b[s] for s in a),
        "gained": sum(b[s] >= ACQUIRED > a[s] for s in a),
        "thresholds": {t: [sum(v >= t for v in x.values()) for x in (a, b)] for t in THRESHOLDS},
    }


def further(src):
    """Freezing with 16,000 steps, and unfrozen runs whose attention blocks have another optimizer or Muon rate than the MLP blocks."""
    usual = src.attention_rates[0.02]
    return {
        "16,000 steps": {
            o: {**freezing_test(c["none"], c["attention"]), "paired": paired(c["none"], c["attention"])} for o, c in src.long.items()
        },
        "attention, MLP": {", ".join(k): [*acquired(v), *wilson(*acquired(v))] for k, v in src.by_block.items()},
        "attention rate": {
            x: {
                "acquired": acquired(v),
                "minus usual": newcombe(*acquired(usual), *acquired(v)),
                "p": fisher(*acquired(usual), *acquired(v)),
            }
            for x, v in src.attention_rates.items()
        },
    }


# ------------------------------------------------------------------ equivalence


def welch(x, y):
    """Difference of the means, its standard error and the degrees of freedom."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    return float(x.mean() - y.mean()), math.sqrt(vx + vy), (vx + vy) ** 2 / (vx**2 / (len(x) - 1) + vy**2 / (len(y) - 1))


def tost(x, y, margin):
    """Two one-sided Welch tests: the test with the larger p-value, the difference and its 95% interval."""
    d, se, df = welch(x, y)
    h = stats.t.ppf(0.975, df) * se
    p, t = max((stats.t.sf((d + margin) / se, df), (d + margin) / se), (stats.t.cdf((d - margin) / se, df), (d - margin) / se))
    return {"n": [len(x), len(y)], "t": float(t), "df": float(df), "p": float(p), "diff": d, "ci95": [d - h, d + h]}


def compare_pairs(values, margin):
    """The tests of all three pairs with Holm adjustment. Without a margin only differences and intervals are given."""
    out = {f"{a}-{b}": tost(values[a], values[b], margin or 0.0) for a, b in PAIRS}
    for r, p in zip(out.values(), holm([r["p"] for r in out.values()])):
        r["p_holm"] = p if margin else None
    return out


def order_test(order, fine):
    """H3 for the unfrozen runs of the main setting. The spacing comes from the runs with an evaluation every 5 steps (fine)."""

    def values(f, keep=lambda r: True, runs=order):
        return {o: [v for v in map(f, filter(keep, runs[o])) if v is not None] for o in OPTS}

    def spread(x):
        return {"n": len(x), "mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1))}

    index = values(lambda r: r.si())
    times = {o: [(r.half(2, after=0), r.half(3, after=0)) for r in fine[o] if r.learned(2, 3)] for o in OPTS}
    first = fine["adamw"][0].steps[1]
    early = {o: float(np.mean([t <= first for t, _ in times[o]])) for o in OPTS}
    logs = {o: [math.log(b / a) for a, b in times[o]] for o in OPTS}
    tests, spacing = compare_pairs(index, SI_MARGIN), compare_pairs(logs, SPACING_MARGIN)
    conclusion = {}
    for a, b in PAIRS:
        k = f"{a}-{b}"
        passed = tests[k]["p_holm"] <= ALPHA and spacing[k]["p_holm"] <= ALPHA and max(early[a], early[b]) <= EARLY
        conclusion[k] = "equivalent" if passed else "inconclusive"
    in_order = {}
    for o in OPTS:
        c = [r for r in fine[o] if r.learned(1, 2, 3)]
        k = sum(r.half(1, 0) <= r.half(2, 0) < r.half(3, 0) for r in c)
        in_order[o] = [k, len(c), *wilson(k, len(c))]
    other = {
        "index, four terms": (values(lambda r: r.si(), lambda r: r.learned(1, 2, 3, 4)), SI_MARGIN),
        "index, degrees 1-3": (values(lambda r: r.si((1, 2, 3)), lambda r: r.learned(1, 2, 3)), SI_MARGIN),
        "log index": (values(lambda r: math.log(r.si()) if r.si() else None), math.log(1.5)),
        "log spacing": (logs, math.log(1.5)),
        "rank index": (values(lambda r: r.rank_index()), None),
    }
    if fine is not order:
        other["index, four terms, fine"] = (values(lambda r: r.si(), lambda r: r.learned(1, 2, 3, 4), fine), SI_MARGIN)
    return {
        "index": {o: spread(index[o]) for o in OPTS},
        "index_tests": tests,
        "first_evaluation": first,
        "spacing": {o: {"n": len(logs[o]), "mean": float(np.exp(np.mean(logs[o]))), "early": early[o]} for o in OPTS},
        "spacing_tests": spacing,
        "conclusion": conclusion,
        "in_order": in_order,
        "other_measures": {k: compare_pairs(v, m) for k, (v, m) in other.items()},
    }


# ------------------------------------------------------------------ ablation


def rng_for(label):
    return np.random.default_rng([SEED, zlib.crc32(label.encode())])


def readout(steps, step, how, block, D):
    """One value per degree for a replacement ("none", "mean", "other" or "flipped") of a block."""
    return list(steps[int(step)][how, block or "none"][:D])


def selectivity(runs, ablation, step, how, label="", conds=("a1", "m1")):
    """Selectivity of each block for the highest degree with bootstrap intervals, and the difference between m1 and a1."""
    runs = [r for r in runs if r.id in ablation and step in ablation[r.id]]
    D = runs[0].D
    v = {c: np.array([readout(ablation[r.id], step, how, c, D) for r in runs], float) for c in conds}
    keep = np.all([np.isfinite(x).all(1) for x in v.values()], 0)
    v = {c: x[keep] for c, x in v.items()}
    intact = np.array([readout(ablation[r.id], step, "none", None, D) for r in runs], float)[keep]

    def score(i):
        out = {}
        for c in conds:
            d = np.median(v[c][i], axis=-2)
            if how != "flipped":
                d = np.median(intact[i], axis=-2) - d
            out[c] = d[..., -1] - d[..., :-1].mean(-1)
        if "a1" in out and "m1" in out:
            out["m1 - a1"] = out["m1"] - out["a1"]
        return out

    n = int(keep.sum())
    point, samples = score(np.arange(n)), score(rng_for(label).integers(0, n, (BOOT, n)))
    return {"n": n, **{k: {"point": float(point[k]), "95": [float(q) for q in np.percentile(samples[k], [2.5, 97.5])]} for k in point}}


# ------------------------------------------------------------------ the primary tests


def primary_tests(src):
    c = src.core
    h1, muon = freezing_test(c["adamw"]["none"], c["adamw"]["attention"]), freezing_test(c["muon"]["none"], c["muon"]["attention"])
    y, m = zip(h1["unfrozen"], h1["frozen"], muon["unfrozen"], muon["frozen"])
    log_odds, chi2, p = firth_test([[1, 0, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]], y, m, 3)
    h1["p_holm"], p_holm = holm([h1["p"], p])
    h5 = {
        "24 bits": freezing_test(src.wide["muon"]["none"], src.wide["muon"]["attention"]),
        "fifth degree": freezing_test(src.five["muon"]["none"], src.five["muon"]["attention"]),
    }
    for r, q in zip(h5.values(), holm([r["p"] for r in h5.values()])):
        r["p_holm"] = q
    return {
        "H1": h1,
        "H2": {"log_odds": log_odds, "chi2": chi2, "p": p, "p_holm": p_holm, "muon": muon},
        "H3": order_test(src.order, src.order_fine),
        "H4": {o: selectivity(src.acquirers[o], src.ablation, 4000, "mean", label=f"H4 {o}") for o in PAIR},
        "H5": h5,
    }


if __name__ == "__main__":
    data = Runs(*sys.argv[1:])
    pairs = {o: paired(c["none"], c["attention"]) for o, c in data.core.items()}
    more = further(data) if data.long["muon"]["none"] else {}
    print(json.dumps({**primary_tests(data), "main setting, paired by seed": pairs, **more}, indent=1))
