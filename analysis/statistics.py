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

import numpy as np
from scipy import stats

from .data import ACQUIRED, OPTS, PAIR, PARTS, TWO, Runs

ALPHA = 0.05
SI_MARGIN = 1.5  # largest difference between mean staircase indices that counts as equivalent
SPACING_MARGIN = math.log(2)  # the same for the logarithm of the ratio t3 / t2
EARLY = 0.10  # largest share of runs that may have learned degree 2 by the first evaluation
THRESHOLDS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45)  # other values for the final correlation of a learned term
BOOT, SEED = 10_000, 1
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


# ------------------------------------------------------------------ attention trained in part or for a part of the time


def later(runs, others, label):
    """Median step at which copying emerges in the runs divided by the median of the others, with a bootstrap 95% interval. Runs without
    copying count as later than all evaluations."""
    x, y = (np.array([np.inf if r.emergence is None else r.emergence for r in c], float) for c in (runs, others))
    g = rng_for(label)
    q = np.median(g.choice(x, (BOOT, len(x))), 1) / np.median(g.choice(y, (BOOT, len(y))), 1)
    return (float(np.median(x) / np.median(y)), *map(float, np.percentile(q[~np.isnan(q)], [2.5, 97.5], method="nearest")))


def trend(counts, sizes):
    """Cochran-Armitage test for a trend of proportions over ordered groups with the scores 0, 1, 2, ..."""
    k, n = np.asarray(counts, float), np.asarray(sizes, float)
    x, p = np.arange(len(k)), k.sum() / n.sum()
    z = (x * (k - n * p)).sum() / math.sqrt(p * (1 - p) * ((x * x * n).sum() - (x * n).sum() ** 2 / n.sum()))
    return float(z), float(2 * stats.norm.sf(abs(z)))


def schedule(src):
    """Freezing one half of attention, or training attention only up to or from a step."""
    out = {"parts": {}, "timing": {}}
    for o in PAIR:
        out["parts"][o] = {a: freezing_test(src.parts[o]["none"], src.parts[o][a]) for a in (*PARTS, "attention")}
        out["timing"][o] = {}
        for how, cells in src.timing[o].items():
            n = {t: acquired(runs) for t, runs in cells.items()}
            z, p = trend(*zip(*n.values()))
            out["timing"][o][how] = {"acquired": {t: [*v, *wilson(*v)] for t, v in n.items()}, "z": z, "p": p}
    return out


def reset(src, at=4000):
    """Attention that returns to its initial weights after `at` steps, against the same networks with trained attention: networks without
    the degree-4 term at that step that have it at the end, networks that lose it, and exact McNemar tests for the former."""
    out = {}
    for o, arms in src.reset.items():
        runs = [dict(zip(arms, r)) for r in zip(*arms.values())]
        assert all(len({r.seed for r in x.values()}) == 1 for x in runs)
        n = runs[0]["trained"].steps.index(at)
        same = [all(np.array_equal(x["trained"].rho[k][: n + 1], r.rho[k][: n + 1]) for r in x.values() for k in r.degrees) for x in runs]
        lacking = [{a: bool(r.top >= ACQUIRED) for a, r in x.items()} for x in runs if abs(x["trained"].rho[4][n]) < ACQUIRED]
        having = [{a: bool(r.top >= ACQUIRED) for a, r in x.items()} for x in runs if abs(x["trained"].rho[4][n]) >= ACQUIRED]
        tests = {}
        for a in ("trained", "kept"):
            more, fewer = sum(x["initial"] and not x[a] for x in lacking), sum(x[a] and not x["initial"] for x in lacking)
            tests[a] = {"only after the reset": more, "only without it": fewer, "p": float(stats.binomtest(more, more + fewer).pvalue) if more + fewer else 1.0}
        for t, p in zip(tests.values(), holm([t["p"] for t in tests.values()])):
            t["p_holm"] = p
        out[o] = {
            "same networks up to the reset": [sum(same), len(same)],
            "acquired later": {a: [sum(x[a] for x in lacking), len(lacking)] for a in arms},
            "still acquired": {a: [sum(x[a] for x in having), len(having)] for a in arms},
            "against the reset": tests,
        }
    return out


def weak(src):
    """Frozen attention that attends less to one bit of the degree-4 term."""
    n = {x: acquired(runs) for x, runs in src.weak.items()}
    z, p = trend(*zip(*n.values()))
    first = {x: [src.shares[r.id][4].iloc[0].min() for r in runs if r.id in src.shares] for x, runs in src.weak.items()}
    share = {x: float(np.median(v)) for x, v in first.items() if v}
    return {"acquired": {x: [*v, *wilson(*v)] for x, v in n.items()}, "z": z, "p": p, "median share of the bit at the start": share}


def input_length(src):
    """Freezing attention with and without the six input bits that belong to no term, and the interaction of the two (Firth's regression)."""
    out = {}
    for o in PAIR:
        cells = [(src.core[o], 0.0), (src.relevant[o], 1.0)]
        rows = [([1.0, a, b, a * b], *acquired(c[arm])) for c, b in cells for arm, a in (("none", 0.0), ("attention", 1.0))]
        X, k, n = (list(v) for v in zip(*rows))
        b, chi2, p = firth_test(X, k, n, 3)
        out[o] = {**freezing_test(cells[1][0]["none"], cells[1][0]["attention"]), "interaction": {"log_odds": b, "chi2": chi2, "p": p}}
    return out


def copying(src):
    """Copying with frozen blocks: runs that reach a score of 0.5, and the median first step at which they do relative to unfrozen runs."""
    none, out = src.induction["none"], {}
    for a in ("attention", "mlp"):
        for L, cells in src.induction[a].items():
            for o, runs in cells.items():
                label = f"copying {a} {L} {o}"
                out[f"{a}, {L} tokens, {o}"] = {"reached": [sum(r.emergence is not None for r in runs), len(runs)], "ratio": later(runs, none[L][o], label)}
    return out


def bits(src, runs, early=200, limits=(0.0003, 0.01)):
    """How many of the four bits of the degree-4 term reach the MLP blocks; the positions to which the heads of layers 0 and 1 attend, and the
    share of the strongest bit before the first MLP block, at the start, early and at the end. The numbers of networks with four visible bits
    at the end are also given for other limits of visibility, and the failed networks are counted by the number of bits they lack at the end."""
    seen = {r.id: 4 * src.seen(r) for r in runs}
    first = {r.id: next((t for t, v in zip(r.steps, abs(r.rho[4])) if v >= ACQUIRED), math.inf) for r in runs}
    kept = [all(v == 4 for t, v in seen[r.id].items() if t < first[r.id]) for r in runs]
    groups = {how: [r for r in runs if r.status == how] for how in ("acquired", "partial", "failed")}
    when = {"start": 0, "early": early, "end": seen[runs[0].id].index[-1]}
    attended = {k: np.median([src.attended[r.id].loc[s] for r in runs], axis=0) for k, s in when.items()}
    return {
        "median visible early": float(np.median([seen[r.id][early] for r in runs])),
        "all visible until learned": [sum(kept), len(kept)],
        "all visible at the end": {how: [sum(bool(seen[r.id].iloc[-1] == 4) for r in x), len(x)] for how, x in groups.items()},
        "failed networks without 0 to 4 bits at the end": [sum(bool(seen[r.id].iloc[-1] == 4 - n) for r in groups["failed"]) for n in range(5)],
        "other limits": {x: {how: sum(bool(src.shares[r.id][4].iloc[-1].min() >= x) for r in g) for how, g in groups.items()} for x in limits},
        "attended positions": {k: x.round(3).tolist() for k, x in attended.items()},
        "strongest bit, layer 0": {k: float(np.median([src.strongest[r.id][s] for r in runs])) for k, s in when.items()},
    }


def initial_weights(src):
    """Freezing attention when the initial query and key weights are multiplied by a factor, and the bits that reach the MLP blocks. For
    factor 1 these come from the networks with new seeds."""
    new, out = src.replication, {}
    for o in PAIR:
        usual = {a: [r for r in src.core[o][a] if r.seed < 45] for a in TWO}
        cells = {1: (usual, {"none": new.order[o], "attention": new.core[o]["attention"]}), **{x: (c, c) for x, c in src.scales[o].items()}}
        out[o] = {x: {**freezing_test(c["none"], c["attention"]), "bits": {a: bits(src, inner[a]) for a in TWO}} for x, (c, inner) in cells.items()}
    return out


def visible(src, step=700):
    """The bits that reach the MLP blocks, and what they say about the outcome."""
    new = src.replication
    out = {(o, "none"): bits(src, new.order[o]) for o in OPTS}
    out |= {(o, "attention"): bits(src, (new if o in PAIR else src).core[o]["attention"]) for o in OPTS}
    out |= {(o, a): bits(src, src.parts[o][a]) for o in PAIR for a in PARTS}
    tests = {}
    for o in PAIR:
        open_ = [r for r in new.order[o] if abs(r.rho[4][r.steps.index(step)]) < 0.1]
        x = np.array([src.shares[r.id][4].min(axis=1)[step] for r in open_])  # the weakest of the four bits
        y = np.array([r.status == "acquired" for r in open_])
        u = stats.mannwhitneyu(x[y], x[~y])
        tests[o] = {"runs": [int(y.sum()), int((~y).sum())], "auc": float(u.statistic / y.sum() / (~y).sum()), "p": float(u.pvalue)}
    for r, p in zip(tests.values(), holm([r["p"] for r in tests.values()])):
        r["p_holm"] = p
    return {**{", ".join(k): v for k, v in out.items()}, "weakest bit and outcome": tests}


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
    more = {
        "new seeds": primary_tests(data.replication),
        "attention in part": schedule(data),
        "reset": reset(data),
        "one weak bit": weak(data),
        "initial query and key weights": initial_weights(data),
        "10 bits": input_length(data),
        "copying": copying(data),
        "bits": visible(data),
    }
    print(json.dumps({**primary_tests(data), "main setting, paired by seed": pairs, **further(data), **more}, indent=1))
