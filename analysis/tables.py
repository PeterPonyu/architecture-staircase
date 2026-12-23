"""Values of the tables of the article.

  python -m analysis.tables

Reads the data tables from the folder data (option --data) and writes one file per table, table_data/table5.csv, to the folder
output (option --out).
"""

import argparse
import csv
import itertools
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import data as D
from . import statistics as AN

NAME = {"adamw": "AdamW", "muon": "Muon", "sgdm": "SGDM"}
COUNTS = "acquired/partial/failed"
EMPTY = "-"  # does not apply


# ------------------------------------------------------------------ cells


def num(x, d=2):
    s = f"{x:.{d}f}"
    return s.lstrip("-") if float(s) == 0 else s


def pval(p):
    """Two significant digits; powers of ten below 0.001."""
    if p > 0.995:
        return "1"
    if p >= 0.001:
        return f"{p:.{1 - math.floor(math.log10(p))}f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m}e{int(e)}"


def span(lo, hi, d=2):
    return f"[{num(lo, d)}, {num(hi, d)}]"


def signed(x, d=0):
    s = num(x, d)
    return s if float(s) <= 0 else "+" + s


def t_df(r):
    return f"{num(r['t'], 1)} ({r['df']:.0f})"


def mean_sd(v, d=2):
    v = np.asarray([x for x in v if x is not None], float)
    return f"{num(v.mean(), d)} ({num(v.std(ddof=1), d)})" if len(v) > 1 else num(v.mean(), d) if len(v) else EMPTY


def acquired(runs):
    return sum(r.status == "acquired" for r in runs)


def counts(runs):
    c = Counter(r.status for r in runs)
    return f"{c['acquired']}/{c['partial']}/{c['failed']}"


def seeds(runs):
    s = sorted({r.seed for r in runs})
    parts, start = [], s[0]
    for a, b in zip(s, s[1:] + [None]):
        if b != a + 1:
            parts.append(f"{start}-{a}" if a != start else f"{a}")
            start = b
    return ", ".join(parts)


# ------------------------------------------------------------------ targets, networks and sets of runs


def distribution(weights):
    """Values of a sum of independent +1 or -1 terms with these weights, and their probabilities."""
    c = Counter()
    for s in itertools.product((-1, 1), repeat=len(weights)):
        c[sum(Fraction(w) * x for w, x in zip(weights, s))] += Fraction(1, 2 ** len(weights))
    return sorted(c.items())


def targets(R, res):
    rows = []
    for name, degrees, n in (("Main target", "1, 2, 3, 4", 4), ("With a fifth degree", "1, 2, 3, 4, 5", 5), ("Gapped", "1, 3, 4", 3), ("Single term", "3", 1)):
        v = distribution([1] * n)
        shares = ", ".join(f"{math.floor(1e4 * float(p) + 0.5) / 100:g}" for _, p in v)
        rows.append([name, degrees, "1", ", ".join(num(float(x), 0) for x, _ in v), shares])
    for name, label, w, d in (
        ("Decaying", "1/2, 1/4, 1/8, 1/16", [Fraction(1, 2**k) for k in range(1, 5)], 2),
        ("Growing", "2, 4, 8, 16", [2**k for k in range(1, 5)], 0),
    ):
        v = distribution(w)
        assert len(v) == 16 and all(p == Fraction(1, 16) for _, p in v)
        rows.append([name, "1, 2, 3, 4", label, f"16 values, {num(float(v[0][0]), d)} to {num(float(v[-1][0]), d)}", "6.25 each"])
    return ["Target", "Degrees", "Weights", "Values", "Share of inputs (%)"], rows


def parameters(R, res):
    """Trained parameters of the three network sizes, checked against the numbers that the runs report."""
    cells, sizes = ((R.core, 16, 128, 2), (R.deep, 16, 128, 4), (R.wide, 24, 256, 2)), []
    for runs, length, d, layers in cells:
        rest = 3 * d + (length + 1) * d + 3 * d + (2 * layers + 1) * 2 * d  # embeddings, output matrix, layer normalizations
        a, m = layers * 4 * d * d, layers * 8 * d * d
        sizes.append((rest, a, m))
        for o in D.PAIR:
            for frozen, fixed in (("none", 0), ("attention", a), ("mlp", m)):
                assert {x.parameters for x in runs[o][frozen]} == {(rest + a + m - fixed, fixed)}
    assert {x.parameters[0] for x in R.blocks["adamw"][frozenset(D.BLOCKS)]} == {sizes[0][0]}
    rows = [
        ["Unfrozen", "none", *(f"{r + a + m:,}" for r, a, m in sizes)],
        ["Attention frozen", "QKV and output matrices of every attention block", *(f"{r + m:,}" for r, a, m in sizes)],
        ["MLP frozen", "both matrices of every MLP block", *(f"{r + a:,}" for r, a, m in sizes)],
        ["All blocks frozen", "all of the above", f"{sizes[0][0]:,}", EMPTY, EMPTY],
    ]
    return ["Condition", "Frozen weight matrices", "Two layers, width 128", "Four layers, width 128", "Two layers, width 256"], rows


def sets(R, res):
    both, every, fz, attn = "AdamW, Muon", "all three", "attention, MLP", "attention"
    main = ("16", "128", "2", "4,000")
    rows = [
        ("Main setting", *main, every, fz, "60", "Unfrozen runs evaluated every 5 steps; for the first networks in separate runs"),
        ("Main setting, new seeds", *main, every, attn, "60", "Attention frozen under AdamW and Muon"),
        ("Longer training", "16", "128", "2", "16,000", every, attn, "30", ""),
        ("Optimizer by block", *main, both, "none", "60")
        + (
            "Optimizers of the attention and the MLP blocks: AdamW and Muon, Muon and AdamW, and Muon with a rate of 0.002 or 0.006 for "
            "attention and of 0.02 for the MLP blocks",
        ),
        ("Parts of attention", *main, both, "part of attention", "60")
        + ("Queries and keys, values and output matrix, or three of the four heads of every attention block",),
        ("Timing", *main, both, "part of the time", "30", "Attention trained only up to one of six steps or only from one of four steps on"),
        ("Reset", "16", "128", "2", "8,000", both, "part of the time", "30")
        + ("Attention returned to its initial weights after 4,000 steps, or kept unchanged from then on",),
        ("All combinations of blocks", *main, both, "one to four blocks", "30", ""),
        ("One weak bit", *main, "Muon", attn, "30", "Attention to one bit of the degree-4 term multiplied by 0.3, 0.1, 0.03 or 0.01"),
        ("Held-out inputs", *main, both, attn, "30", ""),
        ("Weight decay", *main, both, attn, "30", "0.1 under AdamW, and 0.01 for all weights in Muon runs"),
        ("Rate schedule", *main, both, attn, "30", "Warm-up over 200 steps, then cosine decay to zero"),
        ("AdamW rate", *main, "AdamW", attn, "40", "Rates 0.002 and 0.004"),
        ("Muon rate", *main, "Muon", attn, "30", "Rates 0.01 and 0.04"),
        ("AdamW rate in Muon runs", *main, "Muon", attn, "30", "Rates 0.0003 and 0.003 for the parameters that AdamW updates"),
        ("SGDM rate", *main, "SGDM", "none", "10", "Rates 0.05 and 0.1"),
        ("Initial query and key weights", *main, both, attn, "30", "Initial query and key weights multiplied by 2, 4 or 8"),
        ("Four layers", "16", "128", "4", "4,000", both, fz, "30", ""),
        ("10 bits, all relevant", "10", "128", "2", "4,000", both, attn, "60", ""),
        ("24 bits, width 256", "24", "256", "2", "4,000", both, fz, "30")
        + ("Muon with frozen or unfrozen attention: 15, and 30 with new seeds. Frozen MLP blocks: 38",),
        ("Fifth degree", *main, both, fz, "45", "Muon with frozen or unfrozen attention: 25, and 50 with new seeds"),
        ("Repeated seeds", *main, both, "none", "10 x 4", ""),
        ("Ablation, other seeds", *main, both, "none", "15", "Muon rate 0.01"),
        ("One layer", "16", "128", "1", "16,000", both, "none", "30", ""),
        ("One or two layers, 24 bits", "24", "256", "1, 2", "8,000", both, "none", "3", ""),
        ("Other widths", "16", "64, 256, 512", "2", "4,000", "AdamW", "none", "8, 5, 5", ""),
        ("Length, width and depth", "16, 24, 32", "256, 512", "2, 4", "4,000", both, "none", "5, 3", "8,000 steps with 32 bits"),
        ("Three other targets", *main, every, "none", "15", ""),
        ("Single term", *main, every, "none", "5", ""),
    ]
    return ["Set", "Bits", "Width", "Layers", "Steps", "Optimizers", "Frozen", "Runs per condition", "Note"], rows


# ------------------------------------------------------------------ frozen blocks


def title(setting):
    s = setting.replace("×", "x")
    return s if s[0].isdigit() else s[0].upper() + s[1:]


def comparison(o, setting, frozen, a, b):
    ka, kb, n = acquired(a), acquired(b), len(a)
    assert len(a) == len(b), (setting, len(a), len(b))
    d, lo, hi = AN.newcombe(ka, n, kb, n)
    change = f"{signed(100 * d)} {span(100 * lo, 100 * hi, 0)}"
    return [NAME[o], setting, frozen, str(n), counts(a), counts(b), change, pval(AN.fisher(ka, n, kb, n))]


def freezing(R, res):
    rows = []
    for o in D.PAIR:
        for s, cell in R.settings[o]:
            rows.append(comparison(o, title(s), "attention", cell["none"], cell["attention"]))
            if s == "main setting, new seeds":
                rows.append(comparison(o, "16,000 steps", "attention", R.long[o]["none"], R.long[o]["attention"]))
        for s, cell in (("Main setting", R.core), ("Four layers", R.deep), ("24 bits, width 256", R.wide), ("Fifth degree", R.five)):
            rows.append(comparison(o, s, "MLP", D.matched(cell[o]), cell[o]["mlp"]))
    c = R.core["sgdm"]
    third = {a: [SimpleNamespace(status=D.outcome(abs(r.rho[3][-1]))) for r in runs] for a, runs in c.items()}
    rows += [
        comparison("sgdm", "Main setting", "attention", c["none"], c["attention"]),
        comparison("sgdm", "Main setting, degree 3", "attention", third["none"], third["attention"]),
        comparison("sgdm", "16,000 steps", "attention", R.long["sgdm"]["none"], R.long["sgdm"]["attention"]),
        comparison("sgdm", "Main setting", "MLP", c["none"], c["mlp"]),
        comparison("sgdm", "Main setting, degree 3", "MLP", third["none"], third["mlp"]),
    ]
    return ["Optimizer", "Setting", "Frozen", "n", f"Unfrozen: {COUNTS}", f"Frozen: {COUNTS}", "Change (points) and 95% interval", "p"], rows


def condition(setting, frozen, runs, pilot=False):
    order = [r.rank_index() for r in runs]
    values = (mean_sd(v) for v in ([r.top for r in runs], [r.fit for r in runs if r.finite], order))
    in_order = sum(x is not None and x > 0.999 for x in order)
    return [setting, frozen, seeds(runs), counts(runs), *values, str(in_order), "yes" if pilot else "no"]


FROZEN = {"none": "none", "attention": "attention", "mlp": "MLP", "pattern": "Q and K", "content": "V and O", "heads3": "three heads"}


def conditions(R, o):
    """All conditions under one optimizer, and then its pilot runs."""
    p = "SGDM, " if o == "sgdm" else ""
    cells = [
        (title(p + "main setting"), R.core[o]),
        (f"{p}new seeds" if p else "Main setting, new seeds", R.replication.core.get(o) or {"none": R.replication.order[o]}),
        (f"{p}16,000 steps", R.long[o]),
    ]
    if o in D.PAIR:
        other = {"adamw": "muon", "muon": "adamw"}[o]
        cells.append(("Parts of attention", {a: R.parts[o][a] for a in D.PARTS}))
        if o == "muon":
            cells += [(f"One weak bit, {x:g}", {"attention": runs}) for x, runs in R.weak.items() if x < 1]
            cells += [(f"Attention rate {x:g}", {"none": R.attention_rates[x]}) for x in (0.002, 0.006)]
        cells.append((f"Attention with {NAME[other]}", {"none": R.by_block[other, o]}))
        cells += [("Held-out inputs", R.frozen("held_out", D.TWO, optimizer=o)), ("Weight decay", R.decay[o]), ("Rate schedule", R.cosine[o])]
        cells += [(f"Rate {x:g}", c) for x, c in R.rates[o].items()]
        if o == "muon":
            cells += [(f"AdamW rate {x:g}", c) for x, c in R.group_rates.items()]
        cells += [(f"Initial Q, K x {x}", c) for x, c in R.scales[o].items()]
        cells += [("Four layers", R.deep[o]), ("10 bits, all relevant", R.relevant[o]), ("24 bits, width 256", R.wide[o])]
        if o == "muon":
            cells.append(("24 bits, new seeds", R.replication.wide[o]))
        cells.append(("Fifth degree", R.five[o]))
        if o == "muon":
            cells.append(("Fifth degree, new seeds", R.replication.five[o]))
    rows = []
    for s, cell in cells:
        rows += [condition(s, name, cell[a]) for a, name in FROZEN.items() if a in cell]
        if o in D.PAIR and s == {"adamw": "Main setting", "muon": "Rate 0.01"}[o]:
            rows.append(condition(s, "none", R.other_seeds[o]))
    if o == "sgdm":
        rows += [condition(f"SGDM, rate {x:g}", "none", runs) for x, runs in R.sgdm_rates.items()]
    for s, cell in R.pilots[o]:
        rows += [condition(s, name, cell[a], pilot=True) for a, name in FROZEN.items() if a in cell]
    return rows


CONDITIONS = ["Setting", "Frozen", "Seeds", COUNTS.capitalize(), "Highest degree: mean (SD)", "Fit: mean (SD)", "Rank index: mean (SD)"]
CONDITIONS += ["In order", "Pilot runs"]


def conditions_adamw(R, res):
    return CONDITIONS, conditions(R, "adamw") + conditions(R, "sgdm")


def conditions_muon(R, res):
    return CONDITIONS, conditions(R, "muon")


BLOCKS = {  # in the order of the figure: attention trained, frozen in layer 0, in layer 1 and in both layers
    "": "none",
    "m0": "layer-0 MLP",
    "m1": "layer-1 MLP",
    "m0 m1": "both MLP blocks",
    "a0": "layer-0 attention",
    "a0 m0": "both blocks of layer 0",
    "a0 m1": "layer-0 attention and layer-1 MLP",
    "a0 m0 m1": "all but layer-1 attention",
    "a1": "layer-1 attention",
    "a1 m0": "layer-1 attention and layer-0 MLP",
    "a1 m1": "both blocks of layer 1",
    "a1 m0 m1": "all but layer-0 attention",
    "a0 a1": "both attention blocks",
    "a0 a1 m0": "all but layer-1 MLP",
    "a0 a1 m1": "all but layer-0 MLP",
    "a0 a1 m0 m1": "all",
}


def combinations(R, res):
    groups = (R.blocks["adamw"], R.blocks["muon"], R.pilot_blocks)
    rows = [[name, *(counts(g[k]) if (k := frozenset(code.split())) in g else EMPTY for g in groups)] for code, name in BLOCKS.items()]
    return ["Frozen blocks", f"AdamW: {COUNTS}", f"Muon: {COUNTS}", f"Muon, pilot runs: {COUNTS}"], rows


# ------------------------------------------------------------------ primary tests, ablation and learning order

PAIRS = {"adamw-sgdm": "AdamW and SGDM", "adamw-muon": "AdamW and Muon", "muon-sgdm": "Muon and SGDM"}


def primary(R, res):
    groups = res, AN.primary_tests(R.replication)

    def change(x):
        return f"{x['unfrozen'][0]} -> {x['frozen'][0]} of {x['frozen'][1]}", pval(x["p_holm"])

    def selective(x, o):
        d = x["H4"][o]["m1 - a1"]
        return f"{num(d['point'])} {span(*d['95'])}", EMPTY

    def order(x, pair):
        return "equivalent" if x["H3"]["conclusion"][pair] == "equivalent" else "inconclusive", EMPTY

    def row(hypothesis, test, f):
        return [hypothesis, test, *f(groups[0]), *f(groups[1])]

    rows = [
        row("Under AdamW, freezing attention lowers acquisition", "Fisher", lambda x: change(x["H1"])),
        row("The effect of freezing attention depends on the optimizer", "Firth", lambda x: (f"log-odds {num(x['H2']['log_odds'], 1)}", pval(x["H2"]["p_holm"]))),
        row("Under Muon, freezing attention raises acquisition (24 bits, width 256)", "Fisher", lambda x: change(x["H5"]["24 bits"])),
        row("The same with a fifth degree", "Fisher", lambda x: change(x["H5"]["fifth degree"])),
        row("Degree 4 depends more on the layer-1 MLP than on layer-1 attention, AdamW", "Bootstrap", lambda x: selective(x, "adamw")),
        row("The same, Muon", "Bootstrap", lambda x: selective(x, "muon")),
        row("The learning order is equivalent, AdamW and SGDM", "Equivalence", lambda x: order(x, "adamw-sgdm")),
        row("The same, AdamW and Muon", "Equivalence", lambda x: order(x, "adamw-muon")),
        row("The same, Muon and SGDM", "Equivalence", lambda x: order(x, "muon-sgdm")),
    ]
    return ["Hypothesis", "Test", "First networks", "p, First networks", "New seeds", "p, New seeds"], rows


def ablation(R, res):
    rows = []
    for o in D.OPTS:
        for how, label in (("mean", "mean over inputs"), ("other", "output for another input"), ("flipped", "output with one bit flipped")):
            s = AN.selectivity(R.acquirers[o], R.ablation, 4000, how, label=f"H4 {o}")
            values = (f"{num(s[k]['point'])} {span(*s[k]['95'])}" for k in ("m1", "a1", "m1 - a1"))
            rows.append([NAME[o], str(len(R.acquirers[o])), label, *values])
    return ["Optimizer", "Runs", "Replacement", "Layer-1 MLP", "Layer-1 attention", "MLP - attention"], rows


def learning_order(R, res):
    h3, rows = res["H3"], []
    for o in D.OPTS:
        ratios = Counter(sum(1 for k in range(1, 5) if r.half(k)) - 1 for r in R.order[o])
        index, spacing, (k, n, lo, hi) = h3["index"][o], h3["spacing"][o], h3["in_order"][o]
        rows.append(
            [NAME[o], str(index["n"]), f"{num(index['mean'])} ({num(index['sd'])})", *(str(ratios[i]) for i in (3, 2, 1))]
            + [num(spacing["mean"]), str(spacing["n"]), f"{100 * spacing['early']:.0f}", f"{k} of {n} {span(100 * lo, 100 * hi, 0)}"]
        )
    head = ["Optimizer", "Runs", "Index, mean (SD)", "Three ratios", "Two ratios", "One ratio", "Spacing t_3/t_2", "Runs with both terms"]
    return [*head, "Early (%)", "In order"], rows


def equivalence(R, res):
    h3, rows = res["H3"], []
    for key, name in PAIRS.items():
        s, g = h3["index_tests"][key], h3["spacing_tests"][key]
        rows.append(
            [name, f"{num(s['diff'])} {span(*s['ci95'])}", t_df(s), pval(s["p_holm"])]
            + [f"{math.exp(g['diff']):.2f} {span(*map(math.exp, g['ci95']))}", t_df(g), pval(g["p_holm"]), h3["conclusion"][key]]
        )
    a, b = "Difference in index", "Ratio of spacings"
    return ["Pair", a, f"t (df), {a}", f"p, {a}", b, f"t (df), {b}", f"p, {b}", "Conclusion"], rows


def other_measures(R, res):
    rows = []
    for key, label, f in (
        ("index, four terms", "Index, all four terms learned (+/-1.5)", float),
        ("index, four terms, fine", "Index, all four terms, every 5 steps (+/-1.5)", float),
        ("index, degrees 1-3", "Index over degrees 1 to 3 (+/-1.5)", float),
        ("log index", "Logarithm of the index (factor 1.5)", math.exp),
        ("log spacing", "Spacing of degrees 2 and 3 (factor 1.5)", math.exp),
        ("rank index", "Rank index (no margin)", float),
    ):
        for k, name in PAIRS.items():
            t = res["H3"]["other_measures"][key][k]
            p = t["p_holm"]
            test = (EMPTY,) * 3 if p is None else (t_df(t), pval(p), "yes" if p < 0.05 else "no")
            rows.append([label, name, f"{t['n'][0]}, {t['n'][1]}", f"{num(f(t['diff']))} {span(*map(f, t['ci95']))}", *test])
    return ["Measure and margin", "Pair", "Runs", "Difference or ratio", "t (df)", "p", "Passed"], rows


TABLES = {
    "1": targets,
    "2": parameters,
    "3": sets,
    "4": primary,
    "5": freezing,
    "6": ablation,
    "7": learning_order,
    "8": equivalence,
    "A1": conditions_adamw,
    "A2": conditions_muon,
    "A3": combinations,
    "A4": other_measures,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("output"))
    a = ap.parse_args()
    runs = D.Runs(a.data)
    results = AN.primary_tests(runs)
    folder = a.out / "table_data"
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in TABLES.items():
        head, rows = table(runs, results)
        assert all(len(r) == len(head) for r in rows), name
        with open(folder / f"table{name}.csv", "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([head, *rows])
    print(f"{len(TABLES)} tables written to {folder}")


if __name__ == "__main__":
    main()
