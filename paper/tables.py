"""Write the tables of the article.

  python -m paper.tables

Reads the data tables from the folder data (option --data). Writes tables/table5.tex and table_data/table5.csv to the folder
output (option --out).
"""

import argparse
import csv
import itertools
import math
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from analysis import data as D
from analysis import statistics as AN

NUMBER = {
    "data": "1",
    "conditions": "2",
    "runs": "3",
    "primary": "4",
    "freezing": "5",
    "ablation": "6",
    "order": "7",
    "equivalence": "8",
    "alladamw": "A1",
    "allmuon": "A2",
    "combinations": "A3",
    "ordersensitivity": "A4",
}
FIGURE = {
    "freeze": "2",
    "further": "3",
    "configurations": "4",
    "blocks": "5",
    "order": "7",
    "depthscale": "8",
    "timing": "9",
    "targets": "10",
    "sensitivity": "11",
}
NAME = {"adamw": "AdamW", "muon": "Muon", "sgdm": "SGDM"}
CI = r"95\% interval"


# ------------------------------------------------------------------ formatting


def num(x, d=2):
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$")


def pval(p):
    """Two significant digits; powers of ten below 0.001."""
    if p > 0.995:
        return "1"
    if p >= 0.001:
        return f"{p:.{1 - math.floor(math.log10(p))}f}"
    e = math.floor(math.log10(p))
    m = p / 10**e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return rf"${m:.1f}\times10^{{{e}}}$"


def span(lo, hi, d=2):
    return f"[{num(lo, d)}, {num(hi, d)}]"


def signed(x, d=0):
    s = num(x, d)
    return s if s.startswith("$-$") or float(f"{x:.{d}f}") == 0 else "+" + s


def t_df(r):
    return f"{num(r['t'], 1)} ({r['df']:.0f})"


def plain(s):
    """The same cell for the CSV file."""
    for a, b in (
        (r"\,", ""),
        (r"$\times$", "x"),
        (r"$\geq$", ">="),
        (r"$\rho$", "rho"),
        (r"\%", "%"),
        (r"$-$", "-"),
        ("--", "-"),
        (r"\pm", "+/-"),
        (r"$\rightarrow$", "->"),
        ("~", " "),
        (r"\textbf", ""),
        (r"\emph", ""),
    ):
        s = s.replace(a, b)
    s = re.sub(r"\$([\d.]+)\\times10\^\{(-?\d+)\}\$", r"\1e\2", s)
    s = re.sub(r"\\shortstack(\[.\])?", "", s)
    s = re.sub(r"\\ref\{(\w+):(\w+)\}", lambda m: (NUMBER if m[1] == "tab" else FIGURE)[m[2]], s)
    return s.replace("{", "").replace("}", "").replace("$", "").replace("\\", "")


def write(name, title, text, spec, head, rows, notes="", size="footnotesize", sep=4.0, stretch=1.0, groups=(), gaps=(), place="t!"):
    """One floating table. `groups` are the row numbers that start a new block (a thin rule above them)."""
    body = []
    for i, r in enumerate(rows):
        assert len(r) == len(head), (name, len(r), len(head), r)
        if i in groups:
            body.append(rf"\addlinespace[1.5pt]\cmidrule{{1-{len(head)}}}\addlinespace[1.5pt]")
        if i in gaps:
            body.append(r"\addlinespace[3pt]")
        body.append(" & ".join(r) + r" \\")
    tex = [
        rf"\begin{{table}}[{place}]",
        r"\centering",
        rf"\caption{{{title} {text}}}",
        rf"\label{{tab:{name}}}",
        rf"\{size}",
        rf"\setlength{{\tabcolsep}}{{{sep}pt}}" + (rf"\renewcommand{{\arraystretch}}{{{stretch}}}" if stretch != 1 else ""),
        rf"\begin{{tabular}}{{@{{}}{spec}@{{}}}}",
        r"\toprule",
    ]
    lines = [
        re.sub(r"(\\shortstack(?:\[.\])?\{)(.*)\}$", lambda m: m[1] + r"\\".join(r"\strut " + x for x in m[2].split(r"\\")) + "}", h)
        for h in head
    ]
    tex += [" & ".join(lines) + r" \\", r"\midrule", *body, r"\bottomrule", r"\end{tabular}"]
    if notes:
        tex.append(rf"\par\vspace{{3pt}}\begin{{minipage}}{{\linewidth}}\raggedright\footnotesize {notes}\end{{minipage}}")
    tex.append(r"\end{table}")
    for folder in ("tables", "table_data"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    (OUT / "tables" / f"table{NUMBER[name]}.tex").write_text("\n".join(tex) + "\n")
    with open(OUT / "table_data" / f"table{NUMBER[name]}.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        names = [plain(h.replace(r"\\", " ")) for h in head]
        w.writerow([h if names.count(h) == 1 else f"{h}, {[x for x in names[:i] if names.count(x) == 1][-1]}" for i, h in enumerate(names)])
        w.writerows([plain(c) for c in r] for r in rows)


def apf(runs):
    c = Counter(r.status for r in runs)
    return f"{c['acquired']}\\,/\\,{c['partial']}\\,/\\,{c['failed']}"


def acquired(runs):
    return sum(r.status == "acquired" for r in runs)


def mean_sd(v, d=2):
    v = np.asarray([x for x in v if x is not None], float)
    return f"{num(v.mean(), d)} ({num(v.std(ddof=1), d)})" if len(v) > 1 else num(v.mean(), d) if len(v) else "--"


def seeds(runs):
    s = sorted({r.seed for r in runs})
    parts, start = [], s[0]
    for a, b in zip(s, s[1:] + [None]):
        if b != a + 1:
            parts.append(f"{start}--{a}" if a != start else f"{a}")
            start = b
    return ", ".join(parts)


# ------------------------------------------------------------------ tasks and data


def values(weights):
    c = Counter()
    for s in itertools.product((-1, 1), repeat=len(weights)):
        c[sum(Fraction(w) * x for w, x in zip(weights, s))] += Fraction(1, 2 ** len(weights))
    return sorted(c.items())


def table_data(R):
    def cells(w):
        v = values(w)
        return (", ".join(num(float(x), 0) for x, _ in v), ", ".join(f"{math.floor(1e4 * float(p) + 0.5) / 100:g}" for _, p in v))

    rows = []
    for name, degrees, w in (
        ("Main target", "1, 2, 3, 4", [1] * 4),
        ("With a fifth degree", "1, 2, 3, 4, 5", [1] * 5),
        ("Gapped", "1, 3, 4", [1] * 3),
        ("Single term", "3", [1]),
    ):
        v, s = cells(w)
        rows.append([name, degrees, "1", v, s])
    for name, label, w in (
        ("Decaying", "1/2, 1/4, 1/8, 1/16", [Fraction(1, 2**k) for k in range(1, 5)]),
        ("Growing", "2, 4, 8, 16", [2**k for k in range(1, 5)]),
    ):
        v = values(w)
        assert len(v) == 16 and all(p == Fraction(1, 16) for _, p in v)
        lo, hi = float(v[0][0]), float(v[-1][0])
        rows.append(
            [
                name,
                "1, 2, 3, 4",
                label,
                f"16 values, {num(lo, 0) if lo == int(lo) else num(lo, 2)} to {hi:g}"
                if lo == int(lo)
                else f"16 values, {num(lo, 2)} to {num(hi, 2)}",
                "6.25 each",
            ]
        )
    write(
        "data",
        "Targets of the Boolean task and the distribution of their values.",
        "Each term is the product of as many input bits as its degree. Inputs are uniform, and the terms use disjoint bits, so the "
        "shares are exact.",
        "lllll",
        ["Target", "Degrees", "Weights", "Values", r"Share of inputs (\%)"],
        rows,
    )


# ------------------------------------------------------------------ conditions


def params(L, d, l):
    """Parameters outside the blocks (embeddings, output matrix, layer normalizations), per attention block and per MLP block."""
    rest = 3 * d + (L + 1) * d + 3 * d + (2 * l + 1) * 2 * d
    return rest, 4 * d * d, 8 * d * d


def table_conditions(R):
    cells = [(16, 128, 2), (16, 128, 4), (24, 256, 2)]
    P = [params(*c) for c in cells]
    total = [r + l * (a + m) for (r, a, m), (_, _, l) in zip(P, cells)]
    for cell, (r, a, m), (_, _, l), t in zip((R.core, R.deep, R.wide), P, cells, total):
        for o in D.PAIR:
            assert {x.parameters for x in cell[o]["none"]} == {(t, 0)}
            assert {x.parameters for x in cell[o]["attention"]} == {(t - l * a, l * a)}
            assert {x.parameters for x in cell[o]["mlp"]} == {(t - l * m, l * m)}
    f = lambda x: f"{x:,}"  # noqa: E731
    rows = [
        ["Unfrozen", "none", *(f(t) for t in total)],
        [
            "Attention frozen",
            "QKV and output matrices of every attention block",
            *(f(t - l * a) for t, (r, a, m), (_, _, l) in zip(total, P, cells)),
        ],
        ["MLP frozen", "both matrices of every MLP block", *(f(t - l * m) for t, (r, a, m), (_, _, l) in zip(total, P, cells))],
        ["All blocks frozen", "all of the above", f(P[0][0]), "--", "--"],
    ]
    assert {x.parameters[0] for x in R.blocks["adamw"][frozenset(D.BLOCKS)]} == {P[0][0]}
    write(
        "conditions",
        "Frozen parts and numbers of trained parameters.",
        "The three columns on the right give the trained parameters of the three network sizes. Frozen matrices keep their initial "
        "values. Within a seed, all conditions of a setting share the initial weights, the target, the training inputs and the "
        "evaluation inputs.",
        "llrrr",
        [
            "Condition",
            "Frozen weight matrices",
            r"\shortstack[r]{Two layers,\\width 128}",
            r"\shortstack[r]{Four layers,\\width 128}",
            r"\shortstack[r]{Two layers,\\width 256}",
        ],
        rows,
    )


# ------------------------------------------------------------------ sets of runs


def table_runs(R):
    notes = []

    def mark(text):
        notes.append(text)
        return rf"$^{{{'abcdefghijkl'[len(notes) - 1]}}}$"

    both, fz = "AdamW, Muon", "attention, MLP"
    rows = [
        ["Main setting", "16", "128", "2", "4,000", both, fz, r"60, MLP 15", r"\ref{fig:freeze}"],
        ["SGDM, main setting", "16", "128", "2", "4,000", "SGDM", "none", "60", r"\ref{fig:order}"],
    ]
    if R.order_fine is not R.order:
        every = mark("The unfrozen runs of the two sets above, evaluated every 5 steps")
        rows.append(["Finer evaluation" + every, "16", "128", "2", "4,000", "all three", "none", "60", r"\ref{fig:order}"])
    if R.long["muon"]["none"]:
        by = mark(
            "Optimizers of the attention and the MLP blocks: AdamW and Muon, Muon and AdamW, and Muon with a rate of 0.002 or 0.006 for "
            "attention and of 0.02 for the MLP blocks"
        )
        rows += [
            ["Longer training", "16", "128", "2", "16,000", both, "attention", "30", r"\ref{fig:further}"],
            ["Optimizer by block" + by, "16", "128", "2", "4,000", both, "none", "30", r"\ref{fig:further}"],
        ]
    rows += [
        ["All combinations of blocks", "16", "128", "2", "4,000", both, "one to four blocks", "15", r"\ref{fig:blocks}"],
        ["24 bits, width 256", "24", "256", "2", "4,000", both, fz, "15", r"\ref{fig:configurations}"],
    ]
    more = "15" + mark("Muon with frozen or unfrozen attention: 25")
    rows += [
        ["Fifth degree", "16", "128", "2", "4,000", both, fz, more, r"\ref{fig:configurations}"],
        ["Four layers", "16", "128", "4", "4,000", both, fz, "15", r"\ref{fig:configurations}"],
    ]
    for name, rates, optimizer, frozen, n, figure in (
        ("Muon rate", "Rates 0.01 and 0.04", "Muon", "attention", "15", r"\ref{fig:configurations}"),
        (
            "AdamW rate in Muon runs",
            "Rates 0.0003 and 0.003 for the parameters that AdamW updates",
            "Muon",
            "attention",
            "10",
            r"\ref{fig:configurations}",
        ),
        ("AdamW rate", "Rates 0.002 and 0.004", "AdamW", "attention", "10", r"\ref{fig:configurations}"),
        ("SGDM rate", "Rates 0.05 and 0.1", "SGDM", "none", "10", "--"),
    ):
        if name != "AdamW rate" or R.rates["adamw"]:
            rows.append([name + mark(rates), "16", "128", "2", "4,000", optimizer, frozen, n, figure])
    rows += [
        ["Held-out inputs", "16", "128", "2", "4,000", both, "attention", "10", r"\ref{fig:configurations}"],
        ["Repeated seeds", "16", "128", "2", "4,000", both, "none", r"10 $\times$ 4", r"\ref{fig:sensitivity}"],
        ["Ablation, other seeds" + mark("Muon rate 0.01"), "16", "128", "2", "4,000", both, "none", "15", "--"],
        ["One layer", "16", "128", "1", "16,000", both, "none", "10", r"\ref{fig:depthscale}"],
        ["One or two layers, 24 bits", "24", "256", "1, 2", "8,000", both, "none", "3", r"\ref{fig:depthscale}"],
        ["Other widths", "16", "64, 256, 512", "2", "4,000", "AdamW", "none", "8, 5, 5", r"\ref{fig:depthscale}"],
    ]
    steps = "4,000" + mark("8,000 steps with 32 bits")
    rows += [
        ["Length, width and depth", "16, 24, 32", "256, 512", "2, 4", steps, both, "none", "5, 3", r"\ref{fig:depthscale}"],
        ["Three other targets", "16", "128", "2", "4,000", "all three", "none", "15", r"\ref{fig:targets}"],
        ["Single term", "16", "128", "2", "4,000", "all three", "none", "5", r"\ref{fig:timing}"],
    ]
    write(
        "runs",
        "Sets of runs with the Boolean task.",
        "Each set includes unfrozen runs. Learning rates are 0.001 for AdamW and 0.02 for Muon and SGDM unless a note states otherwise.",
        "lcccclllc",
        ["Set", "Bits", "Width", "Layers", "Steps", "Optimizers", "Frozen", r"\shortstack[l]{Runs per\\condition}", "Figure"],
        rows,
        notes=" ".join(rf"$^{{{c}}}$ {t}." for c, t in zip("abcdefghijkl", notes)),
        sep=2.6,
    )


# ------------------------------------------------------------------ outcomes with and without freezing


def comparison(o, setting, frozen, a, b):
    ka, kb, n = acquired(a), acquired(b), len(a)
    assert len(a) == len(b), (setting, len(a), len(b))
    d, lo, hi = AN.newcombe(ka, n, kb, n)
    return [
        NAME[o],
        setting,
        frozen,
        str(n),
        apf(a),
        apf(b),
        f"{signed(100 * d)} {span(100 * lo, 100 * hi, 0)}",
        pval(AN.fisher(ka, n, kb, n)),
    ]


SETTING = {
    "main setting": "Main setting",
    "held-out inputs": "Held-out inputs",
    "four layers": "Four layers",
    "24 bits, width 256": "24 bits, width 256",
    "fifth degree": "Fifth degree",
}


def table_freezing(R):
    rows, groups = [], []
    for o in D.PAIR:
        if rows:
            groups.append(len(rows))
        for s, cell in R.settings[o]:
            name = SETTING.get(s) or (s.replace("rate", "Rate") if s.startswith("rate") else s)
            rows.append(comparison(o, name, "attention", cell["none"], cell["attention"]))
            if s == "main setting" and R.long[o]["none"]:
                rows.append(comparison(o, "16,000 steps", "attention", R.long[o]["none"], R.long[o]["attention"]))
        for s, cell in (
            ("Main setting", R.core[o]),
            ("Four layers", R.deep[o]),
            ("24 bits, width 256", R.wide[o]),
            ("Fifth degree", R.five[o]),
        ):
            rows.append(comparison(o, s, "MLP", D.matched(cell), cell["mlp"]))
    write(
        "freezing",
        "Outcomes with and without freezing.",
        r"Runs that acquired the highest-degree term (final correlation of at least 0.3), learned it partially (0.1 to 0.3) or failed (below "
        r"0.1). Frozen and unfrozen runs use the same seeds.",
        "lllrcclr",
        [
            "Optimizer",
            "Setting",
            "Frozen",
            "$n$",
            r"\shortstack{Unfrozen:\\acquired\,/\,partial\,/\,failed}",
            r"\shortstack{Frozen:\\acquired\,/\,partial\,/\,failed}",
            r"\shortstack[l]{Change (points)\\and " + CI + "}",
            "$p$",
        ],
        rows,
        groups=groups,
        sep=2.9,
        gaps=[i for i in range(1, len(rows)) if rows[i][2] != rows[i - 1][2] and i not in groups],
        notes=r"$n$, runs per condition. Change, frozen minus unfrozen. $p$, two-sided Fisher exact test on acquired runs, without "
        r"adjustment for multiple comparisons. Rate, learning rate of the named optimizer; `AdamW rate' is the rate of the parameters "
        r"that AdamW updates in Muon runs. The three primary comparisons with adjusted $p$-values are in Table~\ref{tab:primary}. Some of "
        r"the runs with a fifth degree under AdamW, and with frozen MLP blocks at 24~bits and with a fifth degree, are pilot runs.",
    )


# ------------------------------------------------------------------ primary tests


def table_primary(R, res):
    h1, h2, h3, h4, h5 = (res[h] for h in ("H1", "H2", "H3", "H4", "H5"))
    a, w, f = R.core["adamw"], R.wide["muon"], R.five["muon"]
    verdict = h3["conclusion"]
    diff = lambda o: "{} {}".format(num(h4[o]["m1 - a1"]["point"]), span(*h4[o]["m1 - a1"]["95"]))  # noqa: E731
    v = lambda s: "yes" if s == "equivalent" else "inconclusive"  # noqa: E731
    rows = [
        [
            "Under AdamW, freezing attention lowers acquisition",
            "60, 60",
            "Fisher",
            f"{acquired(a['none'])} $\\rightarrow$ {acquired(a['attention'])} of 60",
            pval(h1["p_holm"]),
            "yes",
        ],
        [
            "The effect of freezing attention depends on the optimizer",
            r"4 $\times$ 60",
            "Firth",
            f"log-odds {num(h2['log_odds'], 1)}",
            pval(h2["p_holm"]),
            "yes",
        ],
        [
            "Under Muon, freezing attention raises acquisition (24 bits, width 256)",
            "15, 15",
            "Fisher",
            f"{acquired(w['none'])} $\\rightarrow$ {acquired(w['attention'])} of 15",
            pval(h5["24 bits"]["p_holm"]),
            "yes",
        ],
        [
            "Under Muon, freezing attention raises acquisition (fifth degree)",
            "25, 25",
            "Fisher",
            f"{acquired(f['none'])} $\\rightarrow$ {acquired(f['attention'])} of 25",
            pval(h5["fifth degree"]["p_holm"]),
            "yes",
        ],
        [
            "Degree 4 depends more on the layer-1 MLP than on layer-1 attention, AdamW",
            str(h4["adamw"]["n"]),
            "Bootstrap",
            diff("adamw"),
            "--",
            "no",
        ],
        ["The same, Muon", str(h4["muon"]["n"]), "Bootstrap", diff("muon"), "--", "no"],
        [
            "The learning order is equivalent, AdamW and SGDM",
            "60, 60",
            "Equivalence",
            r"Table~\ref{tab:equivalence}",
            "--",
            v(verdict["adamw-sgdm"]),
        ],
        ["The same, AdamW and Muon", "60, 60", "Equivalence", r"Table~\ref{tab:equivalence}", "--", v(verdict["adamw-muon"])],
        ["The same, Muon and SGDM", "60, 60", "Equivalence", r"Table~\ref{tab:equivalence}", "--", v(verdict["muon-sgdm"])],
    ]
    write(
        "primary",
        "Primary hypotheses and results.",
        r"The criteria are given under Statistical analysis. $p$-values are adjusted by Holm's method within the "
        r"first two and within the next two rows. All other comparisons in this article are secondary or exploratory.",
        r">{\raggedright\arraybackslash}p{2.42in}lllll",
        ["Hypothesis", "Runs", "Test", "Result", "$p$", "Supported"],
        rows,
        sep=3.4,
        notes=r"Runs, runs per condition, or trained networks for ablation. For ablation, the result is the selectivity of the layer-1 MLP "
        r"minus that of layer-1 attention, with its " + CI + ". For Firth's regression, "
        rf"$\chi^2={h2['chi2']:.1f}$ with one degree of freedom.",
    )


# ------------------------------------------------------------------ ablation


def table_ablation(R):
    rows, groups = [], []
    for o in D.OPTS:
        if rows:
            groups.append(len(rows))
        n = len(R.acquirers[o])
        for how, label in (("mean", "mean over inputs"), ("other", "output for another input"), ("flipped", "output with one bit flipped")):
            s = AN.selectivity(R.acquirers[o], R.ablation, 4000, how, label=f"H4 {o}")
            rows.append([NAME[o], str(n), label, *(f"{num(s[k]['point'])} {span(*s[k]['95'])}" for k in ("m1", "a1", "m1 - a1"))])
    write(
        "ablation",
        "Selectivity of the two layer-1 blocks for the degree-4 term.",
        r"Selectivity is the loss at degree~4 minus the mean loss at degrees 1 to~3 when the output of a block is replaced. It is computed from "
        r"medians over the unfrozen runs of the main setting that acquired the term, and brackets give bootstrap 95\% intervals.",
        "lrllll",
        ["Optimizer", "Runs", "Replacement", "Layer-1 MLP", "Layer-1 attention", r"MLP $-$ attention"],
        rows,
        groups=groups,
        notes=r"The first two replacements use the loss of correlation. The third uses the share of the change in the model output that passes through the "
        r"block when one bit of a term is flipped. The rows for SGDM are exploratory.",
    )


# ------------------------------------------------------------------ learning order


def table_order(R, res):
    h3, rows = res["H3"], []
    for o in D.OPTS:
        runs = R.order[o]
        ratios = Counter(sum(1 for k in range(1, 5) if r.half(k)) - 1 for r in runs)
        index, spacing, (k, n, lo, hi) = h3["index"][o], h3["spacing"][o], h3["in_order"][o]
        rows.append(
            [
                NAME[o],
                str(index["n"]),
                f"{num(index['mean'])} ({num(index['sd'])})",
                str(ratios[3]),
                str(ratios[2]),
                str(ratios[1]),
                num(spacing["mean"]),
                str(spacing["n"]),
                f"{100 * spacing['early']:.0f}",
                f"{k} of {n} {span(100 * lo, 100 * hi, 0)}",
            ]
        )
    write(
        "order",
        "Learning order under each optimizer.",
        r"Unfrozen runs of the main setting. The staircase index averages the ratios of successive half-learning times; the number of ratios depends on "
        r"how many half-learning times are defined and later than step~0. The spacing is the geometric mean of the ratio $t_3/t_2$ of the half-learning times "
        r"of degrees 3 and~2, in runs that learned both terms. The index comes from evaluations every 50 steps, the spacing and the order from evaluations "
        r"every 5 steps.",
        "lrcrrrcrrc",
        [
            "Optimizer",
            "Runs",
            r"\shortstack{Index,\\mean (SD)}",
            r"\shortstack[r]{Three\\ratios}",
            r"\shortstack[r]{Two\\ratios}",
            r"\shortstack[r]{One\\ratio}",
            r"\shortstack{Spacing\\$t_3/t_2$}",
            r"\shortstack[r]{Runs with\\both terms}",
            r"\shortstack[r]{Early\\(\%)}",
            r"\shortstack{In\\order}",
        ],
        rows,
        sep=4.6,
        notes=rf"Early, share of these runs in which degree~2 had reached its half-learning time by the first evaluation, at step {h3['first_evaluation']}. "
        r"In order, runs in which degrees 1 to~3 were learned in this order, of those that learned all three (degrees 1 and~2 may tie), with the "
        r"95\% interval of their share in \%.",
    )


PAIRS = (("adamw-sgdm", "AdamW and SGDM"), ("adamw-muon", "AdamW and Muon"), ("muon-sgdm", "Muon and SGDM"))


def table_equivalence(R, res):
    h3, rows = res["H3"], []
    for key, name in PAIRS:
        s, g = h3["index_tests"][key], h3["spacing_tests"][key]
        lo, hi = (math.exp(x) for x in g["ci95"])
        rows.append(
            [
                name,
                f"{num(s['diff'])} {span(*s['ci95'])}",
                t_df(s),
                pval(s["p_holm"]),
                f"{math.exp(g['diff']):.2f} {span(lo, hi)}",
                t_df(g),
                pval(g["p_holm"]),
                h3["conclusion"][key],
            ]
        )
    write(
        "equivalence",
        "Equivalence tests of the learning order.",
        r"Two one-sided Welch tests per pair, with Holm adjustment over the three pairs. Two optimizers count as equivalent only if both the "
        r"difference in the staircase index lies within $\pm1.5$ and the ratio of their spacings lies between 0.5 and~2.",
        "llllllll",
        ["Pair", "Difference in index", "$t$ (df)", "$p$", "Ratio of spacings", "$t$ (df)", "$p$", "Conclusion"],
        rows,
        sep=3.4,
        notes=r"Brackets, "
        + CI
        + r"s; $t$ (df), statistic and degrees of freedom of the one-sided test with the larger $p$-value. The tests correspond to "
        r"90\% intervals or, after the adjustment, to wider ones, so that a test can pass although the 95\% interval reaches beyond the margin.",
    )


# ------------------------------------------------------------------ further conditions


def full_row(setting, condition, runs):
    order = [r.rank_index() for r in runs]
    return [
        setting,
        condition,
        seeds(runs),
        apf(runs),
        mean_sd([r.top for r in runs]),
        mean_sd([r.fit for r in runs if r.finite]),
        mean_sd(order),
        f"{sum(x is not None and x > 0.999 for x in order)}",
    ]


def table_all(R):
    head = [
        "Setting",
        "Frozen",
        "Seeds",
        r"\shortstack{Acquired\,/\,partial\\/\,failed}",
        r"\shortstack[l]{Highest degree:\\mean (SD)}",
        r"\shortstack[l]{Fit:\\mean (SD)}",
        r"\shortstack[l]{Rank index:\\mean (SD)}",
        r"\shortstack[r]{In\\order}",
    ]
    cond = {"none": "none", "attention": "attention", "mlp": "MLP"}
    parts = {}
    for o in D.PAIR + ("sgdm",):
        rows, groups = [], []
        cells = [("Main setting", R.core[o])] if o in R.core else [("SGDM, rate 0.02", {"none": R.order["sgdm"]})]
        if o in R.core and R.long[o]["none"]:
            cells.append(("16,000 steps", R.long[o]))
            if o == "muon":
                cells += [(f"Attention rate {x:g}", {"none": R.attention_rates[x]}) for x in (0.002, 0.006)]
            cells.append(
                (
                    {"adamw": "Attention with Muon", "muon": "Attention with AdamW"}[o],
                    {"none": R.by_block[{"adamw": "muon", "muon": "adamw"}[o], o]},
                )
            )
        if o in R.core:
            cells += [(f"Rate {lr:g}", c) for lr, c in R.rates[o].items()]
            if o == "muon":
                cells += [(f"AdamW rate {lr:g}", c) for lr, c in R.group_rates.items()]
            cells += [("Four layers", R.deep[o]), ("24 bits, width 256", R.wide[o]), ("Fifth degree", R.five[o])]
        for s, cell in cells:
            for a in cond:
                if a in cell:
                    rows.append(full_row(s, cond[a], cell[a]))
            if s == ("Main setting" if o == "adamw" else "Rate 0.01"):
                rows.append(full_row(s, "none", R.other_seeds[o]))
        groups.append(len(rows))
        for s, cell in R.pilots[o]:
            for a in cond:
                if a in cell:
                    rows.append(full_row(s, cond[a], cell[a]))
        parts[o] = rows, groups
    text = (
        r"Frozen part, seeds, outcomes, and the mean and standard deviation ($n-1$) of three measures: the final correlation with the highest-degree "
        r"term, the fit (correlation between the model output and the target) and the rank index (Spearman correlation between degree and half-learning "
        r"time). In order, number of runs with a rank index of~1."
    )
    rows, groups = parts["adamw"]
    write(
        "alladamw",
        "All conditions with frozen blocks under AdamW.",
        text + r" The rows below the line are pilot runs, which were not used in the primary tests.",
        "lllllllr",
        head,
        rows,
        groups=groups,
        sep=3.6,
        place="h!",
    )
    rm, gm = parts["muon"]
    rs, gs = parts["sgdm"]
    for lr, runs in R.sgdm_rates.items():
        rs.insert(gs[0], full_row(f"SGDM, rate {lr:g}", "none", runs))
        gs[0] += 1
    write(
        "allmuon",
        "All conditions with frozen blocks under Muon, and all runs under SGDM.",
        r"Columns as in Table~\ref{tab:alladamw}. The second and the fourth block are pilot runs, which were not used in the primary tests.",
        "lllllllr",
        head,
        rm + rs,
        groups=gm + [len(rm), len(rm) + gs[0]],
        sep=3.6,
        stretch=0.92,
    )


BLOCKS = (
    ((), "none"),
    (("a0",), "layer-0 attention"),
    (("m0",), "layer-0 MLP"),
    (("a1",), "layer-1 attention"),
    (("m1",), "layer-1 MLP"),
    (("a0", "a1"), "both attention blocks"),
    (("m0", "m1"), "both MLP blocks"),
    (("a0", "m0"), "both blocks of layer 0"),
    (("a1", "m1"), "both blocks of layer 1"),
    (("a0", "m1"), "layer-0 attention and layer-1 MLP"),
    (("a1", "m0"), "layer-1 attention and layer-0 MLP"),
    (("m0", "a1", "m1"), "all but layer-0 attention"),
    (("a0", "a1", "m1"), "all but layer-0 MLP"),
    (("a0", "m0", "m1"), "all but layer-1 attention"),
    (("a0", "a1", "m0"), "all but layer-1 MLP"),
    (("a0", "a1", "m0", "m1"), "all"),
)


def table_combinations(R):
    rows = []
    for code, name in BLOCKS:
        k = frozenset(code)
        rows.append([name, *(apf(c[k]) if k in c else "--" for c in (R.blocks["adamw"], R.blocks["muon"], R.pilot_blocks))])
    write(
        "combinations",
        "Outcomes for every combination of frozen blocks.",
        r"Runs that acquired the degree-4 term, learned it partially or failed, of 15 per cell (seeds 15--29; pilot runs, seeds 0--14). "
        r"With all blocks frozen, only parameters that AdamW updates are trained, so AdamW and Muon share one set of runs.",
        "lccc",
        [
            "Frozen blocks",
            r"\shortstack{AdamW:\\acquired\,/\,partial\,/\,failed}",
            r"\shortstack{Muon:\\acquired\,/\,partial\,/\,failed}",
            r"\shortstack{Muon, pilot runs:\\acquired\,/\,partial\,/\,failed}",
        ],
        rows,
        sep=6.0,
        groups=(1, 5, 11, 15),
    )


def table_sensitivity(R, res):
    S = res["H3"]["other_measures"]
    rows, groups = [], []
    for key, label, ratio in (
        ("index, four terms", r"Index, all four terms learned ($\pm1.5$)", False),
        ("index, four terms, fine", r"Index, all four terms, every 5 steps ($\pm1.5$)", False),
        ("index, degrees 1-3", r"Index over degrees 1 to 3 ($\pm1.5$)", False),
        ("log index", r"Logarithm of the index (factor 1.5)", True),
        ("log spacing", r"Spacing of degrees 2 and 3 (factor 1.5)", True),
        ("rank index", r"Rank index (no margin)", False),
    ):
        if key not in S:
            continue
        if rows:
            groups.append(len(rows))
        for k, name in PAIRS:
            t = S[key][k]
            f = math.exp if ratio else float
            rows.append(
                [
                    label,
                    name,
                    f"{t['n'][0]}, {t['n'][1]}",
                    f"{num(f(t['diff']))} {span(*(f(x) for x in t['ci95']))}",
                    t_df(t) if t["p_holm"] is not None else "--",
                    pval(t["p_holm"]) if t["p_holm"] is not None else "--",
                    "--" if t["p_holm"] is None else "yes" if t["p_holm"] < 0.05 else "no",
                ]
            )
    write(
        "ordersensitivity",
        "Other measures of the learning order.",
        r"Each measure was compared with two one-sided Welch tests (margin in parentheses) and Holm adjustment over the three pairs. Differences are given for "
        r"measures on the original scale and ratios for the two logarithmic measures, with 95\% intervals. $t$ (df) is the statistic of the "
        r"one-sided test with the larger $p$-value and its degrees of freedom.",
        "llllllr",
        ["Measure and margin", "Pair", "Runs", "Difference or ratio", "$t$ (df)", "$p$", "Passed"],
        rows,
        groups=groups,
        sep=2.9,
    )


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("output"))
    a = ap.parse_args()
    OUT = a.out
    R = D.Runs(a.data)
    res = AN.primary_tests(R)
    for table in (table_data, table_conditions, table_runs, table_freezing, table_ablation, table_all, table_combinations):
        table(R)
    for table in (table_primary, table_order, table_equivalence, table_sensitivity):
        table(R, res)
    print(f"{len(NUMBER)} tables written to {OUT}")


if __name__ == "__main__":
    main()
