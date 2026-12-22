"""Freezing every combination of the four blocks.

A  final degree-4 correlation of every run, one column per combination, sorted; number of runs that acquired degree 4
B  change in the log-odds of acquiring degree 4 when one block is frozen (Firth fit, 95% intervals)
C  interactions between two frozen blocks from the same fit
"""

from itertools import combinations

import numpy as np

from analysis import statistics as AN
from analysis.data import PAIR

from . import style as st

BLOCK = {"a0": "layer 0 attention", "m0": "layer 0 MLP", "a1": "layer 1 attention", "m1": "layer 1 MLP"}
ORDER = ("a0", "m0", "a1", "m1")
PATTERNS = [frozenset(c) for r in range(5) for c in combinations(ORDER, r)]
GROUPS = ((1, "none"), (4, "one block"), (6, "two blocks"), (4, "three blocks"), (1, "all"))


def matrix(ax, opt, cells):
    n = max(map(len, cells))
    M = np.full((n, len(cells)), np.nan)
    for j, runs in enumerate(cells):
        M[: len(runs), j] = sorted((r.top for r in runs), reverse=True)
    ax.imshow(M, aspect="auto", cmap=st.LEARNED[opt], norm=st.NORM, interpolation="nearest", extent=(0, len(cells), n, 0))
    ax.set(xlim=(0, len(cells)), ylim=(n, 0), xticks=[], yticks=[])
    st.ruled(ax, ys=range(1, n), lw=0.4)
    st.ruled(ax, xs=range(len(cells) + 1), lw=2.6)
    for s in ax.spines.values():
        s.set_visible(False)


def effects(fig, fit, terms, xg, x0, y0, rowh, unit, lo, hi):
    """One row per term and two marks per row; the scale (inches per log-odds unit) is the same in both panels."""
    ax = st.at(fig, x0, y0, (hi - lo) * unit, rowh * len(terms))
    ax.patch.set_alpha(0)
    ax.axvline(0, color=st.AXIS, lw=0.8)
    out = []
    for i in range(0, len(terms), 2):  # bands tie the icons to their row
        fig._bg.add_patch(st.Rectangle((xg, y0 + i * rowh), x0 + (hi - lo) * unit - xg, rowh, fc=st.BAND, ec="none"))
    for i, t in enumerate(terms):
        for o, dy in zip(PAIR, (-0.18, 0.18)):
            v, a, b = fit[o]["log_odds"]["x".join(sorted(t, key=AN.COMP.index))]
            st.interval(ax, a, b, i + dy, st.OPT[o], lw=1.4)
            st.dot(ax, v, i + dy, o, ms=5)
            out.append({"optimizer": o, "frozen": " x ".join(t), "log_odds": v, "ci95_low": a, "ci95_high": b})
    ax.set(ylim=(len(terms) - 0.5, -0.5), yticks=[], xlim=(lo, hi), xticks=[t for t in (-4, -2, 0, 2, 4) if lo < t < hi])
    ax.set_xticklabels([f"{t:g}".replace("-", "−") for t in ax.get_xticks()])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Change in log-odds", labelpad=2)
    return out


def draw(src):
    arms = src.blocks
    left, h, y0, vgap = 0.55, 0.92, 0.46, 0.215
    width = st.W - left - 0.02
    cw = width / 16
    yg = y0 + 2 * h + vgap + 0.145
    yB = yg + 0.62
    y1, tall = yB + 0.12, 1.36
    fig = st.figure(y1 + tall + 0.34)
    ov = fig._ov

    st.panel(fig, 0.0, 0.13, "A", "Every combination")
    st.colourbar(fig, st.W - 0.15, PAIR, "Final correlation")
    for i, o in enumerate(PAIR):
        y = y0 + i * (h + vgap)
        matrix(st.at(fig, left, y, width, h), o, [arms[o][p] for p in PATTERNS])
        for j, p in enumerate(PATTERNS):
            st.text(fig, left + (j + 0.5) * cw, y - 0.045, str(AN.acquired(arms[o][p])[0]), st.FS_TICK, ha="center")
        st.text(fig, left - 0.05, y - 0.045, "acquired", st.FS_TICK, ha="right")
        st.named_up(fig, 0.13, y + h / 2, o)
        st.text(fig, 0.36, y + h / 2, "15 runs", st.FS_TICK, ha="center", va="center", rotation=90)
    for j, p in enumerate(PATTERNS):
        st.glyph(ov, left + (j + 0.5) * cw, yg, frozen=p, s=0.095)
    st.text(fig, left - 0.05, yg + 0.045, "frozen", st.FS_TICK, ha="right")
    j = 0
    for n, name in GROUPS:
        a, b = left + j * cw + 0.05, left + (j + n) * cw - 0.05
        ov.plot([a, b], [yg + 0.155] * 2, color=st.LINE, lw=0.8, solid_capstyle="butt")
        st.text(fig, (a + b) / 2, yg + 0.285, name, st.FS_TICK, ha="center")
        j += n

    fit = AN.factorial(src)
    single, double = [(c,) for c in ORDER], list(combinations(ORDER, 2))
    unit = 0.268
    st.panel(fig, 0.0, yB, "B", "One block")
    st.panel(fig, 3.30, yB, "C", "Two blocks")
    out = effects(fig, fit, single, 0.0, 1.33, y1, tall / 4, unit, -2.6, 4.0)
    for i, t in enumerate(single):
        y = y1 + (i + 0.5) * tall / 4
        st.glyph(ov, 0.14, y, frozen=t, s=0.092, gap=0.018)
        st.text(fig, 0.31, y + 0.042, BLOCK[t[0]], st.FS_TICK)
    out += effects(fig, fit, double, 3.36, 3.72, y1, tall / 6, unit, -4.7, 2.7)
    for i, t in enumerate(double):
        st.glyph(ov, 3.50, y1 + (i + 0.5) * tall / 6, frozen=t, s=0.080, gap=0.015)
    st.marker_key(fig, 4.60, yB, [({"marker": st.MARK[o], "ms": 5, "color": st.OPT[o], "ls": "none"}, st.NAME[o]) for o in PAIR], gap=0.12)

    name = lambda p: "+".join(sorted(p)) or "none"  # noqa: E731
    st.table(
        "5A",
        [
            {"optimizer": o, "frozen": name(p), "seed": r.seed, "final_degree4_correlation": float(r.top)}
            for o in PAIR
            for p in PATTERNS
            for r in arms[o][p]
        ],
    )
    st.table("5BC", out)
    st.save(fig, "5")
