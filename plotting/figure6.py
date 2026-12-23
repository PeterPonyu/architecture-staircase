"""Freezing every combination of the four blocks.

A  final degree-4 correlation of every run, one column per combination, sorted; number of runs that acquired degree 4
B  change in the share of runs that acquired degree 4 when one block is frozen in addition, for the eight states of the other blocks
"""

from itertools import product

import numpy as np

from analysis import statistics as AN
from analysis.data import PAIR

from . import style as st

ATTENTION = (((), "trained"), (("a0",), "frozen in layer 0"), (("a1",), "frozen in layer 1"), (("a0", "a1"), "frozen in both"))
MLP = ((), ("m0",), ("m1",), ("m0", "m1"))
ROWS = (("a0", "layer 0 attention"), ("a1", "layer 1 attention"), ("m0", "layer 0 MLP"), ("m1", "layer 1 MLP"))
LAYER0 = frozenset(("a0", "m0"))


def matrix(ax, opt, cells):
    M = np.array([sorted((r.top for r in runs), reverse=True) for runs in cells]).T
    n = len(M)
    ax.imshow(M, aspect="auto", cmap=st.LEARNED[opt], norm=st.NORM, interpolation="nearest", extent=(0, len(cells), n, 0))
    ax.set(xlim=(0, len(cells)), ylim=(n, 0), xticks=[], yticks=[])
    st.ruled(ax, ys=range(1, n), lw=0.4)
    st.ruled(ax, xs=range(1, len(cells)), lw=2.6)
    for s in ax.spines.values():
        s.set_visible(False)


def pairs(cells, block):
    """All pairs of combinations that differ in one block: the other frozen blocks, the counts and the change with its interval."""
    others = [b for b, _ in ROWS if b != block]
    out = []
    for state in product((False, True), repeat=3):
        rest = frozenset(b for b, f in zip(others, state) if f)
        (a, n), (b, m) = AN.acquired(cells[rest]), AN.acquired(cells[rest | {block}])
        out.append((rest, a, b, *AN.newcombe(a, n, b, m)))
    return out


def draw(src):
    arms = src.blocks
    left, h, y0, vgap, split = 0.55, 0.92, 0.52, 0.215, 0.10
    cw = (st.W - left - 0.02 - 3 * split) / 16
    yg = y0 + 2 * h + vgap + 0.145
    yB = yg + 0.62
    y1, rowh = yB + 0.12, 0.335
    fig = st.figure(y1 + 4 * rowh + 0.34)
    ov = fig._ov

    st.panel(fig, 0.0, 0.13, "A", "Every combination")
    st.colourbar(fig, st.W - 0.15, PAIR, "Final correlation")
    for g, (attention, name) in enumerate(ATTENTION):
        x = left + g * (4 * cw + split)
        patterns = [frozenset(attention + mlp) for mlp in MLP]
        for i, o in enumerate(PAIR):
            y = y0 + i * (h + vgap)
            matrix(st.at(fig, x, y, 4 * cw, h), o, [arms[o][p] for p in patterns])
            for j, p in enumerate(patterns):
                st.text(fig, x + (j + 0.5) * cw, y - 0.045, str(AN.acquired(arms[o][p])[0]), st.FS_TICK, ha="center")
        for j, p in enumerate(patterns):
            st.glyph(ov, x + (j + 0.5) * cw, yg, frozen=p, s=0.095)
        ov.plot([x + 0.03, x + 4 * cw - 0.03], [yg + 0.155] * 2, color=st.LINE, lw=0.8, solid_capstyle="butt")
        st.text(fig, x + 2 * cw, yg + 0.285, name, st.FS_TICK, ha="center")
    for i, o in enumerate(PAIR):
        y = y0 + i * (h + vgap)
        st.text(fig, left - 0.05, y - 0.045, "acquired", st.FS_TICK, ha="right")
        st.named_up(fig, 0.13, y + h / 2, o)
        st.text(fig, 0.36, y + h / 2, f"{len(arms[o][frozenset()])} runs", st.FS_TICK, ha="center", va="center", rotation=90)
    st.text(fig, left - 0.05, yg + 0.045, "blocks", st.FS_TICK, ha="right")
    st.text(fig, left - 0.05, yg + 0.285, "attention", st.FS_TICK, ha="right")

    st.panel(fig, 0.0, yB, "B", "Effect per block")
    lo, hi, x1, gap = -1.06, 0.80, 1.33, 0.16
    wide = (st.W - 0.02 - x1 - gap) / 2
    unit = wide / (hi - lo)
    for i in range(0, 4, 2):
        fig._bg.add_patch(st.Rectangle((0, y1 + i * rowh), st.W - 0.02, rowh, fc=st.BAND, ec="none"))
    for i, (b, name) in enumerate(ROWS):
        y = y1 + (i + 0.5) * rowh
        st.glyph(ov, 0.14, y, frozen=(b,), s=0.092, gap=0.018)
        st.text(fig, 0.31, y + 0.042, name, st.FS_TICK)
    out, yk = [], y1 + 4 * rowh + 0.15
    for c, o in enumerate(PAIR):
        x = x1 + c * (wide + gap)
        ax = st.at(fig, x, y1, wide, 4 * rowh)
        ax.patch.set_alpha(0)
        ax.axvline(0, color=st.AXIS, lw=0.8, zorder=1)
        for i, (b, name) in enumerate(ROWS):
            P = pairs(arms[o], b)
            off = st.spread([p[3] for p in P], 0.66, 0.066)
            for (rest, before, after, d, low, high), dy in zip(P, off):
                trains = not {"m0", "m1"} <= rest | {b}
                st.dot(ax, d, i + dy, o, filled=trains, ms=5.7 if trains else 4.6)
                if o == "muon" and trains and LAYER0 in (rest, rest | {b}):
                    st.glyph(ov, x + (d - lo) * unit + (-0.155 if b == "a1" else 0.155), y1 + (i + 0.5 + dy) * rowh, frozen=LAYER0, s=0.072, gap=0.014)
                out.append(
                    {
                        "optimizer": o,
                        "block": name,
                        "other_frozen_blocks": "+".join(sorted(rest)) or "none",
                        "acquired_before": before,
                        "acquired_after": after,
                        "change": d,
                        "ci95_low": low,
                        "ci95_high": high,
                    }
                )
        ax.set(ylim=(3.5, -0.5), yticks=[], xlim=(lo, hi), xticks=[-1, -0.5, 0, 0.5])
        ax.set_xticklabels(["−1", "−0.5", "0", "0.5"])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Change in share of runs", labelpad=2)
        st.named(fig, x + (0 - lo) * unit, yB, o, ha="center")
        ov.plot(0.065 + 0.105 * c, yk - 0.04, st.MARK[o], ms=4.6, mfc="white", mec=st.OPT[o], mew=1.2)
    st.text(fig, 0.245, yk, "no trained MLP", st.FS_TICK)

    name = lambda p: "+".join(sorted(p)) or "none"  # noqa: E731
    st.table(
        "6A",
        [
            {"optimizer": o, "frozen": name(p), "seed": r.seed, "final_degree4_correlation": float(r.top)}
            for o in PAIR
            for attention, _ in ATTENTION
            for p in (frozenset(attention + mlp) for mlp in MLP)
            for r in arms[o][p]
        ],
    )
    st.table("6B", out)
    st.save(fig, "6")
