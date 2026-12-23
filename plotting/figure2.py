"""Freezing attention or MLP blocks in the main setting.

A  correlation with the degree-4 term over training, one row per run, outcomes counted on the right
B  number of runs that learned each degree
C  risk difference, frozen minus unfrozen, with Newcombe 95% intervals; open marks are the networks with new seeds
"""

import numpy as np

from analysis import statistics as AN
from analysis.data import ARMS, OPTS, PAIR, matched

from . import style as st


def draw(src):
    core = src.core
    left, side, gap = 0.27, 0.26, 0.09
    w = (st.W - left - 3 * side - 2 * gap) / 3
    yA, hA, vA = 0.62, 0.90, 0.08
    low = yA + 3 * hA + 2 * vA
    yB = low + 0.58
    y2, h2 = yB + 0.27, 1.05
    fig = st.figure(y2 + h2 + 0.40)

    # A: every run
    st.panel(fig, 0.0, 0.13, "A", "Degree-4 term")
    st.outcome_key(fig, 1.42, 0.13, OPTS)
    st.colourbar(fig, st.W - 0.15, OPTS)
    for j, a in enumerate(ARMS):
        x = left + j * (w + side + gap)
        st.head(fig, x, 0.445, st.HEAD[a], f"{len(core['adamw'][a])} runs", frozen=ARMS[a])
        for i, o in enumerate(OPTS):
            y = yA + i * (hA + vA)
            ax = st.at(fig, x, y, w, hA)
            st.raster(ax, o, st.rank_runs(core[o][a], 4), 4)
            st.steps_axis(ax, label=False)
            st.ends(ax)
            if i < 2:
                ax.tick_params(labelbottom=False, bottom=False)
            st.outcomes(fig, o, x + w + 0.03, y, hA, core[o][a], 4)
        st.text(fig, x + w / 2, low + 0.29, "Training step", ha="center")
    for i, o in enumerate(OPTS):
        st.named_up(fig, 0.13, yA + i * (hA + vA) + hA / 2, o)

    # B: every degree
    st.panel(fig, 0.0, yB, "B", "Terms learned")
    cw, rows, yM, hM = 0.232, [], y2 + 0.05, h2 - 0.05
    for i, o in enumerate(OPTS):
        x = 0.36 + i * (3 * cw + 0.10)
        M = np.array([[sum(r.learned(k) for r in core[o][a]) / len(core[o][a]) for a in ARMS] for k in (4, 3, 2, 1)])
        ax = st.at(fig, x, yM, 3 * cw, hM)
        ax.imshow(M, aspect="auto", cmap=st.LEARNED[o], vmin=0, vmax=1, extent=(0, 3, 4, 0), interpolation="nearest")
        ax.set(xlim=(0, 3), ylim=(4, 0), xticks=[], yticks=[])
        st.ruled(ax, xs=(1, 2), ys=(1, 2, 3), lw=1.0)
        for s in ax.spines.values():
            s.set_visible(False)
        st.named(fig, x, yM - 0.05, o)
        for j, a in enumerate(ARMS):
            n = len(core[o][a])
            for q, k in enumerate((4, 3, 2, 1)):
                c = sum(r.learned(k) for r in core[o][a])
                rows.append({"optimizer": o, "frozen": a, "degree": k, "learned": c, "runs": n})
                ax.text(j + 0.5, q + 0.53, str(c), ha="center", va="center", fontsize=st.FS_CELL, color=st.ink_on(st.LEARNED[o](c / n)))
            st.glyph(fig._ov, x + (j + 0.5) * cw, y2 + h2 + 0.115, frozen=ARMS[a], s=0.078, gap=0.016)
    for q, k in enumerate((4, 3, 2, 1)):
        st.text(fig, 0.30, yM + (q + 0.5) * hM / 4 + 0.043, str(k), st.FS_TICK, ha="right")
    st.text(fig, 0.13, yM + hM / 2, "Degree", ha="center", va="center", rotation=90)

    # C: size of the effect
    xC, x0 = 3.02, 3.36
    st.panel(fig, xC, yB, "C", "Effect")
    st.marker_key(
        fig,
        x0 + 0.62,
        yB,
        [({"marker": "o", "ls": "none", "ms": 5.2, "mfc": st.INK if full else "white", "mec": st.INK, "mew": 1.0}, name) for name, full in (("first runs", True), ("new seeds", False))],
        gap=0.14,
    )
    hC, tall = h2 + 0.14, []
    ax = st.at(fig, x0, y2 - 0.06, st.W - x0 - 0.62, hC)
    ax.axvline(0, color=st.AXIS, lw=0.8)
    y, effects, ticks = 0.0, [], {}
    for a in ("attention", "mlp"):
        top = y
        for o in OPTS:
            pairs = [("first", core[o]["none"] if a == "attention" else matched(core[o]), core[o][a])]
            if a == "attention" and o in PAIR:
                pairs.append(("new", src.replication.core[o]["none"], src.replication.core[o]["attention"]))
            for which, none, frozen in pairs:
                (p, n), (q, m) = AN.acquired(none), AN.acquired(frozen)
                d, lo, hi = AN.newcombe(p, n, q, m)
                effects.append(
                    {
                        "optimizer": o,
                        "frozen": a,
                        "seeds": which,
                        "unfrozen_acquired": p,
                        "unfrozen_runs": n,
                        "frozen_acquired": q,
                        "frozen_runs": m,
                        "risk_difference": d,
                        "ci95_low": lo,
                        "ci95_high": hi,
                        "fisher_p": AN.fisher(p, n, q, m),
                    }
                )
                st.interval(ax, lo, hi, y, st.OPT[o], lw=1.6)
                st.dot(ax, d, y, o, filled=which == "first", ms=6 if which == "first" else 5.2)
                tall.append((y, f"{p} → {q}"))
                y += 1
        ticks[a] = (top + y - 1) / 2
        y += 0.5
    lo, hi = y - 1.0, -0.5
    ax.set(ylim=(lo, hi), yticks=[], xlim=(-0.62, 0.72), xticks=[-0.5, 0, 0.5])
    ax.axhline(ticks["mlp"] - 1.75, color=st.GRID, lw=0.8)
    ax.set_xticklabels(["−0.5", "0", "0.5"])
    ax.spines["left"].set_visible(False)
    at = lambda v: y2 - 0.06 + (v - hi) / (lo - hi) * hC  # noqa: E731
    for v, label in tall:
        st.text(fig, st.W - 0.02, at(v) + 0.042, label, st.FS_TICK, ha="right")
    for a, v in ticks.items():
        st.glyph(fig._ov, xC + 0.13, at(v), frozen=ARMS[a])
    st.text(fig, x0 + (st.W - x0 - 0.62) / 2, y2 + h2 + 0.36, "Change in share of runs", ha="center")

    st.table("2A", [r for o in OPTS for a in ARMS for r in st.long(core[o][a], (1, 2, 3, 4), optimizer=o, frozen=a)])
    st.table("2B", rows)
    st.table("2C", effects)
    st.save(fig, "2")
