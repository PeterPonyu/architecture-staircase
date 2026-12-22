"""Freezing attention or MLP blocks in the main setting.

A  correlation with the degree-4 term over training, one row per run, outcomes counted on the right
B  number of runs that learned each degree
C  share of runs at 0.3 or more over training
D  risk difference, frozen minus unfrozen, with Newcombe 95% intervals; the MLP rows use the seeds of both arms
"""

import numpy as np

from analysis import statistics as AN
from analysis.data import ARMS, PAIR, matched, share

from . import style as st


def draw(src):
    core = src.core
    left, side, gap = 0.27, 0.26, 0.09
    w = (st.W - left - 3 * side - 2 * gap) / 3
    yA, hA, vA = 0.62, 1.12, 0.09
    yB = yA + 2 * hA + vA + 0.58
    y2, h2 = yB + 0.40, 0.92
    fig = st.figure(y2 + h2 + 0.41)

    # A: every run
    st.panel(fig, 0.0, 0.13, "A", "Degree-4 term")
    st.outcome_key(fig, 1.50, 0.13, PAIR)
    st.colourbar(fig, st.W - 0.15, PAIR)
    for j, a in enumerate(ARMS):
        x = left + j * (w + side + gap)
        st.head(fig, x, 0.445, st.HEAD[a], f"{len(core['adamw'][a])} runs", frozen=ARMS[a])
        for i, o in enumerate(PAIR):
            y = yA + i * (hA + vA)
            ax = st.at(fig, x, y, w, hA)
            st.raster(ax, o, st.rank_runs(core[o][a], 4), 4)
            st.steps_axis(ax, label=False)
            st.ends(ax)
            if i == 0:
                ax.tick_params(labelbottom=False, bottom=False)
            st.outcomes(fig, o, x + w + 0.03, y, hA, core[o][a], 4)
        st.text(fig, x + w / 2, yA + 2 * hA + vA + 0.29, "Training step", ha="center")
    for i, o in enumerate(PAIR):
        st.named_up(fig, 0.13, yA + i * (hA + vA) + hA / 2, o)

    # B: every degree
    st.panel(fig, 0.0, yB, "B", "Terms learned")
    cw, rows, yM, hM = 0.232, [], y2 - 0.13, h2 + 0.13
    for i, o in enumerate(PAIR):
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
            st.text(fig, x + (j + 0.5) * cw, y2 + h2 + 0.33, str(n), st.FS_TICK, ha="center")
    for q, k in enumerate((4, 3, 2, 1)):
        st.text(fig, 0.30, yM + (q + 0.5) * hM / 4 + 0.043, str(k), st.FS_TICK, ha="right")
    st.text(fig, 0.13, yM + hM / 2, "Degree", ha="center", va="center", rotation=90)
    st.text(fig, 0.30, y2 + h2 + 0.33, "runs", st.FS_TICK, ha="right")

    # C: the same outcome over training
    xC, wC = 2.40, 0.74
    st.panel(fig, 2.06, yB, "C", "Time course")
    xk = 2.44
    for a in ARMS:
        fig._ov.plot([xk, xk + 0.17], [yB + 0.155] * 2, lw=1.6, solid_capstyle="butt", **{"color": st.INK, **st.STYLE[a]})
        st.glyph(fig._ov, xk + 0.285, yB + 0.155, frozen=ARMS[a], s=0.070, gap=0.014)
        xk += 0.54
    for i, o in enumerate(PAIR):
        ax = st.at(fig, xC + i * (wC + 0.11), y2, wC, h2)
        st.curves(ax, o, core[o], 4, share)
        ax.set_xticklabels(["0", "", "4,000"])
        st.ends(ax)
        ax.set_yticklabels(["0", "0.5", "1"] if i == 0 else [])
        st.named(fig, xC + i * (wC + 0.11), y2 - 0.05, o)
    st.text(fig, 2.115, y2 + h2 / 2, "Share of runs", ha="center", va="center", rotation=90)
    st.text(fig, xC + wC + 0.055, y2 + h2 + 0.33, "Training step", ha="center")

    # D: size of the effect
    xD, x0 = 4.20, 4.52
    st.panel(fig, xD, yB, "D", "Effect")
    st.marker_key(
        fig, x0 - 0.02, yB + 0.19, [({"marker": st.MARK[o], "ms": 5, "color": st.OPT[o], "ls": "none"}, st.NAME[o]) for o in PAIR], gap=0.12
    )
    ax = st.at(fig, x0, y2 - 0.10, st.W - x0 - 0.08, h2 + 0.10)
    ax.axvline(0, color=st.AXIS, lw=0.8)
    effects = []
    for i, a in enumerate(("attention", "mlp")):
        for o, dy in zip(PAIR, (-0.17, 0.17)):
            none = core[o]["none"] if a == "attention" else matched(core[o])
            (p, n), (q, m) = AN.acquired(none), AN.acquired(core[o][a])
            d, lo, hi = AN.newcombe(p, n, q, m)
            effects.append(
                {
                    "optimizer": o,
                    "frozen": a,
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
            st.interval(ax, lo, hi, i + dy, st.OPT[o], lw=1.7)
            st.dot(ax, d, i + dy, o, ms=6)
        st.glyph(fig._ov, xD + 0.13, y2 - 0.10 + (i + 0.5) * (h2 + 0.10) / 2, frozen=ARMS[a])
    ax.set(ylim=(1.5, -0.5), yticks=[], xlim=(-0.62, 0.72), xticks=[-0.5, 0, 0.5])
    ax.set_xticklabels(["−0.5", "0", "0.5"])
    ax.spines["left"].set_visible(False)
    st.text(fig, x0 + (st.W - x0 - 0.08) / 2, y2 + h2 + 0.33, "Risk difference", ha="center")

    st.table("2A", [r for o in PAIR for a in ARMS for r in st.long(core[o][a], (1, 2, 3, 4), optimizer=o, frozen=a)])
    st.table("2B", rows)
    st.table(
        "2C", [{"optimizer": o, "frozen": a, "step": int(t), "share": v} for o in PAIR for a in ARMS for t, v in zip(*share(core[o][a], 4))]
    )
    st.table("2D", effects)
    st.save(fig, "2")
