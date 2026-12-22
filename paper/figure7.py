"""Order in which the four terms are learned under three optimizers (unfrozen runs of the main setting).

A  correlation with each term on a logarithmic step axis; a run keeps its row in all four bands;
   the line steps through the median half-learning times of the runs that learned each degree
B  the same half-learning times, one mark per run, and their medians
C  staircase index of every run from evaluations every 50 steps, mean and 95% interval
D  differences between the mean indices: 90% interval (thick) and Holm-adjusted interval (thin) against the margin
E  the same for the ratio of the spacings of degrees 2 and 3
"""

import math

import numpy as np
from scipy import stats

from analysis import statistics as AN
from analysis.data import OPTS

from . import style as st

PAIRS = (("adamw", "sgdm"), ("adamw", "muon"), ("muon", "sgdm"))


def joint_order(runs):
    """One row order for all four bands: by final outcome of degree 4, then degree 3, then onset."""
    lvl = {"acquired": 0, "partial": 1, "failed": 2}
    return sorted(
        runs,
        key=lambda r: (lvl[st.state(r, 4)], lvl[st.state(r, 3)], st.onset(r, 4) if st.state(r, 4) == "acquired" else 0, st.onset(r, 3)),
    )


def half_times(runs, k):
    t = [r.half(k, after=0) for r in runs if r.learned(k)]
    return np.array([x for x in t if x is not None], float)


def compare(ax, values, margin, scale=float):
    """Differences of the means of all pairs against the margin; `scale` turns logarithms into ratios."""
    ax.axvspan(scale(-margin), scale(margin), color="#e9ecf1", lw=0)
    ax.axvline(scale(0), color=st.AXIS, lw=0.8)
    ps = [AN.tost(values[a], values[b], margin)["p"] for a, b in PAIRS]
    rank, out = {i: r for r, i in enumerate(np.argsort(ps))}, []
    for i, (a, b) in enumerate(PAIRS):
        d, se, df = AN.welch(values[a], values[b])
        q90, qh, q95 = (stats.t.ppf(1 - x, df) * se for x in (0.05, 0.05 / (3 - rank[i]), 0.025))
        st.interval(ax, scale(d - qh), scale(d + qh), i, st.MUTED, lw=1.0, zorder=4)
        st.interval(ax, scale(d - q90), scale(d + q90), i, st.INK, lw=2.6, zorder=4)
        ax.plot(scale(d), i, "o", ms=4.8, mfc=st.INK, mec="white", mew=0.8, zorder=6)
        out.append(
            {
                "pair": f"{st.NAME[a]}, {st.NAME[b]}",
                "value": scale(d),
                **{
                    f"{name}_{end}": scale(d + f * q)
                    for name, q in (("ci95", q95), ("ci90", q90), ("holm", qh))
                    for end, f in (("low", -1), ("high", 1))
                },
                "tost_p": ps[i],
                "margin": scale(margin),
            }
        )
    ax.set(ylim=(2.5, -0.5), yticks=[])
    ax.spines["left"].set_visible(False)
    return out


def draw(src):
    order, fine = src.order, src.order_fine
    steps = np.array(fine["adamw"][0].steps)
    first = int(steps[1])
    ticks = [t for t in (5, 50, 500, 4000) if t >= first]
    left, gap, hb, vb, top = 0.31, 0.13, 0.43, 0.03, 0.48
    w = (st.W - left - 0.03 - 2 * gap) / 3
    hA = 4 * hb + 3 * vb
    yB = top + hA + 0.55
    h2 = 1.74
    fig = st.figure(yB + 0.11 + h2 + 0.35)
    half = {o: {k: half_times(fine[o], k) for k in (1, 2, 3, 4)} for o in OPTS}

    st.panel(fig, 0.0, 0.13, "A", "All terms")
    st.colourbar(fig, st.W - 0.15, OPTS)
    x0, x1 = first / 2, 4000
    shown = np.unique(np.abs(steps[:, None] - np.geomspace(x0, x1, 200)).argmin(0))  # evaluations nearest to 200 points of the axis
    for i, o in enumerate(OPTS):
        runs, x = joint_order(fine[o]), left + i * (w + gap)
        st.named(fig, x, top - 0.06, o)
        for j, k in enumerate((4, 3, 2, 1)):
            ax = st.at(fig, x, top + j * (hb + vb), w, hb)
            st.log_raster(ax, o, steps[shown], [np.abs(r.rho[k][shown]) for r in runs], x0, x1, labels=k == 1, ticks=ticks)
        ax = st.at(fig, x, top, w, hA)
        ax.patch.set_alpha(0)
        ax.axis("off")
        ax.set(xlim=np.log10([x0, x1]), ylim=(hA, 0))
        bands = [((4 - k) * (hb + vb) - vb / 2 * (k < 4), (4 - k) * (hb + vb) + hb + vb / 2 * (k > 1)) for k in (1, 2, 3, 4)]
        st.stair(ax, [np.log10(np.median(half[o][k])) for k in (1, 2, 3, 4)], bands)
        st.text(fig, x + w / 2, top + hA + 0.29, "Training step", ha="center")
    for j, k in enumerate((4, 3, 2, 1)):
        st.text(fig, left - 0.06, top + j * (hb + vb) + hb / 2 + 0.045, str(k), ha="right")
    st.text(fig, 0.10, top + hA / 2, "Degree", ha="center", va="center", rotation=90)

    # B: half-learning times
    wB = 2.42
    st.panel(fig, 0.0, yB, "B", "Half-learning times")
    ax = st.at(fig, left, yB + 0.11, wB, h2)
    for g in (1.5, 2.5, 3.5):
        ax.axhline(g, color=st.GRID, lw=0.8)
    off = dict(zip(OPTS, (0.27, 0.0, -0.27)))
    for o in OPTS:
        med = []
        for k in (1, 2, 3, 4):
            t = half[o][k]
            ax.plot(
                t, k + off[o] + st.spread(np.log10(t), 0.10, 0.028), st.MARK[o], ms=1.9, mfc=st.OPT[o], mec="none", alpha=0.42, zorder=3
            )
            med.append((np.median(t), k + off[o]))
        ax.plot(*zip(*med), color=st.OPT[o], lw=1.0, zorder=4)
        for m, y in med:
            st.dot(ax, m, y, o, ms=5.6, zorder=6)
    ax.set_xscale("log")
    ax.set(xlim=(0.76 * first, 4400), xticks=ticks, ylim=(0.5, 4.5), yticks=[1, 2, 3, 4])
    ax.set_xticklabels([f"{t:,}" for t in ticks])
    ax.minorticks_off()
    ax.tick_params(axis="y", length=0, labelsize=st.FS)
    ax.set_xlabel("Training step", labelpad=2)
    st.text(fig, 0.10, yB + 0.11 + h2 / 2, "Degree", ha="center", va="center", rotation=90)

    # C: staircase index
    xC, xr = 3.02, 3.62
    wr = st.W - xr - 0.06
    st.panel(fig, xC, yB, "C", "Staircase index")
    ax = st.at(fig, xr, yB + 0.09, wr, 0.66)
    si = {o: np.array([v for v in (r.si() for r in order[o]) if v is not None]) for o in OPTS}
    ax.axvline(1, color=st.LINE, lw=0.9, ls=(0, (4, 2.5)))
    for i, o in enumerate(OPTS):
        v = si[o]
        ax.plot(v, i + st.spread(v, 0.30, 0.12), st.MARK[o], ms=1.9, mfc=st.OPT[o], mec="none", alpha=0.42)
        m, h95 = v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        st.interval(ax, m - h95, m + h95, i, st.OPT[o], lw=1.6, zorder=5)
        st.dot(ax, m, i, o, ms=6, zorder=6)
        st.text(fig, xr - 0.08, yB + 0.09 + (i + 0.5) * 0.66 / 3 + 0.045, st.NAME[o], st.FS_TICK, ha="right")
    ax.set(ylim=(2.5, -0.5), yticks=[], xlim=(0, 8), xticks=[1, 2, 4, 6, 8])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Mean ratio of successive times", labelpad=2)

    # D, E: the two criteria of equivalence
    yD, xd, wd, xe = yB + 1.27, 3.94, 0.80, 4.90
    high = yB + 0.11 + h2 - yD - 0.10
    st.panel(fig, xC, yD, "D", "Index difference")
    st.panel(fig, xe - 0.16, yD, "E", "Spacing ratio")
    ax = st.at(fig, xd, yD + 0.10, wd, high)
    effects = [{"measure": "staircase index, difference", **r} for r in compare(ax, si, AN.SI_MARGIN)]
    ax.set(xlim=(-1.8, 1.8), xticks=[-1.5, 0, 1.5])
    ax.set_xticklabels(["−1.5", "0", "1.5"])
    ax.set_xlabel("First − second", labelpad=2)
    ax = st.at(fig, xe, yD + 0.10, st.W - xe - 0.03, high)
    ax.set_xscale("log")
    logs = {o: [math.log(r.half(3, after=0) / r.half(2, after=0)) for r in fine[o] if r.learned(2, 3)] for o in OPTS}
    effects += [{"measure": "spacing t3/t2, ratio", **r} for r in compare(ax, logs, AN.SPACING_MARGIN, math.exp)]
    ax.set(xlim=(0.42, 2.38), xticks=[0.5, 1, 2])
    ax.set_xticklabels(["0.5", "1", "2"])
    ax.minorticks_off()
    ax.set_xlabel("First / second", labelpad=2)
    for i, (a, b) in enumerate(PAIRS):
        st.text(fig, xd - 0.07, yD + 0.10 + (i + 0.5) * high / 3 + 0.045, f"{st.NAME[a]}, {st.NAME[b]}", st.FS_TICK, ha="right")
    st.table("7A", [r for o in OPTS for r in st.long(fine[o], (1, 2, 3, 4), shown=shown, optimizer=o)])
    st.table(
        "7BC",
        [
            {
                "optimizer": o,
                "seed": r.seed,
                **{f"half_time_degree{k}": r.half(k, after=0) if r.learned(k) else None for k in (1, 2, 3, 4)},
                "staircase_index": q.si(),
            }
            for o in OPTS
            for r, q in zip(fine[o], order[o])
        ],
    )
    st.table("7DE", effects)
    st.save(fig, "7")
