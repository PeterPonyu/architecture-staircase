"""Appendix: how much one seed says. Ten seeds, each trained four times from initial weights that differ by a relative 1e-6.

A  degree-4 correlation over training, grouped by seed, with the outcome of each run on the right
B  largest difference among the four correlations between a changed run and the unchanged run of its seed
C  final degree-4 correlation of the four runs of each seed
"""

import numpy as np

from . import style as st


def one_only(a, b):
    return (a.status == "acquired") != (b.status == "acquired")


def difference(a, b):
    """Largest difference among the four correlations of two runs, by evaluation."""
    return np.max([np.abs(np.abs(a.rho[k]) - np.abs(b.rho[k])) for k in (1, 2, 3, 4)], 0)


def draw(src):
    seeds = {}
    for o, by_seed in src.replicates.items():
        g = [sorted(v, key=lambda r: r.repeat) for v in by_seed.values()]
        seeds[o] = sorted(g, key=lambda v: (-sum(r.status == "acquired" for r in v), -np.mean([r.top for r in v])))
    n, m = len(seeds["adamw"]), len(seeds["adamw"][0])
    left, gap, strip = 0.56, 0.20, 0.13
    w = (st.W - left - gap - 0.02) / 2 - strip
    hg, vg, y0 = 0.142, 0.036, 0.42
    h = n * (hg + vg) - vg
    yB, hB, hC = y0 + h + 0.56, 0.86, 0.80
    yC = yB + 0.12 + hB + 0.52
    fig = st.figure(yC + 0.12 + hC + 0.20)
    ov = fig._ov
    st.panel(fig, 0.0, 0.13, "A", "Degree-4 term")
    st.outcome_key(fig, 1.50, 0.13, tuple(seeds))
    st.colourbar(fig, st.W - 0.15, tuple(seeds))
    st.panel(fig, 0.0, yB, "B", "Divergence")
    st.key(fig, 2.30, yB, [([st.OPT[o] for o in seeds], "acquired in one of two"), (st.MUTED, "same outcome in both")], gap=0.14)
    st.panel(fig, 0.0, yC, "C", "Final correlation")
    gaps = []
    for j, (o, g) in enumerate(seeds.items()):
        x = left + j * (w + strip + gap)
        st.named(fig, x, y0 - 0.055, o)
        for i, runs in enumerate(g):
            y = y0 + i * (hg + vg)
            rows = st.rank_runs(runs, 4)
            ax = st.at(fig, x, y, w, hg)
            st.raster(ax, o, rows, 4)
            if i < n - 1:
                ax.set_xticks([])
            else:
                st.steps_axis(ax)
                st.ends(ax)
            for q, r in enumerate(rows):
                ov.add_patch(st.Rectangle((x + w + 0.035, y + q * hg / m), 0.09, hg / m - 0.005, fc=st.STATUS[o][r.status], ec="none"))
        ax = st.at(fig, x, yB + 0.12, w + strip, hB)
        for v in g:
            for r in v[1:]:
                f, d = one_only(v[0], r), difference(v[0], r)
                gaps += [
                    {"optimizer": o, "seed": r.seed, "repeat": r.repeat, "step": int(s), "largest_difference": q}
                    for s, q in zip(r.steps, d)
                ]
                ax.plot(
                    r.steps,
                    np.maximum(d, 1e-9),
                    color=st.OPT[o] if f else st.MUTED,
                    lw=1.1 if f else 0.8,
                    alpha=0.9 if f else 0.6,
                    zorder=4 if f else 3,
                )
        ax.set_yscale("log")
        ax.set(xlim=(0, 1500), ylim=(1e-8, 2), yticks=[1e-8, 1e-6, 1e-4, 1e-2, 1], xticks=[0, 500, 1000, 1500])
        ax.set_yticklabels(["$10^{-8}$", "$10^{-6}$", "$10^{-4}$", "$10^{-2}$", "1"] if j == 0 else [])
        ax.set_xticklabels(["0", "500", "1,000", "1,500"])
        st.ends(ax)
        ax.minorticks_off()
        ax.grid(axis="y", color=st.GRID, lw=0.6)
        ax.set_xlabel("Training step", labelpad=2)
        ax = st.at(fig, x, yC + 0.12, w + strip, hC)
        ax.axhspan(0.3, 0.6, color=st.SHADES[o][0], lw=0)
        for i, runs in enumerate(g):
            v = [r.top for r in runs]
            ax.plot([i, i], [min(v), max(v)], color=st.AXIS, lw=1.0, zorder=3)
            for r, dx in zip(runs, st.spread(np.array(v), 0.22, 0.035)):
                ax.plot(i + dx, r.top, "o", ms=4.6, mfc=st.STATUS[o][r.status], mec="white", mew=0.5, zorder=5, clip_on=False)
        ax.set(xlim=(-0.6, n - 0.4), ylim=(0, 0.6), xticks=[])
        ax.set_yticks([0, 0.3, 0.6], ["0", "0.3", "0.6"] if j == 0 else [])
        ax.set_xlabel("Seeds, same order as in A", labelpad=3)
    st.text(fig, left - 0.10, y0 + h / 2, f"{n} seeds, {m} runs each", ha="center", va="center", rotation=90)
    st.text(fig, 0.10, yB + 0.12 + hB / 2, "Difference", ha="center", va="center", rotation=90)
    st.text(fig, 0.10, yC + 0.12 + hC / 2, "Correlation", ha="center", va="center", rotation=90)
    st.table("12AC", [t for o, g in seeds.items() for v in g for r in v for t in st.long([r], (1, 2, 3, 4), optimizer=o, repeat=r.repeat)])
    st.table("12B", gaps)
    st.save(fig, "12")
