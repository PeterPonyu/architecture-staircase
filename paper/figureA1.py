"""Appendix: how much of the weight change lies in an idealized three-direction induction subspace.

A  share of the weight change between successive evaluations, median and interquartile range over runs, against the share
   expected for a random change of the same weights (dashed)
B  principal components of the weight trajectory needed for 90% of its variance
"""

import numpy as np

from . import style as st

EXPECTED = 3 / (6 * 128**2)  # three directions among the weights of the six matrices that they involve
SWEEPS = (("main", "o", st.SHADES["adamw"][4], "main sweep"), ("second", "D", st.SHADES["adamw"][2], "second sweep"))


def draw(src):
    rows = src.subspace
    Ls = sorted({r["L"] for r in rows})
    y0, h = 0.25, 0.80
    fig = st.figure(y0 + h + 0.35)

    st.panel(fig, 0.0, 0.13, "A", "Captured share")
    ax = st.at(fig, 0.60, y0, 2.45, h)
    ax.axhline(100 * EXPECTED, color=st.INK, lw=1.0, ls=(0, (4, 2.5)))
    ax.text(14000, 100 * EXPECTED * 1.15, "random change", ha="right", va="bottom", fontsize=st.FS_TICK)
    shares = []
    for sweep, m, c, _ in SWEEPS:
        runs = [r for r in rows if r["sweep"] == sweep]
        steps, v = runs[0]["steps"], 100 * np.array([r["share"] for r in runs])
        edges = np.unique(np.geomspace(steps[0], steps[-1] + 1, 40).astype(int))  # evaluations pooled in equal log steps
        for a, b in zip(edges, edges[1:]):
            k = (steps >= a) & (steps < b)
            if k.any():
                lo, mid, hi = np.percentile(np.median(v[:, k], 1), [25, 50, 75])
                shares.append(
                    {
                        "sweep": sweep,
                        "step": float(np.exp(np.log(steps[k]).mean())),
                        "runs": len(runs),
                        "median_percent": mid,
                        "q25_percent": lo,
                        "q75_percent": hi,
                    }
                )
        t = [s for s in shares if s["sweep"] == sweep]
        x = [s["step"] for s in t]
        ax.fill_between(x, [s["q25_percent"] for s in t], [s["q75_percent"] for s in t], color=c, alpha=0.20, lw=0)
        ax.plot(x, [s["median_percent"] for s in t], color=c, lw=1.5)
        ax.plot(x[::5], [s["median_percent"] for s in t][::5], m, ms=4.0 if m == "o" else 3.6, mfc=c, mec="white", mew=0.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(xlim=(9, 16000), ylim=(0.0012, 3), xticks=[10, 100, 1000, 10000], yticks=[0.01, 0.1, 1])
    ax.set_xticklabels(["10", "100", "1,000", "10,000"])
    ax.set_yticklabels(["0.01%", "0.1%", "1%"])
    ax.minorticks_off()
    ax.grid(axis="y", color=st.GRID, lw=0.6)
    ax.set_xlabel("Training step", labelpad=2)

    xB = 3.30
    st.panel(fig, xB, 0.13, "B", "Components")
    ax = st.at(fig, xB + 0.24, y0, st.W - xB - 0.30, h)
    for i, L in enumerate(Ls):
        for sweep, m, c, _ in SWEEPS:
            v = [r["dim"] for r in rows if r["sweep"] == sweep and r["L"] == L]
            for d in set(v):
                n = v.count(d)
                xs = i + (-0.17 if sweep == "main" else 0.2) + (np.arange(n) % 3 - (min(n, 3) - 1) / 2) * 0.12
                ys = d + (np.arange(n) // 3 - ((n - 1) // 3) / 2) * 0.24
                ax.plot(xs, ys, m, ms=3.6 if m == "o" else 3.2, mfc=c, mec="white", mew=0.4)
    ax.set(xlim=(-0.5, len(Ls) - 0.5), ylim=(0.6, 5.6), xticks=range(len(Ls)), yticks=range(1, 6))
    ax.set_xticklabels(Ls)
    ax.grid(axis="y", color=st.GRID, lw=0.6)
    ax.set_xlabel("Context, tokens", labelpad=2)
    st.marker_key(fig, 1.38, 0.13, [({"marker": m, "ms": 4.4, "color": c, "ls": "none"}, name) for _, m, c, name in SWEEPS], gap=0.12)
    st.table("A1A", shares)
    st.table(
        "A1B",
        [{"sweep": r["sweep"], "tokens": r["L"], "batch_size": r["batch"], "seed": r["seed"], "components_90": r["dim"]} for r in rows],
    )
    st.save(fig, "A1")
