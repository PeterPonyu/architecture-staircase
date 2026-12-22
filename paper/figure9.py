"""When structure emerges: an induction task and a degree-3 term trained alone.

A  in-context score over training, one row per run, by context length and optimizer
B  step at which the score reaches 0.5
C  the same step relative to AdamW (ratio of medians, bootstrap 95% intervals)
D  correlation with a degree-3 term trained alone, one row per run
"""

import numpy as np
from matplotlib.colors import Normalize

from analysis import statistics as AN
from analysis.data import OPTS

from . import style as st

UNIT = Normalize(0, 1)


def draw(src):
    ind = src.induction
    Ls = list(ind)
    left, gap, hb, vb, y0 = 0.68, 0.13, 0.31, 0.045, 0.40
    w = (st.W - left - 0.03 - 2 * gap) / 3
    yb = y0 + 3 * hb + 2 * vb
    y2, h2 = yb + 0.55, 1.10
    top = y2 + 0.12
    fig = st.figure(top + h2 + 0.34)

    st.panel(fig, 0.0, 0.13, "A", "Copying")
    st.colourbar(fig, st.W - 0.10, OPTS, "In-context score", ticks=(0, 0.5, 1), vmax=1, more=False, w=0.66)
    for j, L in enumerate(Ls):
        x = left + j * (w + gap)
        st.text(fig, x, y0 - 0.055, f"{L} tokens")
        for i, o in enumerate(OPTS):
            runs = sorted(ind[L][o], key=lambda r: (np.inf if r.emergence is None else r.emergence, -r.score[1:4].max()))
            ax = st.at(fig, x, y0 + i * (hb + vb), w, hb)
            st.log_raster(
                ax, o, runs[0].steps, [np.clip(r.score, 0, 1) for r in runs], 5, 3000, norm=UNIT, ticks=(10, 100, 1000), labels=i == 2
            )
        st.text(fig, x + w / 2, yb + 0.29, "Training step", ha="center")
    for i, o in enumerate(OPTS):
        st.named(fig, left - 0.07, y0 + i * (hb + vb) + hb / 2 + 0.045, o, ha="right")

    # B: emergence step per run
    st.panel(fig, 0.0, y2, "B", "Emergence")
    ax = st.at(fig, 0.53, top, 1.28, h2)
    for o, dx in zip(OPTS, (-0.2, 0.0, 0.2)):
        med = []
        for i, L in enumerate(Ls):
            t = np.array([r.emergence for r in ind[L][o] if r.emergence is not None], float)
            ax.plot(i + dx + st.spread(np.log10(t), 0.10, 0.02), t, st.MARK[o], ms=2.6, mfc=st.OPT[o], mec="none", alpha=0.5)
            med.append(np.median(t))
        ax.plot(np.arange(len(Ls)) + dx, med, color=st.OPT[o], lw=1.1)
        for i, m in enumerate(med):
            st.dot(ax, i + dx, m, o, ms=5.4)
    ax.set_yscale("log")
    ax.set(ylim=(22, 700), yticks=[30, 100, 300], xlim=(-0.45, len(Ls) - 0.55), xticks=range(len(Ls)))
    ax.set_yticklabels(["30", "100", "300"])
    ax.set_xticklabels(Ls)
    ax.minorticks_off()
    ax.grid(axis="y", color=st.GRID, lw=0.6)
    ax.set_xlabel("Context, tokens", labelpad=2)
    ax.set_ylabel("Training step", labelpad=2)

    # C: ratio to AdamW
    xC = 1.98
    st.panel(fig, xC, y2, "C", "Relative step")
    ax = st.at(fig, xC + 0.34, top, 1.12, h2)
    ax.axhline(1, color=st.LINE, lw=0.8, ls=(0, (4, 2.5)))
    ax.text(len(Ls) - 0.58, 1.07, "AdamW", ha="right", va="bottom", fontsize=st.FS_TICK)
    ratios = []
    for o, dx in (("muon", -0.12), ("sgdm", 0.12)):
        for i, L in enumerate(Ls):
            t = {q: np.array([np.inf if r.emergence is None else r.emergence for r in ind[L][q]], float) for q in (o, "adamw")}
            g = AN.rng_for(f"ind {o} {L}")
            q = np.median(g.choice(t[o], (AN.BOOT, len(t[o]))), 1) / np.median(g.choice(t["adamw"], (AN.BOOT, len(t["adamw"]))), 1)
            lo, hi = np.percentile(q[~np.isnan(q)], [2.5, 97.5], method="nearest")
            ratios.append(
                {"tokens": L, "optimizer": o, "ratio_to_adamw": np.median(t[o]) / np.median(t["adamw"]), "ci95_low": lo, "ci95_high": hi}
            )
            ax.plot([i + dx] * 2, [lo, hi], color=st.OPT[o], lw=1.5)
            st.dot(ax, i + dx, np.median(t[o]) / np.median(t["adamw"]), o, ms=5)
    ax.set_yscale("log")
    ax.set(ylim=(0.21, 7), yticks=[0.25, 0.5, 1, 2, 4], xlim=(-0.45, len(Ls) - 0.55), xticks=range(len(Ls)))
    ax.set_yticklabels(["¼×", "½×", "1×", "2×", "4×"])
    ax.set_xticklabels(Ls)
    ax.minorticks_off()
    ax.grid(axis="y", color=st.GRID, lw=0.6)
    ax.set_xlabel("Context, tokens", labelpad=2)

    # D: a degree-3 term alone
    xD = 3.68
    st.panel(fig, xD, y2, "D", "Single term")
    hd = (h2 - 2 * vb) / 3
    for i, o in enumerate(OPTS):
        runs = sorted(src.isolated[o], key=lambda r: r.half(3, after=0) if r.learned(3) else 9e9)
        y = top + i * (hd + vb)
        ax = st.at(fig, xD + 0.70, y, st.W - xD - 0.73, hd)
        st.log_raster(ax, o, runs[0].steps, [np.abs(r.rho[3]) for r in runs], 25, 4000, norm=UNIT, ticks=(50, 400, 4000), labels=i == 2)
        st.named(fig, xD + 0.63, y + hd / 2 + 0.045, o, ha="right")
        if i == 2:
            ax.set_xlabel("Training step", labelpad=2)
    st.table(
        "9A",
        [
            {"tokens": L, "optimizer": o, "seed": r.seed, "step": int(s), "in_context_score": float(v)}
            for L in Ls
            for o in OPTS
            for r in ind[L][o]
            for s, v in zip(r.steps, r.score)
        ],
    )
    st.table(
        "9B", [{"tokens": L, "optimizer": o, "seed": r.seed, "emergence_step": r.emergence} for L in Ls for o in OPTS for r in ind[L][o]]
    )
    st.table("9C", ratios)
    st.table("9D", [r for o in OPTS for r in st.long(src.isolated[o], (3,), optimizer=o)])
    st.save(fig, "9")
