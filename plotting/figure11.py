"""Targets with unequal or missing terms.

A  rows are targets, drawn by the weight of each degree; columns are optimizers. Each map stacks the degrees as in
   the order figure; colour is the correlation divided by its value at a perfect fit (1 = fully learned)
B  rank correlation between half-learning time and degree. A term that a run never learns has a half-learning time that only
   reflects noise (often step 0), so runs that learned every term are filled and carry the mean, the others are open
"""

import numpy as np
from matplotlib.colors import Normalize

from analysis.data import OPTS

from . import style as st

FAMILY = (
    ("decaying", "Decaying", {1: 8, 2: 4, 3: 2, 4: 1}),
    ("gapped", "Gapped", {1: 1, 3: 1, 4: 1}),
    ("growing", "Growing", {1: 1, 2: 2, 3: 4, 4: 8}),
)
SHARE = Normalize(0, 1)


def learned_all(r, norm):
    """Every term ends at 0.6 of its perfect-fit correlation or more (0.3 of 0.5 in the main task)."""
    return all(abs(r.rho[k][-1]) * n >= 0.6 for k, n in norm.items())


def order(runs, top, norm):
    a = lambda r, k: abs(r.rho[k][-1]) * norm[k]  # noqa: E731
    front = lambda r, k: next((s for s, v in zip(r.steps, np.abs(r.rho[k]) * norm[k]) if v >= 0.6), 9e9)  # noqa: E731
    return sorted(runs, key=lambda r: (a(r, top) < 0.6, front(r, top) if a(r, top) >= 0.6 else 0, front(r, 3)))


def draw(src):
    T = src.targets
    left, gap, wr = 0.98, 0.10, 0.98
    w = (st.W - left - wr - 0.30 - 2 * gap) / 3
    hb, vb, vgap, y0 = 0.195, 0.016, 0.10, 0.42
    h = 4 * hb + 3 * vb
    H = y0 + 3 * h + 2 * vgap + 0.34
    fig = st.figure(H)
    st.panel(fig, 0.0, 0.13, "A", "Unequal terms")
    st.colourbar(fig, 4.47, OPTS, "Relative correlation", ticks=(0, 0.5, 1), vmax=1, w=0.50)
    xr = st.W - wr - 0.04
    st.panel(fig, xr - 0.12, 0.13, "B", "Rank index")
    st.marker_key(
        fig,
        xr - 0.08,
        y0 - 0.055,
        [
            ({"marker": "o", "ms": 3.6, "mfc": face, "mec": st.INK, "mew": 0.8, "ls": "none"}, label)
            for face, label in ((st.INK, "all"), ("white", "not all"))
        ],
        gap=0.10,
    )
    index = []
    st.text(fig, 0.90, y0 - 0.055, "Weight", st.FS_TICK, ha="right")
    for i, (f, name, a) in enumerate(FAMILY):
        y = y0 + i * (h + vgap)
        size = np.sqrt(sum(v * v for v in a.values()))
        norm = {k: size / v for k, v in a.items()}
        st.text(fig, 0.10, y + h / 2, name, ha="center", va="center", rotation=90)
        for j, k in enumerate((4, 3, 2, 1)):
            yk = y + j * (hb + vb)
            v = a.get(k, 0) / max(a.values())
            ax = st.at(fig, 0.36, yk, 0.54, hb)
            ax.set(xlim=(0, 1), ylim=(0, 1))
            ax.axis("off")
            if v:
                ax.barh(0.5, v, height=0.62, color=st.TRAINED)
            st.text(fig, 0.29, yk + hb / 2 + 0.042, str(k), st.FS_TICK, ha="right")
            for q, o in enumerate(OPTS):
                ax = st.at(fig, left + q * (w + gap), yk, w, hb)
                if k not in a:
                    ax.axis("off")
                    ax.text(0.5, 0.45, "absent", transform=ax.transAxes, ha="center", va="center", fontsize=st.FS_CELL)
                    continue
                runs = order(T[f][o], 4, norm)
                st.log_raster(
                    ax,
                    o,
                    runs[0].steps,
                    [np.abs(r.rho[k]) * norm[k] for r in runs],
                    25,
                    4000,
                    norm=SHARE,
                    labels=i == 2 and k == 1,
                    ticks=(50, 400, 4000),
                )
        if i == 0:
            for q, o in enumerate(OPTS):
                st.named(fig, left + q * (w + gap), y0 - 0.055, o)
        ax = st.at(fig, xr, y, wr, h)
        ax.axvline(0, color=st.AXIS, lw=0.8)
        for j, o in enumerate(OPTS):
            v = [(r.rank_index(), learned_all(r, norm), r) for r in T[f][o]]
            index += [
                {"target": name.lower(), "optimizer": o, "seed": r.seed, "rank_index": q, "all_terms_learned": int(full), "fit": r.fit}
                for q, full, r in v
            ]
            v = [(q, full) for q, full, _ in v if q is not None]
            for (q, full), dy in zip(v, st.spread(np.array([q for q, _ in v]), 0.36, 0.05)):
                ax.plot(
                    q,
                    j + dy,
                    st.MARK[o],
                    ms=2.8,
                    mfc=st.OPT[o] if full else "white",
                    mec=st.OPT[o],
                    mew=0.6,
                    alpha=0.6 if full else 0.75,
                    zorder=4,
                )
            if any(full for _, full in v):
                st.dot(ax, np.mean([q for q, full in v if full]), j, o, ms=6, zorder=6)
        ax.set(xlim=(-1.08, 1.08), ylim=(2.5, -0.5), yticks=[], xticks=[-1, 0, 1])
        ax.set_xticklabels(["−1", "0", "1"] if i == 2 else [])
        ax.spines["left"].set_visible(False)
    for q in range(3):
        st.text(fig, left + q * (w + gap) + w / 2, H - 0.035, "Training step", ha="center")
    st.text(fig, xr + wr / 2, H - 0.035, "Spearman ρ", ha="center")
    st.table("11A", [r for f, name, a in FAMILY for o in OPTS for r in st.long(T[f][o], sorted(a), target=name.lower(), optimizer=o)])
    st.table("11B", index)
    st.save(fig, "11")
