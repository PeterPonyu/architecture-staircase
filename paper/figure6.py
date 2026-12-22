"""Removing one block at a time from trained models.

A  median correlation with each term after a block's output is replaced by its mean, runs that acquired degree 4, last step
B  selectivity of the same blocks: loss of degree 4 minus mean loss of degrees 1-3, bootstrap 95% intervals
C  correlation with degrees 3 and 4 at 12 steps, intact and without each block (medians over the same runs)
D  selectivity of the layer-1 MLP minus that of the layer-1 attention under three ways of removing a block
E  share of the highest-degree correlation that is left after removing a block, networks with trained and with frozen attention
"""

import numpy as np

from analysis import statistics as AN
from analysis.data import PAIR

from . import style as st

BLOCKS = {"a0": "layer 0 attention", "m0": "layer 0 MLP", "a1": "layer 1 attention", "m1": "layer 1 MLP"}
STYLE = {
    "a0": {"color": "#98a0ae", "lw": 1.2},
    "m0": {"color": "#98a0ae", "lw": 1.2, "ls": (0, (2.6, 1.2))},
    "a1": {"color": st.INK, "lw": 1.2},
    "m1": {"color": st.INK, "lw": 1.2, "ls": (0, (2.6, 1.2))},
}


def line(opt, block):
    """The intact model has the optimizer's hue."""
    return STYLE[block] if block else {"color": st.OPT[opt], "lw": 2.1}


KINDS = (("mean", "mean output"), ("other", "another input"), ("flipped", "one bit flipped"))


def left_after(src, run, block):
    """Share of the highest-degree correlation left at the last step without one block."""
    steps, D = src.ablation[run.id], run.D
    last = max(steps)
    return abs(AN.readout(steps, last, "mean", block, D)[-1]) / abs(AN.readout(steps, last, "none", None, D)[-1])


def draw(src):
    cells, abl, D, effects = {o: src.acquirers[o] for o in PAIR}, src.ablation, 4, []
    rowh, y0, cw = 0.235, 0.42, 0.226
    x1 = 1.36
    maps = {o: x1 + i * (4 * cw + 0.13) for i, o in enumerate(PAIR)}
    yC = y0 + 5 * rowh + 0.60
    hC = 0.80
    yD = yC + 0.33 + hC + 0.58
    y3, h3 = yD + 0.13, 1.02
    fig = st.figure(y3 + h3 + 0.36)
    ov = fig._ov

    # A: what is left after removing one block
    st.panel(fig, 0.0, 0.13, "A", "Block removed")
    st.glyph(ov, 0.11, y0 + 0.5 * rowh, s=0.086, gap=0.017)
    st.text(fig, 0.28, y0 + 0.5 * rowh + 0.042, "none", st.FS_TICK)
    for i, (code, name) in enumerate(BLOCKS.items(), start=1):
        st.glyph(ov, 0.11, y0 + (i + 0.5) * rowh, ablated=(code,), s=0.086, gap=0.017)
        st.text(fig, 0.28, y0 + (i + 0.5) * rowh + 0.042, name, st.FS_TICK)
    for o in PAIR:
        runs = cells[o]
        M = [np.median([np.abs(AN.readout(abl[r.id], 4000, "none", None, D)) for r in runs], 0)]
        M += [np.median([np.abs(AN.readout(abl[r.id], 4000, "mean", c, D)) for r in runs], 0) for c in BLOCKS]
        ax = st.at(fig, maps[o], y0, 4 * cw, 5 * rowh)
        ax.imshow(M, aspect="auto", cmap=st.LEARNED[o], norm=st.NORM, extent=(0, 4, 5, 0), interpolation="nearest")
        ax.set(xlim=(0, 4), ylim=(5, 0), yticks=[], xticks=[0.5, 1.5, 2.5, 3.5])
        st.ruled(ax, xs=(1, 2, 3), ys=(2, 3, 4), lw=1.0)
        st.ruled(ax, ys=(1,), lw=3.5)
        for i, row in enumerate(M):
            for k, v in enumerate(row):
                ax.text(
                    k + 0.5,
                    i + (0.53 if i else 0.48),
                    f"{v:.2f}"[1:],
                    ha="center",
                    va="center",
                    fontsize=st.FS_CELL,
                    color=st.ink_on(st.LEARNED[o](st.NORM(v))),
                )
        ax.set_xticklabels(["1", "2", "3", "4"])
        ax.tick_params(length=0)
        ax.set_xlabel("Degree", labelpad=2)
        for s in ax.spines.values():
            s.set_visible(False)
        st.text(fig, maps[o], y0 - 0.06, st.NAME[o])
        st.text(fig, maps[o] + 4 * cw, y0 - 0.06, f"{len(runs)} runs", st.FS_TICK, ha="right")

    # B: selectivity in the same rows
    xB = 3.60
    st.panel(fig, xB, 0.13, "B", "Selectivity")
    ax = st.at(fig, xB + 0.05, y0 + rowh, st.W - xB - 0.12, 4 * rowh)
    ax.axvline(0, color=st.AXIS, lw=0.8)
    for o, dy in zip(PAIR, (-0.19, 0.19)):
        s = AN.selectivity(cells[o], abl, 4000, "mean", label=f"H4 {o}", conds=tuple(BLOCKS))
        for i, c in enumerate(BLOCKS):
            st.interval(ax, *s[c]["95"], i + dy, st.OPT[o], lw=1.7)
            st.dot(ax, s[c]["point"], i + dy, o, ms=6)
            effects.append(
                {
                    "replacement": "mean",
                    "optimizer": o,
                    "block": c,
                    "runs": s["n"],
                    "selectivity": s[c]["point"],
                    "ci95_low": s[c]["95"][0],
                    "ci95_high": s[c]["95"][1],
                }
            )
    ax.set(ylim=(3.5, -0.5), yticks=[], xlim=(-0.1, 0.52), xticks=[0, 0.25, 0.5])
    ax.set_xticklabels(["0", "0.25", "0.5"])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Loss, degree 4 − degrees 1–3", labelpad=2)
    st.marker_key(
        fig, xB + 0.72, y0 - 0.06, [({"marker": st.MARK[o], "ms": 5, "color": st.OPT[o], "ls": "none"}, st.NAME[o]) for o in PAIR], gap=0.14
    )

    # C: the same losses over training
    st.panel(fig, 0.0, yC, "C", "During training")
    x = 1.62
    for c in (None, *BLOCKS):
        for i, o in enumerate(PAIR if c is None else PAIR[:1]):
            ov.plot([x + 0.13 * i, x + 0.26], [yC - 0.04] * 2, solid_capstyle="butt", **line(o, c))
        st.glyph(ov, x + 0.42, yC - 0.04, ablated=(c,) if c else (), s=0.086, gap=0.017)
        x += 0.80
    left, gap, over = 0.40, 0.13, []
    w = (st.W - left - 0.03 - 3 * gap) / 4
    y = yC + 0.33
    for i, (o, k) in enumerate((o, k) for o in PAIR for k in (3, 4)):
        runs = cells[o]
        steps = sorted(abl[runs[0].id])
        ax = st.at(fig, left + i * (w + gap), y, w, hC)
        for c in (*BLOCKS, None):
            v = np.median([[abs(AN.readout(abl[r.id], s, "mean" if c else "none", c, D)[k - 1]) for s in steps] for r in runs], 0)
            ax.plot(steps, v, zorder=5 if c is None else 4, clip_on=False, **line(o, c))
            over += [{"optimizer": o, "degree": k, "removed": c or "none", "step": s, "median_correlation": q} for s, q in zip(steps, v)]
        st.steps_axis(ax, label=False)
        st.ends(ax)
        ax.set(ylim=(0, 0.6), yticks=[0, 0.3, 0.6])
        ax.set_yticklabels(["0", "0.3", "0.6"] if i == 0 else [])
        ax.grid(axis="y", color=st.GRID, lw=0.6)
        st.text(fig, st.named(fig, left + i * (w + gap), y - 0.06, o) + 0.05, y - 0.06, f"degree {k}")
    st.text(fig, 0.10, y + hC / 2, "Correlation", ha="center", va="center", rotation=90)
    st.text(fig, left + (st.W - left) / 2, y + hC + 0.30, "Training step", ha="center")

    # D: the two layer-1 blocks compared
    st.panel(fig, 0.0, yD, "D", "MLP − attention")
    ax = st.at(fig, 0.94, y3, 1.40, h3)
    ax.axvline(0, color=st.AXIS, lw=0.8)
    for i, (kind, name) in enumerate(KINDS):
        for o, dy in zip(PAIR, (-0.17, 0.17)):
            s = AN.selectivity(cells[o], abl, 4000, kind, label=f"H4 {o}")
            q = s["m1 - a1"]
            st.interval(ax, *q["95"], i + dy, st.OPT[o], lw=1.7)
            st.dot(ax, q["point"], i + dy, o, ms=6)
            effects += [
                {
                    "replacement": kind,
                    "optimizer": o,
                    "block": b,
                    "runs": s["n"],
                    "selectivity": s[b]["point"],
                    "ci95_low": s[b]["95"][0],
                    "ci95_high": s[b]["95"][1],
                }
                for b in ("m1", "a1", "m1 - a1")
                if kind != "mean" or "-" in b
            ]
        st.text(fig, 0.0, y3 + (i + 0.5) * h3 / 3 + 0.042, name, st.FS_TICK)
    ax.set(ylim=(2.5, -0.5), yticks=[], xlim=(-0.52, 0.34), xticks=[-0.4, -0.2, 0, 0.2])
    ax.set_xticklabels(["−0.4", "−0.2", "0", "0.2"])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Difference in selectivity", labelpad=2)

    # E: networks whose attention was frozen
    xE = 2.66
    st.panel(fig, xE, yD, "E", "Frozen attention")
    kw = {"marker": st.MARK["muon"], "ls": "none", "ms": 5}
    st.marker_key(
        fig,
        4.02,
        yD,
        [
            ({**kw, "mfc": "white", "mec": st.OPT["muon"], "mew": 1.0}, "unfrozen"),
            ({**kw, "mfc": st.OPT["muon"], "mec": "none"}, "attention frozen"),
        ],
        gap=0.12,
    )
    x0 = 3.10
    ax = st.at(fig, x0, y3, st.W - x0 - 0.02, h3)
    rows = []
    for i, c in enumerate(BLOCKS):
        for a, dx in (("none", -0.21), ("attention", 0.21)):
            v = np.array([left_after(src, r, c) for r in src.routes[a]])
            rows += [{"frozen": a, "removed": c, "run": r.id, "share_left": q} for r, q in zip(src.routes[a], v)]
            full = a == "attention"
            ax.plot(
                i + dx + st.spread(v, 0.17, 0.035),
                v,
                st.MARK["muon"],
                ms=3.6,
                mfc=st.OPT["muon"] if full else "white",
                mec="white" if full else st.OPT["muon"],
                mew=0.3 if full else 0.7,
                clip_on=False,
                zorder=4,
            )
        st.glyph(ov, x0 + (i + 0.5) * (st.W - x0 - 0.02) / 4, y3 + h3 + 0.15, ablated=(c,), s=0.086, gap=0.017)
    for g in (1, 2, 3):
        ax.axvline(g - 0.5, color=st.GRID, lw=0.6)
    ax.set(xlim=(-0.5, 3.5), ylim=(0, 1.1), xticks=[], yticks=[0, 0.5, 1])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.grid(axis="y", color=st.GRID, lw=0.6)
    ax.set_ylabel("Share left", labelpad=2)

    out = []
    for o in PAIR:
        for r in cells[o]:
            for s in abl[r.id]:
                for kind, c in [("none", None)] + [("mean", b) for b in BLOCKS]:
                    out += [
                        {"optimizer": o, "seed": r.seed, "step": s, "removed": c or "none", "degree": k, "correlation": abs(v)}
                        for k, v in enumerate(AN.readout(abl[r.id], s, kind, c, D), 1)
                    ]
    st.table("6A", out)
    st.table("6BD", effects)
    st.table("6C", over)
    st.table("6E", rows)
    st.save(fig, "6")
