"""Longer training, and separate optimizers for the attention and the MLP blocks in the main setting.

A  correlation with the degree-4 term over 16,000 steps, one row per run, outcomes counted on the right
B  share of runs that have reached 0.3 at this or an earlier evaluation; dashed: the unfrozen runs at step 4,000
C  final degree-4 correlation of unfrozen runs for every combination of optimizers of the two kinds of blocks, one square per run
D  share of Muon runs that acquire degree 4 by the learning rate of the attention blocks, Wilson 95% intervals
"""


from analysis import statistics as AN
from analysis.data import ARMS, OPTS, PAIR, reached

from . import style as st

LAST = 16000


def squares(fig, x, y, runs, cmap, s=0.065, gap=0.012, columns=15):
    """One square per run, the highest final correlation first."""
    for i, v in enumerate(sorted((r.top for r in runs), reverse=True)):
        q, j = divmod(i, columns)
        fig._ov.add_patch(st.Rectangle((x + j * (s + gap), y + q * (s + gap)), s, s, fc=cmap(st.NORM(v)), ec=st.MUTED, lw=0.35))


def draw(src):
    long, arms = src.long, ("none", "attention")
    left, side, w, h, v, y0 = 0.27, 0.28, 1.36, 0.70, 0.08, 0.62
    low = y0 + 3 * h + 2 * v
    xB = left + 2 * (w + side) + 0.50
    wB = st.W - xB - 0.05
    yC = low + 0.60
    fig = st.figure(yC + 1.90)

    # A: every run
    st.panel(fig, 0.0, 0.13, "A", "Longer training")
    st.colourbar(fig, xB - 0.42, OPTS, w=0.80)
    st.panel(fig, xB - 0.32, 0.13, "B", "First reached")
    for j, a in enumerate(arms):
        x = left + j * (w + side)
        st.head(fig, x, 0.445, st.HEAD[a], f"{len(long['adamw'][a])} runs", frozen=ARMS[a])
        for i, o in enumerate(OPTS):
            y = y0 + i * (h + v)
            ax = st.at(fig, x, y, w, h)
            st.raster(ax, o, st.rank_runs(long[o][a], 4), 4)
            st.steps_axis(ax, last=LAST, label=False, ticks=(0, 4000, LAST))
            ax.axvline(4000, color=st.INK, lw=0.8, ls=(0, (2.2, 1.8)))
            st.ends(ax)
            if i < 2:
                ax.tick_params(labelbottom=False, bottom=False)
            st.outcomes(fig, o, x + w + 0.03, y, h, long[o][a], 4)
        st.text(fig, x + w / 2, low + 0.29, "Training step", ha="center")

    # B: when each run first reached 0.3
    curves = []
    for i, o in enumerate(OPTS):
        y = y0 + i * (h + v)
        st.named_up(fig, 0.13, y + h / 2, o)
        ax = st.at(fig, xB, y, wB, h)
        for a in arms:
            t, s = reached(long[o][a], 4)
            ax.plot(t, s, lw=1.7, clip_on=False, solid_capstyle="butt", zorder=4 + (a != "none"), **st.arm_line(o, a))
            curves += [{"optimizer": o, "frozen": a, "step": int(q), "share": z} for q, z in zip(t, s)]
        t, s = reached(long[o]["none"], 4)
        level = s[t == 4000][0]
        ax.plot([4000, LAST], [level] * 2, color=st.INK, lw=0.8, ls=(0, (2.2, 1.8)), zorder=3)
        ax.plot(4000, level, "o", ms=3.4, color=st.INK, zorder=7)
        ax.set(xlim=(0, LAST), ylim=(0, 1), yticks=[0, 0.5, 1], xticks=[0, 4000, LAST])
        ax.set_yticklabels(["0", "0.5", "1"])
        ax.get_yticklabels()[0].set_va("bottom")
        ax.get_yticklabels()[-1].set_va("top")
        ax.set_xticklabels(["0", "4,000", "16,000"] if i == 2 else [])
        ax.grid(axis="y", color=st.GRID, lw=0.6)
        st.ends(ax)
    x = xB
    for a in arms:
        fig._ov.plot([x, x + 0.17], [0.445] * 2, lw=1.7, solid_capstyle="butt", **{"color": st.INK, **st.STYLE[a]})
        st.glyph(fig._ov, x + 0.30, 0.445, frozen=ARMS[a], s=0.070, gap=0.014)
        x += 0.62
    st.text(fig, xB - 0.33, (y0 + low) / 2, "Share of runs", ha="center", va="center", rotation=90)
    st.text(fig, xB + wB / 2, low + 0.29, "Training step", ha="center")

    # C: optimizer of each kind of block
    st.panel(fig, 0.0, yC, "C", "Optimizer by block")
    x1, wide, y1, high = 0.62, 1.32, yC + 0.38, 0.66
    st.text(fig, x1 - 0.10, y1 - 0.09, "MLP", st.FS_TICK, ha="right")
    st.text(fig, 0.13, y1 + high, "Attention", st.FS_TICK, ha="center", va="center", rotation=90)
    cells = []
    for j, m in enumerate(PAIR):
        st.named(fig, x1 + j * wide, y1 - 0.09, m)
        st.named_up(fig, 0.40, y1 + (j + 0.5) * high - 0.02, m)
        for i, a in enumerate(PAIR):
            runs, x, y = src.by_block[a, m], x1 + j * wide, y1 + i * high
            k, n = AN.acquired(runs)
            st.glyph(fig._ov, x + 0.10, y + 0.11, s=0.092, gap=0.018, fill={"a": st.OPT[a], "m": st.OPT[m]})
            st.text(fig, x + 0.27, y + 0.15, f"{k} of {n}", st.FS_TICK)
            squares(fig, x, y + 0.255, runs, st.LEARNED[a] if a == m else st.MIXED)
            cells += [{"attention": a, "mlp": m, "seed": r.seed, "final_degree4_correlation": float(r.top)} for r in runs]

    # D: learning rate of the attention blocks under Muon
    xD, x2 = 3.42, 3.92
    st.panel(fig, xD, yC, "D", "Attention rate")
    hD = 2 * high - 0.24
    yD = y1 + 0.02
    ax = st.at(fig, x2, yD, st.W - x2 - 0.05, hD)
    points = []
    for i, (rate, runs) in enumerate(src.attention_rates.items()):
        k, n = AN.acquired(runs)
        lo, hi = AN.wilson(k, n)
        ax.plot([i, i], [lo, hi], color=st.OPT["muon"], lw=1.6, solid_capstyle="butt", zorder=4)
        st.dot(ax, i, k / n, "muon", ms=6.4, zorder=6, clip_on=False)
        ax.text(i, 1.07, str(k), ha="center", va="bottom", fontsize=st.FS_TICK)
        points.append({"attention_rate": rate, "acquired": k, "runs": n, "share": k / n, "ci95_low": lo, "ci95_high": hi})
    ax.plot(range(len(points)), [p["share"] for p in points], color=st.OPT["muon"], lw=1.0, zorder=3)
    ax.set(xlim=(-0.35, 3.45), ylim=(0, 1), yticks=[0, 0.5, 1], xticks=range(4))
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_xticklabels(["", *(f"{p['attention_rate']:g}" for p in points[1:])])
    ax.grid(axis="y", color=st.GRID, lw=0.6)
    st.glyph(fig._ov, x2 + 0.35 / 3.8 * (st.W - x2 - 0.05), yD + hD + 0.135, frozen=ARMS["attention"], s=0.080, gap=0.016)
    st.text(fig, x2 - 0.32, yD + hD / 2, "Share of runs", ha="center", va="center", rotation=90)
    st.text(fig, x2 + (st.W - x2 - 0.05) / 2, yD + hD + 0.36, "Muon rate of attention", ha="center")

    st.table("3A", [r for o in OPTS for a in arms for r in st.long(long[o][a], (1, 2, 3, 4), optimizer=o, frozen=a)])
    st.table("3B", curves)
    st.table("3C", cells)
    st.table("3D", points)
    st.save(fig, "3")
