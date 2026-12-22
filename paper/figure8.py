"""Depth, width and input length (unfrozen runs, final correlations).

A  one, two and four layers at 16 bits, one and two layers at 24 bits; every column of a map is one run
B  width 64 to 512 under AdamW
C  degree-4 correlation of every run on the grid of input length, width, depth and optimizer
"""

from matplotlib.patches import FancyBboxPatch

from analysis.data import PAIR

from . import style as st


def stack(ax, x, y, layers, w=0.20, h=0.042, gap=0.018):
    """A pile of layers as a small picture; (x, y) is the middle of its base."""
    for i in range(layers):
        yy = y - i * (h + gap)
        ax.add_patch(FancyBboxPatch((x - w / 2, yy - h), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc=st.TRAINED, ec="none"))


def degrees(ax):
    ax.set_yticks([0.5, 1.5, 2.5, 3.5], ["4", "3", "2", "1"])
    ax.tick_params(length=0, pad=2, labelsize=st.FS_CELL)


def draw(src):
    depth, long = src.depth, src.depth_wide
    left, gap, pair = 0.50, 0.10, 0.18
    w = (st.W - left - 0.02 - 3 * gap - pair) / 5
    h, vgap, y0 = 0.42, 0.06, 0.58
    yB = y0 + 2 * (h + vgap) + 0.18
    y1 = yB + 0.24
    yC = y1 + h + 0.26
    y2, hC, vC = yC + 0.36, 0.17, 0.04
    fig = st.figure(y2 + 3 * hC + 2 * vC + 0.02)
    ov = fig._ov

    st.panel(fig, 0.0, 0.13, "A", "Depth")
    st.colourbar(fig, st.W - 0.15, PAIR, "Final correlation")
    xs = [left + j * (w + gap) for j in range(3)] + [left + 3 * w + 2 * gap + pair + j * (w + gap) for j in range(2)]
    cells = [(1, 16, depth[1]), (2, 16, depth[2]), (4, 16, depth[4]), (1, 24, long[1]), (2, 24, long[2])]
    for x, (l, bits, c) in zip(xs, cells):
        stack(ov, x + 0.10, y0 - 0.065, l)
        st.text(fig, x + 0.26, y0 - 0.19, f"{l} layer" + "s" * (l > 1), st.FS_TICK)
        st.text(fig, x + 0.26, y0 - 0.06, f"{bits} bits", st.FS_TICK)
        for i, o in enumerate(PAIR):
            ax = st.at(fig, x, y0 + i * (h + vgap), w, h)
            st.tiles(ax, o, st.rank_runs(c[o], 4), (4, 3, 2, 1))
            if x == left:
                degrees(ax)
    for i, o in enumerate(PAIR):
        st.text(fig, 0.10, y0 + i * (h + vgap) + h / 2, st.NAME[o], ha="center", va="center", rotation=90)
        st.text(fig, 0.29, y0 + i * (h + vgap) + h / 2, "Degree", st.FS_TICK, ha="center", va="center", rotation=90)

    st.panel(fig, 0.0, yB, "B", "Width")
    ws = list(src.width)
    wB = (st.W - left - 0.02 - 3 * gap) / 4
    for j, d in enumerate(ws):
        ax = st.at(fig, left + j * (wB + gap), y1, wB, h)
        st.tiles(ax, "adamw", st.rank_runs(src.width[d], 4), (4, 3, 2, 1))
        st.text(fig, left + j * (wB + gap), y1 - 0.055, f"width {d}", st.FS_TICK)
        if j == 0:
            degrees(ax)
    st.text(fig, 0.10, y1 + h / 2, "AdamW", ha="center", va="center", rotation=90)
    st.text(fig, 0.29, y1 + h / 2, "Degree", st.FS_TICK, ha="center", va="center", rotation=90)

    st.panel(fig, 0.0, yC, "C", "Input length")
    cols = [(d, l) for d in (256, 512) for l in (2, 4)]
    wide = (st.W - left - 0.02 - pair) / 2
    cw = (wide - 3 * 0.08) / 4
    for b, o in enumerate(PAIR):
        x0 = left + b * (wide + pair)
        st.named(fig, x0 + 2 * (cw + 0.08) - 0.04, yC, o, ha="center")
        for j, (d, l) in enumerate(cols):
            x = x0 + j * (cw + 0.08)
            stack(ov, x + (0.10 if l == 2 else cw - 0.10), y2 - 0.045, l, w=0.17, h=0.028, gap=0.013)
            if l == 2:
                st.text(fig, x + cw + 0.04, y2 - 0.055, f"width {d}", st.FS_TICK, ha="center")
            for i, L in enumerate((16, 24, 32)):
                runs = sorted(src.grid[(L, d)][(l, o)], key=lambda r: -r.top)
                st.tiles(st.at(fig, x, y2 + i * (hC + vC), cw, hC), o, runs, (4,))
    for i, L in enumerate((16, 24, 32)):
        st.text(fig, left - 0.06, y2 + i * (hC + vC) + hC / 2 + 0.042, f"{L} bits", st.FS_TICK, ha="right")
    ks = (1, 2, 3, 4)
    st.table("8A", [r for l, bits, c in cells for o in PAIR for r in st.long(c[o], ks, True, bits=bits, layers=l, optimizer=o)])
    st.table("8B", [r for d in ws for r in st.long(src.width[d], ks, True, width=d)])
    st.table(
        "8C",
        [
            r
            for (L, d), c in src.grid.items()
            for (l, o), v in c.items()
            for r in st.long(v, (4,), True, bits=L, width=d, layers=l, optimizer=o)
        ],
    )
    st.save(fig, "8")
