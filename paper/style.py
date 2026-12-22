"""Figure style. Every size is the printed size: the text block is 5.74 in wide.

Hue names the optimizer (AdamW blue, Muon green, SGDM amber) and shade gives the value: in every map a darker
cell is a higher correlation, and the three scales have the same lightness at the same value. Degrees run from
gold to plum, blocks are slate, and frozen blocks are icy with a snowflake. Text is black, or white on a dark fill.

Panels are placed in inches from the top left corner, so neighbouring panels share their edges exactly.
"""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path("output")  # set by figures.py

W = 5.74  # printed width, inches
FS, FS_TICK, FS_CELL, FS_TITLE, FS_LETTER = 9.0, 8.5, 8.0, 9.5, 12.0
LW = 1.4

INK = "#000000"  # all text
LINE, MUTED = "#4d4d4d", "#8c8c8c"  # guide lines, context marks
AXIS, GRID = "#8f8f8f", "#e4e5e8"
UNUSED, BAND = "#e8eaee", "#f4f5f8"  # idle inputs, bands behind alternate rows
TRAINED = "#667085"  # blocks that train
ICE_LIGHT, ICE_DARK = "#e6f6fa", "#2b8ba6"
DEG = {1: "#efb03a", 2: "#e67d4b", 3: "#c2436a", 4: "#672b72", 5: "#2c1a46"}

MARK = {"adamw": "o", "muon": "^", "sgdm": "s"}
NAME = {"adamw": "AdamW", "muon": "Muon", "sgdm": "SGDM"}
OPT = {"adamw": "#3a62c9", "muon": "#0f8a69", "sgdm": "#d17a22"}

VMAX = 0.5  # a fully learned term of a four-term target; larger values share this colour
NORM = Normalize(0, VMAX)
LEVELS = (0, 0.1, 0.3, 0.4, 0.5)  # correlations at which the scales below have the given colours
SHADES = {
    "adamw": ("#f0f5fa", "#d5e7fb", "#7eabec", "#497cdd", "#2d4fb6"),
    "muon": ("#eef7f3", "#cdeddf", "#5dbf98", "#219572", "#046957"),
    "sgdm": ("#f9f4ea", "#f6e2c1", "#dd994c", "#c36107", "#933911"),
}
LEARNED = {o: LinearSegmentedColormap.from_list(o, [(v / VMAX, c) for v, c in zip(LEVELS, cs)]) for o, cs in SHADES.items()}
MIXED = LinearSegmentedColormap.from_list(
    "mixed", [(v / VMAX, c) for v, c in zip(LEVELS, ("#f4f4f6", "#e2e4ea", "#9da4b3", "#6d7689", "#3f4759"))]
)  # attention and MLP blocks with different optimizers
STATUS = {o: {"acquired": to_hex(m(0.92)), "partial": to_hex(m(0.5)), "failed": "#dcdde1"} for o, m in LEARNED.items()}
OUTCOMES = ("acquired", "partial", "failed")
STYLE = {"none": {"color": "#8d93a1"}, "attention": {}, "mlp": {"ls": (0, (2.4, 1.3))}}  # curves; no colour = the optimizer's
ARM = {"none": "unfrozen", "attention": "attention frozen", "mlp": "MLP frozen"}
HEAD = {"none": "Unfrozen", "attention": "Attention frozen", "mlp": "MLP frozen"}

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans"],
        "font.size": FS,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.sf": "Arial",
        "axes.labelsize": FS,
        "axes.labelcolor": INK,
        "axes.labelpad": 3.0,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.pad": 2.2,
        "ytick.major.pad": 2.2,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "lines.linewidth": LW,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "legend.frameon": False,
        "legend.fontsize": FS_TICK,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "hatch.linewidth": 0.6,
    }
)


# ----------------------------------------------------------------------------- canvas, in inches
def figure(height):
    fig = plt.figure(figsize=(W, height))
    fig.H = height
    fig._ov, fig._bg = overlay(fig), overlay(fig, zorder=-5)
    return fig


def at(fig, x, y, w, h, **kw):
    """Axes with its top left corner at (x, y) inches from the figure's top left corner."""
    return fig.add_axes((x / W, 1 - (y + h) / fig.H, w / W, h / fig.H), **kw)


def text(fig, x, y, s, size=FS, color=INK, ha="left", va="baseline", **kw):
    return fig.text(x / W, 1 - y / fig.H, s, fontsize=size, color=color, ha=ha, va=va, **kw)


def panel(fig, x, y, letter, title):
    """Bold letter and a short title on one baseline."""
    text(fig, x, y, letter, FS_LETTER, weight="bold")
    return text(fig, x + 0.185, y, title, FS_TITLE)


def overlay(fig, zorder=5):
    """An axes over the whole figure in inches, y downwards, for drawing between panels (or behind them)."""
    ax = fig.add_axes((0, 0, 1, 1), zorder=zorder)
    ax.set(xlim=(0, W), ylim=(fig.H, 0))
    ax.axis("off")
    ax.patch.set_alpha(0)
    return ax


# ----------------------------------------------------------------------------- marks
def steps_axis(ax, last=4000, label=True, ticks=(0, 2000, 4000)):
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.set_xlim(0, last)
    if label:
        ax.set_xlabel("Training step")


def onset(run, k):
    """First evaluation at which degree k reaches the acquisition level (infinity if it never does)."""
    hit = np.flatnonzero(np.abs(run.rho[k]) >= 0.3)
    return run.steps[hit[0]] if len(hit) else np.inf


def rank_runs(runs, k):
    """Top to bottom: runs that end with degree k acquired by onset, then partial, then failed by final value."""
    level = {"acquired": 0, "partial": 1, "failed": 2}
    return sorted(runs, key=lambda r: (level[state(r, k)], onset(r, k) if state(r, k) == "acquired" else 0, -abs(r.rho[k][-1])))


def state(run, k):
    v = abs(run.rho[k][-1]) if run.finite else 0.0
    return "acquired" if v >= 0.3 else "partial" if v >= 0.1 else "failed"


def ruled(ax, xs=(), ys=(), lw=0.7):
    """White rules between cells, drawn a little past the edge so that no sliver of colour is left there."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ex, ey = 0.004 * (x1 - x0), 0.004 * (y1 - y0)
    for x in xs:
        ax.plot([x, x], [y0 - ey, y1 + ey], color="white", lw=lw, clip_on=False, solid_capstyle="butt", zorder=3)
    for y in ys:
        ax.plot([x0 - ex, x1 + ex], [y, y], color="white", lw=lw, clip_on=False, solid_capstyle="butt", zorder=3)
    ax.set(xlim=(x0, x1), ylim=(y0, y1))


def arm_line(opt, arm):
    """Line of one condition: grey if nothing is frozen, otherwise the optimizer's hue, dashed for frozen MLP blocks."""
    return {"color": OPT[opt], **STYLE[arm]}


def raster(ax, opt, runs, k, last=None):
    """One row per run, colour = correlation with degree k over training."""
    last = last or runs[0].steps[-1]
    step = runs[0].steps[1]
    M = np.array([np.abs(r.rho[k]) for r in runs])
    n = len(runs)
    ax.imshow(M, aspect="auto", cmap=LEARNED[opt], norm=NORM, interpolation="nearest", extent=(-step / 2, last + step / 2, n, 0))
    ax.set(xlim=(-step / 2, last + step / 2), ylim=(n, 0), yticks=[])
    if n <= 30:
        ruled(ax, ys=range(1, n), lw=0.7 if n <= 16 else 0.4)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=2.2)


def log_raster(ax, opt, steps, M, x0, x1, norm=NORM, ticks=(50, 200, 1000, 4000), labels=True):
    """Rows of M on a logarithmic step axis; every column shows the nearest evaluation. The x coordinate is log10(step)."""
    steps, M = np.asarray(steps, float), np.asarray(M)
    x = np.geomspace(x0, x1, 1200)
    img = M[:, np.abs(steps[:, None] - x[None]).argmin(0)]
    n = len(M)
    ax.imshow(img, aspect="auto", cmap=LEARNED[opt], norm=norm, interpolation="nearest", extent=(np.log10(x0), np.log10(x1), n, 0))
    row = ax.get_position().height * ax.figure.H * 72 / n
    ax.set(xlim=np.log10([x0, x1]), ylim=(n, 0), yticks=[])
    if row > 1.5:
        ruled(ax, ys=range(1, n), lw=min(0.7, 0.16 * row))
    ax.set_xticks(np.log10(ticks), [f"{t:,}" for t in ticks] if labels else [])
    if labels and ticks[-1] == x1:
        ax.get_xticklabels()[-1].set_ha("right")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=2.2 if labels else 0)


def stair(ax, times, heights, color=INK, lw=1.3, halo=True):
    """A step line through median times; heights = (top, bottom) of each degree's band, lowest degree first."""
    xs, ys = [], []
    for t, (a, b) in zip(times, heights):
        xs += [t, t]
        ys += [b, a]
    ax.plot(
        xs,
        ys,
        color=color,
        lw=lw,
        solid_joinstyle="miter",
        solid_capstyle="butt",
        zorder=9,
        path_effects=[pe.withStroke(linewidth=lw + 1.5, foreground="white")] if halo else None,
    )


def counts(runs, k):
    s = [state(r, k) for r in runs]
    return [s.count(x) for x in OUTCOMES]


def outcomes(fig, opt, x, y, h, runs, k, w=0.055, size=FS_CELL):
    """Outcomes beside a map sorted by rank_runs: the strip marks the rows, the numbers count them."""
    n, top, labels = len(runs), y, []
    for name, c in zip(OUTCOMES, counts(runs, k)):
        if c:
            fig._ov.add_patch(Rectangle((x, top), w, h * c / n, fc=STATUS[opt][name], ec="none"))
            labels.append([top + h * c / n / 2, str(c)])
            top += h * c / n
    apart, lo, hi = 0.118, y + 0.05, y + h - 0.05
    for i, q in enumerate(labels):
        q[0] = max(q[0], lo if i == 0 else labels[i - 1][0] + apart)
    for i in range(len(labels) - 1, -1, -1):
        labels[i][0] = min(labels[i][0], hi if i == len(labels) - 1 else labels[i + 1][0] - apart)
    for yy, s in labels:
        text(fig, x + w + 0.035, yy + 0.040, s, size)


def head(fig, x, y, name, sub, frozen=(), ablated=()):
    """The model as an icon, its name and a line below it; (x, y) is the left end at half height."""
    glyph(fig._ov, x + 0.117, y, frozen=frozen, ablated=ablated)
    text(fig, x + 0.275, y - 0.020, name, FS_TICK)
    text(fig, x + 0.275, y + 0.108, sub, FS_TICK)


def curves(ax, opt, cell, k, share, last=4000):
    """Share of runs at 0.3 or more over training, one line per frozen part."""
    for a in ("mlp", "none", "attention"):
        if a in cell:
            t, v = share(cell[a], k)
            ax.plot(
                t,
                v,
                lw=1.6 if a != "mlp" else 1.4,
                zorder={"mlp": 3, "none": 4, "attention": 5}[a],
                clip_on=False,
                solid_capstyle="butt",
                **arm_line(opt, a),
            )
    ax.set(xlim=(0, last), ylim=(0, 1), yticks=[0, 0.5, 1], xticks=[0, last // 2, last])
    ax.grid(axis="y", color=GRID, lw=0.6)


def ends(ax):
    """Pull the first and the last label of the horizontal axis inside the panel."""
    lab = ax.get_xticklabels()
    lab[0].set_ha("left")
    lab[-1].set_ha("right")


def tiles(ax, opt, runs, degrees, gap=0.7):
    """Final correlation of every run (columns) with every degree (rows, highest on top)."""
    M = np.array([[abs(r.rho[k][-1]) if r.finite else 0.0 for r in runs] for k in degrees])
    ax.imshow(M, aspect="auto", cmap=LEARNED[opt], norm=NORM, interpolation="nearest", extent=(0, len(runs), len(degrees), 0))
    ax.set(xlim=(0, len(runs)), ylim=(len(degrees), 0), xticks=[], yticks=[])
    lw = gap if len(runs) <= 16 else 0.35 if len(runs) <= 30 else 0.0
    if lw:
        ruled(ax, xs=range(1, len(runs)), lw=lw)
    ruled(ax, ys=range(1, len(degrees)), lw=0.9)
    for s in ax.spines.values():
        s.set_visible(False)


def colourbar(fig, right, opts, label="Correlation", ticks=(0, 0.1, 0.3, 0.5), vmax=VMAX, more=True, w=0.98, y=0.035):
    """The colour scales on top of each other, one strip per optimizer, with one axis; the label stands on the left."""
    h, gap = {1: 0.085, 2: 0.058, 3: 0.044}[len(opts)], 0.010
    x = right - w
    for i, o in enumerate(opts):
        ax = at(fig, x, y + i * (h + gap), w, h)
        ax.imshow(np.linspace(0, vmax, 240)[None], aspect="auto", cmap=LEARNED[o], extent=(0, vmax, 0, 1))
        ax.set(yticks=[], xticks=[])
        for s in ax.spines.values():
            s.set_visible(False)
    ax.set_xticks(ticks, [f"{t:g}" + ("+" if more and t == vmax else "") for t in ticks])
    ax.tick_params(length=2, pad=1.5, labelsize=FS_CELL)
    text(fig, x - 0.07, 0.13, label, FS_TICK, ha="right")


def key(fig, x, y, items, size=FS_TICK, gap=0.17, box=0.105):
    """A row of swatches with their names; items = (colours, label), one part of the swatch per colour. Returns the right edge."""
    ov = fig._ov
    r = fig.canvas.get_renderer()
    for colours, label in items:
        colours = [colours] if isinstance(colours, str) else colours
        w = box / len(colours) if len(colours) == 1 else 0.075
        for i, c in enumerate(colours):
            ov.add_patch(Rectangle((x + i * w, y - box), w, box, fc=c, ec="none"))
        x += w * len(colours)
        t = text(fig, x + 0.05, y - 0.012, label, size, INK)
        x += 0.05 + t.get_window_extent(r).width / fig.dpi + gap
    return x


def outcome_key(fig, x, y, opts):
    """The three outcomes; each swatch shows the shades of all optimizers in the figure."""
    return key(fig, x, y, [([STATUS[o][s] for o in opts] if s != "failed" else STATUS[opts[0]][s], s) for s in OUTCOMES])


def marker_key(fig, x, y, items, size=FS_TICK, gap=0.17):
    """A row of markers with their names; items = (dict of Line2D keywords, label)."""
    ov = fig._ov
    r = fig.canvas.get_renderer()
    for kw, label in items:
        line = kw.pop("line", False)
        w = 0.22 if line else 0.09
        ov.add_line(Line2D([x, x + w] if line else [x + w / 2], [y - 0.04] * (2 if line else 1), **kw))
        t = text(fig, x + w + 0.05, y, label, size, INK)
        x += w + 0.05 + t.get_window_extent(r).width / fig.dpi + gap
    return x


def snowflake(ax, x, y, r, color=ICE_DARK, lw=0.8):
    for a in np.deg2rad((90, 30, 150)):
        dx, dy = r * np.cos(a), r * np.sin(a)
        ax.plot([x - dx, x + dx], [y - dy, y + dy], color=color, lw=lw, solid_capstyle="round", zorder=8)
        for s in (-1, 1):
            for b in (a + 0.7, a - 0.7):
                px, py = x + s * 0.58 * dx, y + s * 0.58 * dy
                ax.plot(
                    [px, px + s * 0.34 * r * np.cos(b)],
                    [py, py + s * 0.34 * r * np.sin(b)],
                    color=color,
                    lw=lw * 0.85,
                    solid_capstyle="round",
                    zorder=8,
                )


def glyph(ax, x, y, frozen=(), ablated=(), s=0.105, gap=0.022, fill=None):
    """The model as four blocks (layer 0 below layer 1; attention left, MLP right), centred on (x, y) inches.

    Trained blocks are grey (or have the colours in `fill` for attention and MLP blocks), frozen blocks icy with a snowflake, and
    ablated blocks are struck out."""
    for code in ("a0", "m0", "a1", "m1"):
        cx = x + (-1 if code[0] == "a" else 1) * (s + gap) / 2
        cy = y + (1 if code[1] == "0" else -1) * (s + gap) / 2
        f, b = code in frozen, code in ablated
        ax.add_patch(
            FancyBboxPatch(
                (cx - s / 2, cy - s / 2),
                s,
                s,
                boxstyle="round,pad=0,rounding_size=0.018",
                fc=ICE_LIGHT if f else "white" if b else (fill or {}).get(code[0], TRAINED),
                ec=ICE_DARK if f else INK if b else "none",
                lw=0.7,
                zorder=7,
            )
        )
        if f:
            snowflake(ax, cx, cy, s * 0.34, lw=0.55)
        if b:
            d = s * 0.27
            ax.plot([cx - d, cx + d], [cy - d, cy + d], color=INK, lw=0.9, zorder=8)
            ax.plot([cx - d, cx + d], [cy + d, cy - d], color=INK, lw=0.9, zorder=8)


def interval(ax, lo, hi, y, color, lw=1.5, **kw):
    ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle="butt", **kw)


def dot(ax, x, y, opt, filled=True, ms=5.6, zorder=5, **kw):
    ax.plot(
        x,
        y,
        MARK[opt],
        ms=ms,
        mfc=OPT[opt] if filled else "white",
        mec="white" if filled else OPT[opt],
        mew=0.7 if filled else 1.2,
        zorder=zorder,
        **kw,
    )


def named(fig, x, y, opt, size=FS, ha="left"):
    """An optimizer's marker followed by its name, so that a heading also serves as the key of other panels."""
    t = text(fig, x, y, NAME[opt], size, ha="left")
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    x -= {"left": 0, "center": (w + 0.13) / 2, "right": w + 0.13}[ha]
    t.set_x((x + 0.13) / W)
    fig._ov.plot(x + 0.045, y - 0.042, MARK[opt], ms=5.2, mfc=OPT[opt], mec="none")
    return x + 0.13 + w


def named_up(fig, x, y, opt, size=FS):
    """The same beside a row of panels: the name reads upwards from its marker, centred on (x, y)."""
    t = text(fig, x, y - 0.065, NAME[opt], size, ha="center", va="center", rotation=90)
    low = fig.H - t.get_window_extent(fig.canvas.get_renderer()).y0 / fig.dpi
    fig._ov.plot(x - 0.005, low + 0.085, MARK[opt], ms=5.2, mfc=OPT[opt], mec="none")


def spread(values, width, step):
    """Horizontal offsets that keep equal or close values from overlapping (a small bee swarm)."""
    order, off, placed = np.argsort(values), np.zeros(len(values)), []
    for i in order:
        v = values[i]
        used = {o for u, o in placed if abs(u - v) < step}
        for c in sorted(range(-40, 41), key=abs):
            if c not in used:
                off[i] = c
                placed.append((v, c))
                break
    m = max(1.0, np.abs(off).max())
    return off * min(width / m, width / 3)


def ink_on(color):
    r, g, b = to_rgb(color)
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.58 else INK


# ----------------------------------------------------------------------------- output
def table(name, rows):
    """Write the values behind a panel; rows is a list of dicts with the same keys."""
    folder = OUT / "figure_data"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"figure{name}.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(rows[0])
        for r in rows:
            w.writerow(["" if v is None else f"{v:.6g}" if isinstance(v, (float, np.floating)) else v for v in r.values()])


def long(runs, degrees, final=False, shown=None, **labels):
    """One row per run, evaluation and degree with the signed correlation: all evaluations, those with the numbers `shown`, or the last."""
    return [
        {**labels, "seed": r.seed, "step": int(r.steps[j]), "degree": k, "correlation": float(r.rho[k][j])}
        for r in runs
        for k in degrees
        for j in ([len(r.steps) - 1] if final else range(len(r.steps)) if shown is None else shown)
    ]


def save(fig, name):
    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"figure{name}.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None})
    fig.savefig(folder / f"figure{name}.png", dpi=220)
    plt.close(fig)
