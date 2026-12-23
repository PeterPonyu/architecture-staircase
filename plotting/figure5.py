"""Freezing attention in other settings.

A, B  share of runs that acquire the highest degree, unfrozen (open) and with attention frozen (filled), Wilson 95% intervals
C     share of runs at 0.3 or more over training in ten of these settings
"""

from analysis import statistics as AN
from analysis.data import PAIR, share

from . import style as st

SHORT = {"24 bits, width 256": "24 bits"}


def forest(fig, rows, o, x, xa, wa, y0, rowh):
    ax = st.at(fig, xa, y0, wa, rowh * len(rows))
    for i in range(0, len(rows), 2):
        ax.axhspan(i - 0.5, i + 0.5, color=st.BAND, lw=0)
    for g in (0, 0.5, 1):
        ax.axvline(g, color=st.GRID, lw=0.6)
    out = []
    for i, (label, cell) in enumerate(rows):
        (p, n), (q, m) = AN.acquired(cell["none"]), AN.acquired(cell["attention"])
        for arm, k, tot, dy in (("none", p, n, -0.21), ("attention", q, m, 0.21)):
            lo, hi = AN.wilson(k, tot)
            st.interval(ax, lo, hi, i + dy, st.OPT[o], lw=1.1, alpha=0.6)
            out.append(
                {
                    "optimizer": o,
                    "setting": label,
                    "frozen": arm,
                    "acquired": k,
                    "runs": tot,
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "fisher_p": AN.fisher(p, n, q, m),
                }
            )
        ax.plot([p / n, q / m], [i - 0.21, i + 0.21], color=st.OPT[o], lw=1.0, zorder=4)
        st.dot(ax, p / n, i - 0.21, o, filled=False, ms=5.0, clip_on=False)
        st.dot(ax, q / m, i + 0.21, o, ms=5.6, clip_on=False, zorder=7)
        yy = y0 + (i + 0.5) * rowh + 0.042
        again = label.endswith("new seeds")  # below the setting that is repeated
        st.text(fig, x + 0.09 * again, yy, "new seeds" if again else label.replace("× ", "×"), st.FS_TICK)
        st.text(fig, xa + wa + 0.32, yy, f"{p} → {q}", st.FS_TICK, ha="center")
        st.text(fig, xa + wa + 0.86, yy, f"of {n}", st.FS_TICK, ha="right")
    ax.set(xlim=(0, 1), ylim=(len(rows) - 0.5, -0.5), yticks=[], xticks=[0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Share of runs", labelpad=2)
    return out


def draw(src):
    S = src.settings
    rowh, y0 = 0.19, 0.23
    n = len(S["muon"])
    yC = y0 + n * rowh + 0.55
    left, gap, hC, vC = 0.52, 0.10, 0.60, 0.21
    w = (st.W - left - 0.03 - 4 * gap) / 5
    y1 = yC + 0.26
    fig = st.figure(y1 + 2 * hC + vC + 0.33)
    st.panel(fig, 0.0, 0.13, "A", "AdamW")
    st.panel(fig, 2.82, 0.13, "B", "Muon")
    out = forest(fig, S["adamw"], "adamw", 0.0, 1.08, 0.72, y0, rowh)
    out += forest(fig, S["muon"], "muon", 2.82, 4.03, 0.80, y0, rowh)
    if len(S["adamw"]) <= n - 2:  # room below the shorter list
        st.marker_key(
            fig,
            0.0,
            y0 + len(S["adamw"]) * rowh + 0.56,
            [
                ({"marker": "o", "ls": "none", "ms": 5.2, "mfc": "white", "mec": st.INK, "mew": 1.1}, "unfrozen"),
                ({"marker": "o", "ls": "none", "ms": 5.2, "mfc": st.INK, "mec": st.INK}, "attention frozen"),
            ],
            gap=0.14,
        )

    st.panel(fig, 0.0, yC, "C", "Time course")
    x = 2.30
    for a in ("none", "attention", "mlp"):
        fig._ov.plot([x, x + 0.22], [yC - 0.04] * 2, lw=1.6, solid_capstyle="butt", **{"color": st.INK, **st.STYLE[a]})
        t = st.text(fig, x + 0.28, yC, st.ARM[a], st.FS_TICK)
        x += 0.28 + t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi + 0.17
    shown = []
    for i, o in enumerate(PAIR):
        y = y1 + i * (hC + vC)
        cells = dict(S[o])
        cols = [
            "rate schedule",
            f"rate {0.004 if o == 'adamw' else 0.04:g}",
            "four layers",
            "24 bits, width 256",
            "fifth degree",
        ]
        for j, name in enumerate(cols):
            if name not in cells:
                continue
            k = 5 if name == "fifth degree" else 4
            ax = st.at(fig, left + j * (w + gap), y, w, hC)
            st.curves(ax, o, cells[name], k, share)
            ax.set_xticklabels(["0", "2,000", "4,000"] if i == 1 else [])
            ax.set_yticklabels(["0", "0.5", "1"] if j == 0 else [])
            st.ends(ax)
            st.text(fig, left + j * (w + gap), y - 0.05, SHORT.get(name, name), st.FS_TICK)
            shown += [
                {"optimizer": o, "setting": name, "frozen": a, "step": int(t), "share": v}
                for a in ("none", "attention", "mlp")
                if a in cells[name]
                for t, v in zip(*share(cells[name][a], k))
            ]
        st.named_up(fig, 0.085, y + hC / 2, o)
    st.text(fig, 0.235, y1 + hC + vC / 2, "Share of runs", ha="center", va="center", rotation=90)
    st.text(fig, left + (st.W - left) / 2, y1 + 2 * hC + vC + 0.30, "Training step", ha="center")
    st.table("5AB", out)
    st.table("5C", shown)
    st.save(fig, "5")
