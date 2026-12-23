"""What trained attention passes on, and when its training does harm.

A  part of the bits of each term that is visible to the MLP blocks, at the steps with saved weights (mean over the runs)
B  the same for the four bits of the degree-4 term in every unfrozen run, outcomes counted on the right
C  share of runs that acquire degree 4 when attention is trained only up to a step or only from a step on, Wilson 95% intervals
D  the same with a part of attention frozen
E  correlation with the degree-4 term when attention is trained on after step 4,000, keeps its weights or returns to its initial weights; one row
   per network, the same order in every map, networks that acquired the term by step 4,000 above the line
F  share of Muon runs with frozen attention that acquire degree 4 when attention to one of its bits is reduced by a factor
"""

import numpy as np

from analysis import statistics as AN
from analysis.data import ARMS, OPTS, PAIR

from . import style as st

NORM = st.Normalize(0, 1)
TERMS = (1, 2, 3, 4, 0)


def cells(ax, M, opt, rules=True):
    ax.imshow(M, aspect="auto", cmap=st.LEARNED[opt], norm=NORM, interpolation="nearest", extent=(0, M.shape[1], len(M), 0))
    ax.set(xlim=(0, M.shape[1]), ylim=(len(M), 0), yticks=[], xticks=[])
    if rules:
        st.ruled(ax, xs=range(1, M.shape[1]), ys=range(1, len(M)), lw=0.6)
    for s in ax.spines.values():
        s.set_visible(False)


def step_labels(ax, steps, shown):
    ax.set_xticks([steps.index(s) + 0.5 for s in shown], [f"{s:,}" for s in shown])
    ax.tick_params(length=2.0, pad=1.6)
    ax.get_xticklabels()[-1].set_ha("right")


def part_icon(fig, x, y, part, s=0.115, gap=0.012):
    """An attention block, frozen parts icy: queries and keys on the left, values and output on the right, or its four heads."""
    if part == "heads3":
        frozen, wide = (True, True, True, False), (2 * s - 2 * gap) / 4
    else:
        frozen, wide = [part in (name, "attention") for name in ("pattern", "content")], s
    for i, f in enumerate(frozen):
        box = {"fc": st.ICE_LIGHT, "ec": st.ICE_DARK} if f else {"fc": st.TRAINED, "ec": "none"}
        fig._ov.add_patch(st.Rectangle((x + i * (wide + gap), y - s / 2), wide, s, lw=0.7, **box))
        if f:
            st.snowflake(fig._ov, x + i * (wide + gap) + wide / 2, y, wide * 0.36, lw=0.5)


def draw(src):
    new = src.replication
    cond = {(o, "none"): new.order[o] for o in OPTS} | {(o, "attention"): (new if o in PAIR else src).core[o]["attention"] for o in OPTS}
    steps = [int(s) for s in src.shares[cond["adamw", "none"][0].id][4].index]
    yC = 2.35
    yE = yC + 1.76
    fig = st.figure(yE + 1.83)

    # A: medians per term
    st.panel(fig, 0.0, 0.13, "A", "Bits passed on")
    left, w, gap, y0, h, v = 0.62, 0.86, 0.075, 0.50, 0.62, 0.10
    rows = []
    for j, o in enumerate(OPTS):
        x = left + j * (w + gap)
        st.named(fig, x + w / 2, y0 - 0.06, o, st.FS_TICK, ha="center")
        for i, a in enumerate(("none", "attention")):
            runs = cond[o, a]
            M = np.array([np.mean([src.seen(r, k) for r in runs], axis=0) for k in TERMS])
            ax = st.at(fig, x, y0 + i * (h + v), w, h)
            cells(ax, M, o)
            if i:
                step_labels(ax, steps, (0, 200, 4000))
            rows += [{"optimizer": o, "frozen": a, "degree": k or "unused", "step": s, "visible": float(m)} for k, line in zip(TERMS, M) for s, m in zip(steps, line)]
    for i, a in enumerate(("none", "attention")):
        y = y0 + i * (h + v)
        st.glyph(fig._ov, 0.13, y + h / 2, frozen=ARMS[a])
        for q, k in enumerate(TERMS):
            st.text(fig, left - 0.05, y + (q + 0.5) * h / 5 + 0.04, f"{k}" if k else "unused", st.FS_CELL, ha="right")
    st.text(fig, left - 0.05, y0 - 0.06, "Degree", st.FS_TICK, ha="right")
    st.text(fig, left + 1.5 * w + gap, y0 + 2 * h + v + 0.32, "Training step", ha="center")

    # B: one row per run
    xB, wB = left + 3 * (w + gap) + 0.24, 0.72
    st.panel(fig, xB - 0.05, 0.13, "B", "Single runs")
    H, single = 2 * h + v, []
    for j, o in enumerate(PAIR):
        x = xB + j * (wB + 0.30)
        st.named(fig, x + wB / 2, y0 - 0.06, o, st.FS_TICK, ha="center")
        runs = st.rank_runs(cond[o, "none"], 4)
        M = np.array([src.seen(r) for r in runs])
        ax = st.at(fig, x, y0, wB, H)
        cells(ax, M, o, rules=False)
        st.ruled(ax, ys=range(1, len(runs)), lw=0.25)
        step_labels(ax, steps, (0, 200, 4000))
        st.outcomes(fig, o, x + wB + 0.03, y0, H, runs, 4)
        single += [{"optimizer": o, "seed": r.seed, "outcome": r.status, "step": s, "visible": float(m)} for r, line in zip(runs, M) for s, m in zip(steps, line)]
    st.text(fig, xB + wB + 0.13, y0 + H + 0.32, "Training step", ha="center")

    # C: stop and start
    st.panel(fig, 0.0, yC, "C", "Timing")
    hC, yy, points = 0.84, yC + 0.20, []
    for j, (how, label) in enumerate((("stop", "Trained until step"), ("start", "Trained from step"))):
        x, wide = 0.42 + j * 1.60, 1.46
        ax = st.at(fig, x, yy, wide, hC)
        ts = list(src.timing["muon"][how])
        for o in PAIR:
            n = [AN.acquired(src.timing[o][how][t]) for t in ts]
            for i, (k, m) in enumerate(n):
                lo, hi = AN.wilson(k, m)
                ax.plot([i, i], [lo, hi], color=st.OPT[o], lw=1.1, solid_capstyle="butt", zorder=3)
                points.append({"optimizer": o, "attention": how, "step": ts[i], "acquired": k, "runs": m, "share": k / m, "ci95_low": lo, "ci95_high": hi})
            ax.plot(range(len(ts)), [k / m for k, m in n], color=st.OPT[o], lw=1.4, zorder=4)
            for i, (k, m) in enumerate(n):
                st.dot(ax, i, k / m, o, ms=5.0, clip_on=False)
        ax.set(xlim=(-0.3, len(ts) - 0.7), ylim=(0, 1), yticks=[0, 0.5, 1], xticks=range(len(ts)))
        ax.set_yticklabels(["0", "0.5", "1"] if j == 0 else [])
        ax.set_xticklabels([f"{t:,}" if t < 4000 else "end" for t in ts], rotation=45, ha="right", rotation_mode="anchor", fontsize=st.FS_CELL)
        ax.grid(axis="y", color=st.GRID, lw=0.6)
        st.text(fig, x + wide / 2, yy + hC + 0.52, label, ha="center")
    st.text(fig, 0.13, yy + hC / 2, "Share of runs", ha="center", va="center", rotation=90)

    # D: parts of attention
    xD = 3.72
    st.panel(fig, xD, yC, "D", "Frozen parts")
    names = {"none": "none", "pattern": "Q and K", "content": "V and O", "heads3": "3 heads", "attention": "all"}
    x, wide, parts = xD + 0.92, st.W - xD - 0.92 - 0.47, []
    columns = [x + wide + 0.18, x + wide + 0.40]
    for c, o in zip(columns, PAIR):
        fig._ov.plot(c, yy - 0.075, st.MARK[o], ms=5, color=st.OPT[o])
    ax = st.at(fig, x, yy, wide, hC)
    for i, (a, name) in enumerate(names.items()):
        y = yy + (i + 0.5) * hC / len(names)
        part_icon(fig, xD + 0.05, y, a)
        st.text(fig, xD + 0.38, y + 0.045, name, st.FS_TICK)
        for q, o in enumerate(PAIR):
            k, m = AN.acquired(src.parts[o][a])
            lo, hi = AN.wilson(k, m)
            st.interval(ax, lo, hi, i + 0.5 + (q - 0.5) * 0.40, st.OPT[o], lw=1.2)
            st.dot(ax, k / m, i + 0.5 + (q - 0.5) * 0.40, o, ms=5.0, clip_on=False)
            st.text(fig, columns[q], y + 0.045, str(k), st.FS_TICK, ha="center")
            parts.append({"optimizer": o, "frozen": a, "acquired": k, "runs": m, "share": k / m, "ci95_low": lo, "ci95_high": hi})
    for i in range(1, len(names), 2):
        ax.axhspan(i, i + 1, color=st.BAND, zorder=0, lw=0)
    ax.set(xlim=(0, 1), ylim=(len(names), 0), yticks=[], xticks=[0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.grid(axis="x", color=st.GRID, lw=0.6)
    ax.spines["left"].set_visible(False)
    st.text(fig, x + wide / 2, yy + hC + 0.32, "Share of runs", ha="center")

    # E: attention set back
    st.panel(fig, 0.0, yE, "E", "Reset")
    hE, wE, side, vE, top, after = 0.51, 1.00, 0.34, 0.08, yE + 0.27, []
    for j, (arm, name) in enumerate({"trained": "trained on", "kept": "weights kept", "initial": "weights reset"}.items()):
        x = 0.27 + j * (wE + side)
        st.text(fig, x + wE / 2, top - 0.06, name, st.FS_TICK, ha="center")
        for i, o in enumerate(PAIR):
            y, arms = top + i * (hE + vE), src.reset[o]
            at = arms["trained"][0].steps.index(4000)
            early = st.rank_runs([r.until(4000) for r in arms["trained"]], 4)
            order, n = [r.seed for r in early], sum(r.status == "acquired" for r in early)
            runs = sorted(arms[arm], key=lambda r: order.index(r.seed))
            ax = st.at(fig, x, y, wE, hE)
            st.raster(ax, o, runs, 4)
            st.steps_axis(ax, last=8000, label=False, ticks=(0, 4000, 8000))
            st.ends(ax)
            ax.axvline(4000, color=st.INK, lw=0.8, ls=(0, (2.2, 1.8)))
            ax.axhline(n, color=st.INK, lw=0.8)
            if i == 0:
                ax.tick_params(labelbottom=False, bottom=False)
            for group, middle in ((runs[:n], n / 2), (runs[n:], (n + len(runs)) / 2)):
                if group:
                    k = sum(r.status == "acquired" for r in group)
                    st.text(fig, x + wE + 0.04, y + hE * middle / len(runs) + 0.04, f"{k}/{len(group)}", st.FS_CELL)
            after += [{"optimizer": o, "attention": arm, "seed": r.seed, "at_4000": float(abs(r.rho[4][at])), "at_8000": float(r.top)} for r in runs]
    for i, o in enumerate(PAIR):
        st.named_up(fig, 0.13, top + i * (hE + vE) + hE / 2, o)
    st.text(fig, 0.27 + 1.5 * wE + side, top + 2 * hE + vE + 0.32, "Training step", ha="center")

    # F: one weaker bit
    xF = 4.36
    st.panel(fig, xF, yE, "F", "Weak bit")
    x, wF, hF, weak = xF + 0.36, st.W - xF - 0.42, 2 * hE + vE, []
    ax = st.at(fig, x, top, wF, hF)
    for i, (factor, runs) in enumerate(src.weak.items()):
        k, m = AN.acquired(runs)
        lo, hi = AN.wilson(k, m)
        ax.plot([i, i], [lo, hi], color=st.OPT["muon"], lw=1.1, solid_capstyle="butt", zorder=3)
        weak.append({"optimizer": "muon", "attention_to_one_bit": factor, "acquired": k, "runs": m, "share": k / m, "ci95_low": lo, "ci95_high": hi})
    ax.plot(range(len(weak)), [r["share"] for r in weak], color=st.OPT["muon"], lw=1.4, zorder=4)
    for i, r in enumerate(weak):
        st.dot(ax, i, r["share"], "muon", ms=5.0, clip_on=False)
    ax.set(xlim=(-0.3, len(weak) - 0.7), ylim=(0, 1), yticks=[0, 0.5, 1], xticks=range(len(weak)))
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_xticklabels([f"{r['attention_to_one_bit']:g}" for r in weak], rotation=45, ha="right", rotation_mode="anchor", fontsize=st.FS_CELL)
    ax.grid(axis="y", color=st.GRID, lw=0.6)
    st.text(fig, x + wF / 2, top + hF + 0.42, "Attention to one bit", ha="center")
    st.text(fig, xF + 0.07, top + hF / 2, "Share of runs", ha="center", va="center", rotation=90)

    # colour scale
    bar, bw = left + 3 * w + 2 * gap, 0.80
    for i, o in enumerate(OPTS):
        ax = st.at(fig, bar - bw, 0.035 + i * 0.054, bw, 0.044)
        ax.imshow(np.linspace(0, 1, 240)[None], aspect="auto", cmap=st.LEARNED[o], extent=(0, 1, 0, 1))
        ax.set(yticks=[], xticks=[])
        for s in ax.spines.values():
            s.set_visible(False)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.tick_params(length=2, pad=1.5, labelsize=st.FS_CELL)
    st.text(fig, bar - bw - 0.07, 0.13, "Visible", st.FS_TICK, ha="right")

    st.table("4A", rows)
    st.table("4B", single)
    st.table("4C", points)
    st.table("4D", parts)
    st.table("4E", after)
    st.table("4F", weak)
    st.save(fig, "4")
