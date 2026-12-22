"""The study in one picture.

A  the target: ten of sixteen input bits feed four products of one to four bits; the target is their sum
B  the model: two layers, four blocks; the 2 x 2 arrangement is the icon used in every other figure
C  the two probes: freeze a block before training, or remove it afterwards
D  one run (AdamW, seed 31; panel A shows its bits): the four correlations, their half-learning times and the same run as map rows
"""

import math

import numpy as np

from . import style as st
from .svg import Canvas, mix

W = st.W * 72
SEED = 31  # its staircase index is the AdamW mean
SETS = {1: [2], 2: [6, 14], 3: [1, 10, 15], 4: [3, 5, 7, 12]}  # the bits this seed draws
SIGNS = "+-++-+--+-+-++-+"  # an arbitrary input
NEW = ("#eef0f4", "#ccd2dc")  # blocks with initial weights
SLATE = ("#77839b", "#414d66")  # trained blocks


def tile(c, x, y, s, sign, fill, ink):
    c.rect(x, y, s, s, fill=c.gradient((mix(fill, "#ffffff", 0.22), fill)), stroke=mix(fill, "#000000", 0.18), sw=0.5, rx=2.2)
    m, r = (x + s / 2, y + s / 2), s * 0.23
    c.line(m[0] - r, m[1], m[0] + r, m[1], ink, 1.0)
    if sign == "+":
        c.line(m[0], m[1] - r, m[0], m[1] + r, ink, 1.0)


def times(c, x, y, r, color):
    """A product node."""
    c.circle(x, y, r, fill="white", stroke=color, sw=1.5)
    d = r * 0.42
    c.line(x - d, y - d, x + d, y + d, color, 1.5)
    c.line(x - d, y + d, x + d, y - d, color, 1.5)


def step(c, x, w, top, base, color, depth=(9, -6), last=False, ghost=False):
    """One step of the staircase as a block with a lit top."""
    dx, dy = depth
    if ghost:
        c.poly([(x, top), (x + w, top), (x + w, base), (x, base)], "white", st.MUTED, 0.9, dash="2.4 1.8")
        c.poly([(x, top), (x + dx, top + dy), (x + w + dx, top + dy), (x + w, top)], "white", st.MUTED, 0.9, dash="2.4 1.8")
        if last:
            c.poly([(x + w, top), (x + w + dx, top + dy), (x + w + dx, base + dy), (x + w, base)], "white", st.MUTED, 0.9, dash="2.4 1.8")
        return
    c.poly([(x, top), (x + w, top), (x + w, base), (x, base)], c.gradient((mix(color, "#ffffff", 0.10), mix(color, "#000000", 0.10))))
    c.poly([(x, top), (x + dx, top + dy), (x + w + dx, top + dy), (x + w, top)], mix(color, "#ffffff", 0.38))
    if last:
        c.poly([(x + w, top), (x + w + dx, top + dy), (x + w + dx, base + dy), (x + w, base)], mix(color, "#000000", 0.32))


def flake(c, x, y, r, color, sw=0.9):
    for a in (90, 30, 150):
        a = math.radians(a)
        dx, dy = r * math.cos(a), r * math.sin(a)
        c.line(x - dx, y - dy, x + dx, y + dy, color, sw)
        for s in (-1, 1):
            for b in (a + 0.75, a - 0.75):
                px, py = x + s * 0.55 * dx, y + s * 0.55 * dy
                c.line(px, py, px + s * 0.36 * r * math.cos(b), py + s * 0.36 * r * math.sin(b), color, sw * 0.85)


def block(c, x, y, s, kind, state="new"):
    """One block of the model with a pictogram: arcs between positions (attention) or a small network (MLP)."""
    r = s * 0.16
    if state == "slot":
        c.rect(x, y, s, s, fill="white", stroke=st.INK, sw=0.9, rx=r, dash="2.4 1.8")
        c.line(x + s * 0.3, y + s * 0.3, x + s * 0.7, y + s * 0.7, st.INK, 1.3)
        c.line(x + s * 0.3, y + s * 0.7, x + s * 0.7, y + s * 0.3, st.INK, 1.3)
        return
    pal = {"new": NEW, "trained": SLATE, "frozen": ("#fbfeff", "#b8e4ee")}[state]
    edge = {"new": "#98a1b1", "trained": "#2e384d", "frozen": "#58b0c8"}[state]
    ink = {"new": "#5b667c", "trained": "white", "frozen": "#23809b"}[state]
    c.rect(x + 0.4, y + 1.6, s, s, fill=mix(edge, "#ffffff", 0.45), rx=r, opacity=0.55)
    c.rect(x, y, s, s, fill=c.gradient(pal, 70), stroke=edge, sw=0.7, rx=r)
    if state == "frozen":  # frost on the corners
        for px, py, k in ((0.0, 0.0, 1), (1.0, 1.0, -1)):
            q = s * 0.36
            X, Y = x + px * s, y + py * s
            c.poly(
                [
                    (X + k * 0.8, Y + k * 0.8),
                    (X + k * q, Y + k * 0.8),
                    (X + k * q * 0.62, Y + k * q * 0.22),
                    (X + k * q * 0.42, Y + k * q * 0.42),
                    (X + k * q * 0.22, Y + k * q * 0.62),
                    (X + k * 0.8, Y + k * q),
                ],
                "#ffffff",
                opacity=0.75,
            )
    if kind == "attention":
        n, y0 = 4, y + s * 0.72
        xs = [x + s * (0.2 + 0.2 * i) for i in range(n)]
        for i in range(n - 1):
            h = s * (0.20 + 0.15 * (n - 1 - i))
            c.path(
                f"M{xs[i]:.2f} {y0:.2f}C{xs[i]:.2f} {y0 - h:.2f} {xs[-1]:.2f} {y0 - h:.2f} {xs[-1]:.2f} {y0:.2f}", ink, max(0.7, s * 0.034)
            )
        for q in xs:
            c.circle(q, y0, s * 0.062, fill=ink)
    else:
        a = [(x + s * 0.24, y + s * v) for v in (0.34, 0.66)]
        b = [(x + s * 0.5, y + s * v) for v in (0.2, 0.4, 0.6, 0.8)]
        d = [(x + s * 0.76, y + s * v) for v in (0.34, 0.66)]
        for p in b:
            for q in a + d:
                c.line(*p, *q, ink, max(0.45, s * 0.018), opacity=0.8)
        for p in a + b + d:
            c.circle(*p, s * 0.058, fill=ink)
    if state == "frozen":
        c.circle(x + s * 0.98, y + s * 0.04, s * 0.2, fill="white", stroke="#58b0c8", sw=0.7)
        flake(c, x + s * 0.98, y + s * 0.04, s * 0.14, "#23809b", 0.8)


def model(c, x, y, s, gap, states):
    """The 2 x 2 arrangement; states: a0, m0, a1, m1 -> state."""
    for code, st_ in states.items():
        block(c, x + (code[0] == "m") * (s + gap), y + (code[1] == "0") * (s + gap), s, "attention" if code[0] == "a" else "mlp", st_)


def small_stairs(c, x, base, w, h, ghost=(), depth=(5, -3.4)):
    for k in (1, 2, 3, 4):
        step(c, x + (k - 1) * w, w, base - k * h, base, st.DEG[k], depth, last=k == 4, ghost=k in ghost)


def draw(src):
    H = 349
    c = Canvas(W, H, "Study design")
    owner = {i: k for k, s in SETS.items() for i in s}

    # ------------------------------------------------------------ A: the target
    c.panel(0, 9.4, "A", "Target")
    s, g, x0, y0 = 13.4, 1.75, 2.0, 20.0
    cx = lambda i: x0 + i * (s + g) + s / 2  # noqa: E731
    base, sw_, sx = 158.0, 50.0, 20.0
    tops = {1: 139.0, 2: 122.5, 3: 106.0, 4: 89.5}
    nodes = {k: (sx + (k - 1) * sw_ + sw_ / 2 + 4.5, tops[k] - 11.0) for k in tops}
    for k in (4, 3, 2, 1):  # wires behind the stairs
        nx, ny = nodes[k]
        bits = SETS[k]
        for j, i in enumerate(bits):
            ex = nx + (j - (len(bits) - 1) / 2) * 2.6
            c.path(
                f"M{cx(i):.2f} {y0 + s:.2f}C{cx(i):.2f} {y0 + s + 25:.2f} {ex:.2f} {y0 + s + 14:.2f} {ex:.2f} {y0 + s + 40:.2f}L{ex:.2f} {ny:.2f}",
                "white",
                3.0,
            )
            c.path(
                f"M{cx(i):.2f} {y0 + s:.2f}C{cx(i):.2f} {y0 + s + 25:.2f} {ex:.2f} {y0 + s + 14:.2f} {ex:.2f} {y0 + s + 40:.2f}L{ex:.2f} {ny:.2f}",
                st.DEG[k],
                1.35,
            )
    for i in range(16):
        k = owner.get(i)
        tile(c, x0 + i * (s + g), y0, s, SIGNS[i], st.DEG[k] if k else st.UNUSED, st.ink_on(st.DEG[k]) if k else st.INK)
    for k in (1, 2, 3, 4):
        step(c, sx + (k - 1) * sw_, sw_, tops[k], base, st.DEG[k], last=k == 4)
        c.text(sx + (k - 1) * sw_ + sw_ / 2, base - 5.5, str(k), 12, st.ink_on(st.DEG[k]), "middle")
    for k in (1, 2, 3, 4):
        times(c, *nodes[k], 7.0, st.DEG[k])
    c.text(sx + 2 * sw_, base + 11.5, "degree of each product", st.FS, st.INK, "middle")
    c.rect(cx(15) - 32.5, 1.6, 8.2, 8.2, fill=st.UNUSED, stroke=mix(st.UNUSED, "#000000", 0.18), sw=0.5, rx=1.6)
    c.text(cx(15) + s / 2, 9.4, "unused", st.FS_TICK, st.INK, "end")

    # ------------------------------------------------------------ B: the model
    bx = 264.0
    c.panel(bx, 9.4, "B", "Model")
    q, gp = 41.0, 9.0
    mx, my = bx + 29, 32.0
    a1, m1, a0 = (mx, my), (mx + q + gp, my), (mx, my + q + gp)
    ribbon = "#dde1e8"
    lo, hi = a0[1] + q / 2, a1[1] + q / 2
    midy = my + q + gp / 2
    xl, xr = mx - 10, m1[0] + q + 10
    c.path(
        f"M{mx + 6:.1f} {a0[1] + q + 21:.1f}L{mx - 5:.1f} {a0[1] + q + 21:.1f}Q{xl:.1f} {a0[1] + q + 21:.1f} {xl:.1f} {a0[1] + q + 12:.1f}L{xl:.1f} {lo + 8:.1f}"
        f"Q{xl:.1f} {lo:.1f} {xl + 8:.1f} {lo:.1f}L{xr - 8:.1f} {lo:.1f}Q{xr:.1f} {lo:.1f} {xr:.1f} {lo - 8:.1f}L{xr:.1f} {midy + 6:.1f}"
        f"Q{xr:.1f} {midy:.1f} {xr - 6:.1f} {midy:.1f}L{xl + 6:.1f} {midy:.1f}Q{xl:.1f} {midy:.1f} {xl:.1f} {midy - 6:.1f}L{xl:.1f} {hi + 8:.1f}"
        f"Q{xl:.1f} {hi:.1f} {xl + 8:.1f} {hi:.1f}L{xr + 2:.1f} {hi:.1f}",
        ribbon,
        6.0,
        cap="butt",
    )
    c.poly([(xr + 1, hi - 6.5), (xr + 12, hi), (xr + 1, hi + 6.5)], ribbon)
    model(c, mx, my, q, gp, {k: "trained" for k in ("a1", "m1", "a0", "m0")})
    c.text(mx + q / 2, my - 5, "attention", st.FS, anchor="middle")
    c.text(mx + q + gp + q / 2, my - 5, "MLP", st.FS, anchor="middle")
    c.text(xl - 9, hi, "layer 1", st.FS, anchor="middle", rotate=-90)
    c.text(xl - 9, lo, "layer 0", st.FS, anchor="middle", rotate=-90)
    ty = a0[1] + q + 14.5
    for i, sg in enumerate("+-++-+"):
        tile(c, mx + 8 + i * 12.4, ty, 11, sg, st.UNUSED, st.INK)
    c.text(mx + 8 + 6 * 12.4 + 3, ty + 8.8, "bits", st.FS)
    c.text(xr + 13, hi - 10, "sum", st.FS, anchor="end")

    # ------------------------------------------------------------ C: two probes
    yC = 189.0
    c.panel(0, yC, "C", "Two tests")
    u, ug = 21.5, 4.5
    side = 2 * u + ug
    rows = (yC + 25, yC + 97)
    x1, x2 = 3.0, 90.0
    for r, y in enumerate(rows):
        mid = y + side / 2
        if r == 0:
            start, end = (
                {"a1": "frozen", "m1": "new", "a0": "frozen", "m0": "new"},
                {"a1": "frozen", "m1": "trained", "a0": "frozen", "m0": "trained"},
            )
        else:
            start, end = {k: "new" for k in ("a1", "m1", "a0", "m0")}, {"a1": "trained", "m1": "slot", "a0": "trained", "m0": "trained"}
        model(c, x1, y, u, ug, start)
        ax0, ax1 = x1 + side + 7, x2 - 6
        c.path(
            f"M{ax0:.1f} {mid - 4.2:.1f}L{ax1 - 9:.1f} {mid - 4.2:.1f}L{ax1 - 9:.1f} {mid - 9:.1f}L{ax1:.1f} {mid:.1f}L{ax1 - 9:.1f} {mid + 9:.1f}"
            f"L{ax1 - 9:.1f} {mid + 4.2:.1f}L{ax0:.1f} {mid + 4.2:.1f}Z",
            "none",
            0,
            c.gradient((NEW[1], SLATE[1]), 0),
        )
        c.text((ax0 + ax1) / 2, mid - 12.5, "train", st.FS, anchor="middle")
        model(c, x2, y, u, ug, end)
        if r == 1:  # the block that is taken out
            px, py = x2 + side + 7.5, y - 7.0
            block(c, px, py, u, "mlp", "trained")
            c.path(
                f"M{x2 + u + ug + u * 0.55:.1f} {y + u * 0.45:.1f}Q{x2 + side + 1:.1f} {y + 1:.1f} {px - 1.5:.1f} {py + u * 0.5:.1f}",
                st.INK,
                1.0,
                dash="2.2 1.8",
            )
        sxx = 178.0
        base_ = y + side
        small_stairs(c, sxx, base_, 12.0, 9.4, ghost=(4,))
        c.text(sxx + 3.5 * 12.0, base_ - 14.5, "?", 13, st.INK, "middle")
    c.text(x1, rows[0] - 8, "freeze", st.FS, fill=st.INK)
    c.text(x2 + side + 7.5 + u / 2, rows[1] + u + 4.5, "remove", st.FS, anchor="middle")
    c.text(178, rows[0] + side + 11.5, "still learned?", st.FS)
    c.text(178, rows[1] + side + 11.5, "lost?", st.FS)

    # ------------------------------------------------------------ D: one run
    dx = 264.0
    c.panel(dx, yC, "D", "One run")
    run = next(r for r in src.order["adamw"] if r.seed == SEED)
    assert run.learned(1, 2, 3, 4)
    steps = np.array(run.steps, float)
    pl, pr, pt, pb = dx + 23, W - 2.0, yC + 13, yC + 84
    X = lambda t: pl + (math.log10(max(t, 25)) - math.log10(25)) / (math.log10(4000) - math.log10(25)) * (pr - pl)  # noqa: E731
    Y = lambda v: pb - v / 1.12 * (pb - pt)  # noqa: E731
    c.rect(pl, Y(1.12), pr - pl, Y(0.3) - Y(1.12), fill=st.BAND)
    for v in (0, 0.5, 1):
        c.line(pl - 3, Y(v), pl, Y(v), st.AXIS, 0.7, cap="butt")
        c.text(pl - 5, Y(v) + 3, f"{v:g}", st.FS_TICK, st.INK, "end")
    c.line(pl, Y(0.3), pr, Y(0.3), st.INK, 0.8, dash="3 2", cap="butt")
    c.text(pr - 3, Y(0.93), "acquired", st.FS_TICK, st.INK, "end")
    for k in (1, 2, 3, 4):
        v = np.abs(run.rho[k])
        c.curve([(X(t), Y(min(q_, 1.0))) for t, q_ in zip(steps[1:], v[1:])], st.DEG[k], 1.5)
    for k in (1, 2, 3, 4):
        t = run.half(k, after=0)
        v = abs(run.rho[k][run.steps.index(t)])
        c.circle(X(t), Y(min(v, 1.0)), 3.0, fill="white", stroke=st.DEG[k], sw=1.5)
        ox, oy = {1: (0, 12.5), 2: (-7.5, 3.5), 3: (-7.5, 1.0), 4: (3.0, 12.5)}[k]
        c.text(X(t) + ox, Y(min(v, 1.0)) + oy, str(k), st.FS, st.INK, "middle")
    c.text(
        X(run.half(2, after=0)) - 14,
        Y(abs(run.rho[2][run.steps.index(run.half(2, after=0))])) + 3.2,
        "half-time",
        st.FS_TICK,
        st.INK,
        "end",
    )
    c.line(pl, pt, pl, pb, st.AXIS, 0.8, cap="butt")
    # the same run as the rows of a raster
    rh, ry = 9.5, pb + 7
    grid = np.geomspace(25, 4000, 150)
    near = np.abs(steps[:, None] - grid[None]).argmin(0)
    cell = (pr - pl) / len(grid)
    for j, k in enumerate((4, 3, 2, 1)):
        y = ry + j * (rh + 1.6)
        v = np.abs(run.rho[k])[near]
        i = 0
        while i < len(grid):  # one rectangle per stretch of equal colour
            e = i
            while e < len(grid) and near[e] == near[i]:
                e += 1
            c.rect(pl + i * cell, y, (e - i) * cell + (0.6 if e < len(grid) else 0), rh, fill=_hex(v[i]))
            i = e
        c.text(pl - 5, y + rh - 1.6, str(k), st.FS_TICK, st.INK, "end")
        t = run.half(k, after=0)
        c.line(X(t), y - 0.5, X(t), y + rh + 0.5, "white", 2.4, cap="butt")
        c.line(X(t), y - 0.5, X(t), y + rh + 0.5, st.INK, 1.2, cap="butt")
    yb = ry + 4 * (rh + 1.6)
    for t, lab, an in ((50, "50", "middle"), (400, "400", "middle"), (4000, "4,000", "end")):
        c.line(X(t), yb, X(t), yb + 2.6, st.AXIS, 0.7, cap="butt")
        c.text(X(t), yb + 11, lab, st.FS_TICK, st.INK, an)
    c.text((pl + pr) / 2, yb + 21, "Training step", st.FS, anchor="middle")
    c.text(dx + 2.5, (pt + pb) / 2, "Correlation", st.FS, anchor="middle", rotate=-90)
    c.text(dx + 2.5, ry + 2 * (rh + 1.6), "Degree", st.FS, anchor="middle", rotate=-90)
    st.table("1D", st.long([run], (1, 2, 3, 4), optimizer="adamw"))
    c.save("1")


def _hex(v):
    from matplotlib.colors import to_hex

    return to_hex(st.LEARNED["adamw"](st.NORM(v)))
