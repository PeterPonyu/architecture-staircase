"""A small SVG writer for Figure 1, in points at the printed width, with the type and colours of style.py.

Inkscape turns the SVG file into PDF and PNG files.
"""

import math
import shutil
import subprocess
from xml.sax.saxutils import escape

from matplotlib.colors import to_hex, to_rgb

from . import style as st


def mix(a, b, t):
    """Colour a moved by the share t towards colour b."""
    a, b = to_rgb(a), to_rgb(b)
    return to_hex([x + (y - x) * t for x, y in zip(a, b)])


class Canvas:
    def __init__(self, w, h, title):
        self.w, self.h, self.title = w, h, title
        self.items, self.defs = [], {}

    def add(self, s):
        self.items.append(s)

    # ------------------------------------------------------------------- paint
    def gradient(self, stops, angle=90):
        """A linear gradient; stops = colours spread evenly or (offset, colour) pairs. Returns the fill value."""
        if not isinstance(stops[0], (tuple, list)):
            stops = [(i / (len(stops) - 1), c) for i, c in enumerate(stops)]
        k = (tuple(map(tuple, stops)), angle)
        if k not in self.defs:
            a = math.radians(angle)
            x, y = 0.5 * math.cos(a), 0.5 * math.sin(a)
            body = "".join(f'<stop offset="{o:.3f}" stop-color="{c}"/>' for o, c in stops)
            i = f"g{len(self.defs)}"
            self.defs[k] = (
                i,
                f'<linearGradient id="{i}" x1="{0.5 - x:.3f}" y1="{0.5 - y:.3f}" x2="{0.5 + x:.3f}" y2="{0.5 + y:.3f}">{body}</linearGradient>',
            )
        return f"url(#{self.defs[k][0]})"

    # ------------------------------------------------------------------- shapes
    def rect(self, x, y, w, h, fill="none", stroke="none", sw=0.7, rx=0.0, dash=None, opacity=1.0):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        o = f' opacity="{opacity}"' if opacity < 1 else ""
        self.add(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx:.2f}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw}"{d}{o}/>'
        )

    def path(self, d, stroke=st.INK, sw=1.0, fill="none", dash=None, opacity=1.0, cap="round"):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        o = f' opacity="{opacity}"' if opacity < 1 else ""
        self.add(
            f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="{cap}" stroke-linejoin="round"{da}{o}/>'
        )

    def line(self, x1, y1, x2, y2, stroke=st.INK, sw=1.0, dash=None, cap="round", opacity=1.0):
        self.path(f"M{x1:.2f} {y1:.2f}L{x2:.2f} {y2:.2f}", stroke, sw, dash=dash, cap=cap, opacity=opacity)

    def poly(self, pts, fill, stroke="none", sw=0.6, opacity=1.0, dash=None):
        self.path("M" + "L".join(f"{x:.2f} {y:.2f}" for x, y in pts) + "Z", stroke, sw, fill, dash, opacity)

    def curve(self, pts, stroke, sw=1.4, opacity=1.0, dash=None):
        self.path("M" + "L".join(f"{x:.2f} {y:.2f}" for x, y in pts), stroke, sw, opacity=opacity, dash=dash)

    def circle(self, x, y, r, fill=st.INK, stroke="none", sw=0.7, opacity=1.0):
        o = f' opacity="{opacity}"' if opacity < 1 else ""
        self.add(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{o}/>')

    # ------------------------------------------------------------------- text
    def text(self, x, y, s, size=st.FS, fill=st.INK, anchor="start", bold=False, rotate=None):
        rot = f' transform="rotate({rotate} {x:.2f} {y:.2f})"' if rotate is not None else ""
        weight = ' font-weight="bold"' if bold else ""
        self.add(
            f'<text x="{x:.2f}" y="{y:.2f}" font-family="Arial" font-size="{size}" fill="{fill}" text-anchor="{anchor}"'
            f"{weight}{rot}>{escape(s)}</text>"
        )

    def panel(self, x, y, letter, title):
        self.text(x, y, letter, st.FS_LETTER, bold=True)
        self.text(x + 13.3, y, title, st.FS_TITLE)

    # ------------------------------------------------------------------- output
    def save(self, name):
        folder = st.OUT / "figures"
        folder.mkdir(parents=True, exist_ok=True)
        defs = "".join(v[1] for v in self.defs.values())
        svg = folder / f"figure{name}.svg"
        svg.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}pt" height="{self.h}pt" viewBox="0 0 {self.w} {self.h}">'
            f"<title>{escape(self.title)}</title><defs>{defs}</defs>"
            f'<rect width="{self.w}" height="{self.h}" fill="white"/>' + "\n".join(self.items) + "</svg>\n"
        )
        if not shutil.which("inkscape"):
            print(f"Inkscape is not installed: only {svg} was written")
            return
        for kind in (["--export-type=pdf"], ["--export-type=png", "--export-dpi=220"]):
            subprocess.run(
                ["inkscape", str(svg), *kind, f"--export-filename={svg.with_suffix('.' + kind[0][-3:])}"], check=True, capture_output=True
            )
