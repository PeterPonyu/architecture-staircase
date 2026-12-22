"""Draw the figures of the article.

  python -m paper.figures               all figures
  python -m paper.figures 2 5 A1        some of them

Reads the data tables from the folder data (option --data). Writes figures/figure2.pdf and the values behind each panel,
figure_data/figure2A.csv, to the folder output (option --out).
"""

import argparse
import importlib
from pathlib import Path

from analysis.data import Runs

from . import style

FIGURES = (*map(str, range(1, 12)), "A1")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figures", nargs="*", metavar="figure", help="1 to 11 or A1")
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("output"))
    a = ap.parse_args()
    style.OUT = a.out
    runs = Runs(a.data)
    for name in a.figures or FIGURES:
        importlib.import_module(f"paper.figure{name}").draw(runs)
        print(f"figure{name}", flush=True)


if __name__ == "__main__":
    main()
