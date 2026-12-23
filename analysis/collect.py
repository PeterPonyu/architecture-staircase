"""Write the data tables from the logs of the runs.

  python -m analysis.collect results data

Reads results/runs/*.jsonl, results/ablation/*.csv and results/inside/*.csv and writes to the folder data:

  boolean_runs.csv          one row per run of the Boolean task: settings, outcome and learning times
  boolean_training.csv.gz   error, fit and correlation with every term at every evaluation
  copying_runs.csv          one row per run of the copying task
  copying_training.csv.gz   accuracies at every evaluation
  ablation.csv.gz           effect of replacing the output of each block
  inside.csv.gz             share of every input bit in the state before the MLP blocks, see staircase.inside
"""

import csv
import gzip
import io
import json
import sys
from pathlib import Path

import numpy as np

from .data import DEGREES, Run

ALL = (1, 2, 3, 4, 5)
BOOLEAN = (
    "run",
    "set",
    "optimizer",
    "adamw_rate",
    "matrix_rate",
    "attention_optimizer",
    "attention_rate",
    "seed",
    "bits",
    "target",
    "width",
    "layers",
    "frozen",
    "start",
    "stop",
    "reset",
    "weak",
    "qk_scale",
    "schedule",
    "decay",
    "steps",
    "interval",
    "held_out",
    "noise",
    "repeat",
    "trained",
    "fixed",
    "outcome",
    "fit",
    *(f"correlation_{k}" for k in ALL),
    *(f"half_time_{k}" for k in ALL),
    "staircase_index",
    "rank_index",
    "unseen_fit",
    *(f"unseen_{k}" for k in ALL[:4]),
    "seconds",
)
COPYING = (
    "run",
    "set",
    "optimizer",
    "adamw_rate",
    "matrix_rate",
    "seed",
    "tokens",
    "batch",
    "width",
    "layers",
    "frozen",
    "steps",
    "interval",
    "emergence_step",
    "final_score",
    "components",
    "seconds",
)

INSIDE = tuple(f"{x}_{j}" for x in ("share", "positions") for j in (0, 1))


def g(x, digits=9):
    """Nine digits identify a single-precision number."""
    return "" if x is None else f"{x:.{digits}g}"


def rates(run):
    return [run["optimizer"], run["adamw_rate"], "" if run["optimizer"] == "adamw" else run["matrix_rate"]]


def boolean_rows(head, records, end):
    run, degrees = head["run"], DEGREES[head["run"]["target"]]
    value = lambda c: [g(c[str(k)]) if k in degrees else "" for k in ALL]  # noqa: E731
    row = {**run, "run": run["name"], "trained": head["trained"], "fixed": head["fixed"]}
    r = Run(
        row,
        [x["step"] for x in records],
        [x["fit"] for x in records],
        {k: np.array([x["correlation"][str(k)] for x in records]) for k in degrees},
    )
    half = [r.half(k) if k in degrees else None for k in ALL]
    unseen = records[-1].get("unseen")
    summary = [
        run["name"],
        run["set"],
        *rates(run),
        run["attention_optimizer"],
        run["attention_rate"] or "",
        run["seed"],
        run["length"],
        run["target"],
        run["width"],
        run["layers"],
        run["frozen"],
        run.get("start") or "",
        run.get("stop") or "",
        run.get("reset") or "",
        run.get("weak", 1.0),
        run.get("qk_scale", 1.0),
        run.get("schedule", "constant"),
        run.get("decay", 0.0),
        run["steps"],
        run["interval"],
        int(run["held_out"]),
        run["noise"],
        run["repeat"],
        head["trained"],
        head["fixed"],
        r.status,
        g(r.fit),
        *value(records[-1]["correlation"]),
        *("" if t is None else t for t in half),
        g(r.si(), 6),
        g(r.rank_index(), 6),
        *([g(unseen["fit"]), *value(unseen["correlation"])[:4]] if unseen else [""] * 5),
        f"{end['seconds']:.1f}",
    ]
    return summary, [[run["name"], x["step"], g(x["mse"]), g(x["fit"]), *value(x["correlation"])] for x in records]


def copying_rows(head, records, end):
    run = head["run"]
    score = [x["repeated"] - x["first"] for x in records]
    emergence = next((x["step"] for x, v in zip(records, score) if v >= 0.5), "")
    summary = [
        run["name"],
        run["set"],
        *rates(run),
        run["seed"],
        run["length"],
        run["batch"],
        run["width"],
        run["layers"],
        run["frozen"],
        run["steps"],
        run["interval"],
        emergence,
        g(score[-1], 12),
        end.get("components", ""),
        f"{end['seconds']:.1f}",
    ]
    return summary, [[run["name"], x["step"], g(x["repeated"], 12), g(x["first"], 12), g(x.get("share"))] for x in records]


def write(path, header, rows):
    """A CSV file, compressed without a time stamp if the name ends in .gz."""
    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    data = text.getvalue().encode()
    path.write_bytes(gzip.compress(data, 9, mtime=0) if path.suffix == ".gz" else data)
    print(f"{path}: {len(rows)} rows, {path.stat().st_size / 1e6:.2f} MB")


def main(results, out):
    from staircase.runs import RUNS

    order = {r.name: i for i, r in enumerate(RUNS)}
    tables = {"boolean": ([], []), "copying": ([], [])}
    for path in sorted((results / "runs").glob("*.jsonl"), key=lambda p: order[p.stem]):
        head, *records, end = [json.loads(x) for x in open(path)]
        task = head["run"]["task"]
        summary, curve = (boolean_rows if task == "boolean" else copying_rows)(head, records, end)
        tables[task][0].append(summary)
        tables[task][1].extend(curve)
    ablation = []
    for path in sorted((results / "ablation").glob("*.csv"), key=lambda p: order[p.stem]):
        for x in csv.DictReader(open(path)):
            v = [x.get(f"degree_{k}") for k in ALL]
            digits = 9 if x["replacement"] in ("none", "mean") else 12
            ablation.append([path.stem, x["step"], x["replacement"], x["block"], *(g(float(q), digits) if q else "" for q in v)])
    inside = []
    for path in sorted((results / "inside").glob("*.csv"), key=lambda p: order[p.stem]):
        for x in csv.DictReader(open(path)):
            inside.append([path.stem, x["step"], x["bit"], x["term"], *(f"{float(x[c]):.4g}" for c in INSIDE)])
    out.mkdir(parents=True, exist_ok=True)
    write(out / "boolean_runs.csv", BOOLEAN, tables["boolean"][0])
    write(out / "boolean_training.csv.gz", ("run", "step", "mse", "fit", *(f"correlation_{k}" for k in ALL)), tables["boolean"][1])
    write(out / "copying_runs.csv", COPYING, tables["copying"][0])
    write(out / "copying_training.csv.gz", ("run", "step", "repeated", "first", "share"), tables["copying"][1])
    write(out / "ablation.csv.gz", ("run", "step", "replacement", "block", *(f"degree_{k}" for k in ALL)), ablation)
    write(out / "inside.csv.gz", ("run", "step", "bit", "term", *INSIDE), inside)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
