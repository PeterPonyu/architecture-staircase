"""Train the runs of the article.

  python -m staircase.train                            list the sets and their numbers of runs
  python -m staircase.train main bits24                train two sets; finished runs are skipped
  python -m staircase.train main --part 2/8            the second of eight equal parts
  python -m staircase.train --run main_muon_s15        a single run

Each run writes results/runs/<name>.jsonl: its settings, one line per evaluation, and a last line with the run time.
Runs with saved weights also write results/weights/<name>/<step>.pt. One run of the main setting takes a few minutes on
a GPU. A run gives the same result every time on the same kind of GPU with the same software.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import math
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch

from . import optimizers
from .boolean import Boolean
from .copying import Copying
from .directions import Track, components
from .model import Transformer, freeze
from .runs import RUNS, SAVED, SETS


def add_noise(model, size, seed):
    """Add noise with the given size relative to the standard deviation of each weight tensor."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            sd = float(p.std())
            if sd > 0:
                p.add_(torch.randn(p.shape, generator=g).to(p.device) * (size * sd))


def train(run, device="cuda", weights=None):
    """Yield the settings, the record of every evaluation and the run time."""
    torch.manual_seed(run.seed)
    task = (Boolean if run.task == "boolean" else Copying)(run, device)
    model = Transformer(task.vocabulary, task.length, run.width, run.layers).to(device)
    if run.noise:
        add_noise(model, run.noise, 1_000_003 * run.repeat + run.seed)
    freeze(model, run.frozen)
    size = Counter()
    for p in model.parameters():
        size[p.requires_grad] += p.numel()
    yield {"run": asdict(run), "trained": size[True], "fixed": size[False]}

    steps = optimizers.build(model, run)
    track = Track(model) if run.directions else None
    start = time.time()
    for step in range(run.steps + 1):
        if step % run.interval == 0:
            record = {"step": step, **task.evaluate(model), **(track.evaluate(model) if track else {})}
            yield record
            if weights and run.save and step in SAVED:
                weights.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), weights / f"{step}.pt")
            if step == run.steps or not math.isfinite(record.get("mse", 0.0)):
                break
        loss = task.loss(model, step)
        for o in steps:
            o.zero_grad(set_to_none=True)
        loss.backward()
        for o in steps:
            o.step()
    yield {"seconds": time.time() - start, **({"components": components(track.trajectory)} if track else {})}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="*", metavar="set")
    ap.add_argument("--run", action="append", default=[], metavar="NAME")
    ap.add_argument("--part", default="1/1", metavar="I/N")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if unknown := [s for s in a.sets if s not in SETS] + [n for n in a.run if n not in {r.name for r in RUNS}]:
        ap.error(f"unknown: {', '.join(unknown)}")
    if not a.sets and not a.run:
        n = Counter(r.set for r in RUNS)
        print("\n".join(f"{s:16s}{n[s]:5d}  {text}" for s, text in SETS.items()))
        return
    torch.use_deterministic_algorithms(True)
    i, n = map(int, a.part.split("/"))
    for run in [r for r in RUNS if r.set in a.sets or r.name in a.run][i - 1 :: n]:
        path = a.out / "runs" / f"{run.name}.jsonl"
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_suffix(".part")
        with open(unfinished, "w") as f:
            for line in train(run, a.device, a.out / "weights" / run.name):
                print(json.dumps(line), file=f, flush=True)
        unfinished.rename(path)
        print(f"{run.name}: {line['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
