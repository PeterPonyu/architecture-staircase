"""Replace the output of blocks in trained networks and measure what is left of every term.

  python -m staircase.ablation                         every run with saved weights
  python -m staircase.ablation main sgdm --part 1/4    selected sets, one of four parts

Reads results/weights and writes results/ablation/<name>.csv with one row per step, replacement and block:

  none     the intact network
  mean     the output of the block is replaced by its mean over the evaluation inputs at each position
  other    it is replaced by its output for another input (mean of eight random assignments)
  flipped  it is replaced by its output for the same input with one bit of a term flipped

The columns degree_1, degree_2, ... give the correlation of the network output with each term. For "flipped" they give the
share of the change in the network output that passes through the block (mean over the bits of the term).
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
from contextlib import contextmanager
from pathlib import Path

import torch

from .boolean import Boolean, output, pearson, term
from .model import Transformer, block_matrices, select
from .runs import RUNS, SETS

SAMPLES = 8


@contextmanager
def hooks(modules, function):
    handles = [m.register_forward_hook(function) for m in modules]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def recorded(model, tokens, modules):
    """Network output and the outputs of the given modules."""
    store = {}
    with hooks(modules, lambda m, _, out: store.__setitem__(m, out)):
        f = output(model, tokens)
    return f, store


def replaced(model, tokens, outputs):
    """Network output when some modules return the given outputs."""
    with hooks(outputs, lambda m, *_: outputs[m]):
        return output(model, tokens)


@torch.no_grad()
def ablate(model, task):
    """Rows (replacement, block, one value per term) for one set of weights."""
    ends = {b: pair[1] for b, pair in block_matrices(model).items()}  # the output of a block is that of its second matrix
    groups = {name: [ends[b] for b in select(ends, name)] for name in ("attention", "mlp", *ends)}
    tokens, signs, _ = task.evaluation
    terms = {k: term(signs, s) for k, s in task.positions.items()}
    correlations = lambda f: [pearson(f, t) for t in terms.values()]  # noqa: E731

    f, outputs = recorded(model, tokens, list(ends.values()))
    rows = [("none", "none", correlations(f))]
    means = {m: out.mean(dim=0)[None].expand_as(out) for m, out in outputs.items()}
    rows += [("mean", name, correlations(replaced(model, tokens, {m: means[m] for m in group}))) for name, group in groups.items()]

    g = torch.Generator().manual_seed(4242 + task.seed)
    samples = [torch.randperm(len(tokens), generator=g).to(tokens.device) for _ in range(SAMPLES)]
    for name, group in groups.items():
        values = [0.0] * len(terms)
        for s in samples:
            c = correlations(replaced(model, tokens, {m: outputs[m][s] for m in group}))
            values = [v + x / SAMPLES for v, x in zip(values, c)]
        rows.append(("other", name, values))

    shares = {name: [] for name in groups}
    for k, positions in task.positions.items():
        total, through = 0.0, dict.fromkeys(groups, 0.0)
        for i in positions:
            flipped = tokens.clone()
            flipped[:, i] = 1 - flipped[:, i]
            f_flipped, outputs_flipped = recorded(model, flipped, list(ends.values()))
            total += float(((f_flipped - f) * terms[k]).mean()) / len(positions)
            for name, group in groups.items():
                f_block = replaced(model, tokens, {m: outputs_flipped[m] for m in group})
                through[name] += float(((f_block - f) * terms[k]).mean()) / len(positions)
        for name in groups:
            shares[name].append(through[name] / total if abs(total) > 1e-6 else None)
    return rows + [("flipped", name, v) for name, v in shares.items()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="*", metavar="set")
    ap.add_argument("--part", default="1/1", metavar="I/N")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if unknown := [s for s in a.sets if s not in SETS]:
        ap.error(f"unknown: {', '.join(unknown)}")
    torch.use_deterministic_algorithms(True)
    i, n = map(int, a.part.split("/"))
    for run in [r for r in RUNS if r.save and (not a.sets or r.set in a.sets)][i - 1 :: n]:
        files = sorted((a.out / "weights" / run.name).glob("*.pt"), key=lambda p: int(p.stem))
        path = a.out / "ablation" / f"{run.name}.csv"
        if path.exists() or not files:
            continue
        task = Boolean(run, a.device)
        model = Transformer(task.vocabulary, task.length, run.width, run.layers).to(a.device)
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_suffix(".part")
        with open(unfinished, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["step", "replacement", "block", *(f"degree_{k}" for k in task.positions)])
            for file in files:
                model.load_state_dict(torch.load(file, map_location=a.device, weights_only=True))
                w.writerows([file.stem, how, block, *values] for how, block, values in ablate(model, task))
        unfinished.rename(path)
        print(run.name, flush=True)


if __name__ == "__main__":
    main()
