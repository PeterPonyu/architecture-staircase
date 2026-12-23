"""Follow which input bits reach the MLP blocks of networks with saved weights.

  python -m staircase.inside                           every run of the Boolean task with saved weights
  python -m staircase.inside main sgdm --part 1/4      selected sets, one of four parts

Reads results/weights and writes results/inside/<name>.csv with one row per step and bit:

  term           degree of the term that contains the bit, or 0
  share_0        part of the variance of the state at the last position before the MLP block of layer 0 that is due to the bit: a
                 quarter of the mean squared change of the state when the bit is flipped, divided by the variance of the state.
                 For a state that is a sum over the bits, the shares add up to 1. share_1 is the same for layer 1, and so on
  positions_0    effective number of positions to which a head of layer 0 attends from the last position: the exponential of the
                 entropy of its attention weights (mean over heads and inputs), and so on for every layer
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import math
from pathlib import Path

import torch

from .boolean import Boolean
from .model import Transformer, weaken
from .runs import RUNS, SETS

INPUTS = 2048


def attention(layer, x):
    """Attention weights of the last position (inputs, heads, positions) for the input x of a layer."""
    b, t, c = x.shape
    q, k, _ = layer.qkv(layer.ln1(x)).view(b, t, 3, layer.heads, c // layer.heads).unbind(dim=2)
    scores = torch.einsum("bhd,bthd->bht", q[:, -1], k) / math.sqrt(c // layer.heads)
    return (scores if layer.mask is None else scores + layer.mask[-1]).softmax(-1)


@torch.no_grad()
def look(model, task):
    """For one set of weights and per layer: shares of the bits and effective number of attended positions."""
    inputs, states, layers = {}, {}, model.blocks
    handles = [m.register_forward_pre_hook(lambda m, x: inputs.__setitem__(m, x[0])) for m in layers]
    handles += [m.ln2.register_forward_pre_hook(lambda m, x: states.__setitem__(m, x[0][:, -1].double())) for m in layers]
    tokens = task.evaluation[0][:INPUTS]
    model(tokens)
    weights = [attention(m, inputs[m]).double() for m in layers]
    intact = [states[m.ln2] for m in layers]
    variance = [(h - h.mean(0)).square().sum(1).mean() for h in intact]
    shares = [[] for _ in layers]
    for i in range(task.bits):
        flipped = tokens.clone()
        flipped[:, i] = 1 - flipped[:, i]
        model(flipped)
        for out, m, h, v in zip(shares, layers, intact, variance):
            out.append(float((states[m.ln2] - h).square().sum(1).mean() / 4 / v))
    for h in handles:
        h.remove()
    return shares, [float(torch.special.entr(a).sum(-1).exp().mean()) for a in weights]


def rows(model, task):
    degree = {i: k for k, positions in task.positions.items() for i in positions}
    shares, positions = look(model, task)
    return [[i, degree.get(i, 0), *(x[i] for x in shares), *positions] for i in range(task.bits)]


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
        path = a.out / "inside" / f"{run.name}.csv"
        if path.exists() or not files:
            continue
        task = Boolean(run, a.device)
        model = Transformer(task.vocabulary, task.length, run.width, run.layers).to(a.device)
        if run.weak != 1:
            weaken(model, task.positions[4][0], run.weak)
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_suffix(".part")
        with open(unfinished, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["step", "bit", "term", *(f"{x}_{j}" for x in ("share", "positions") for j in range(run.layers))])
            for file in files:
                model.load_state_dict(torch.load(file, map_location=a.device, weights_only=True))
                w.writerows([file.stem, *row[:2], *(f"{v:.6g}" for v in row[2:])] for row in rows(model, task))
        unfinished.rename(path)
        print(run.name, flush=True)


if __name__ == "__main__":
    main()
