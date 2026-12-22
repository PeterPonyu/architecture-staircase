"""The runs of the article, read from the data tables and grouped as in the figures and tables."""

from functools import cached_property
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats

ACQUIRED, PARTIAL = 0.3, 0.1  # final absolute correlation with the highest-degree term
OPTS = ("adamw", "muon", "sgdm")
PAIR = ("adamw", "muon")
BLOCKS = ("a0", "a1", "m0", "m1")  # attention and MLP blocks of layers 0 and 1
ARMS = {"none": frozenset(), "attention": frozenset(("a0", "a1")), "mlp": frozenset(("m0", "m1"))}
DEGREES = {
    "main": (1, 2, 3, 4),
    "fifth": (1, 2, 3, 4, 5),
    "gapped": (1, 3, 4),
    "decaying": (1, 2, 3, 4),
    "growing": (1, 2, 3, 4),
    "single": (3,),
}


def outcome(top):
    return "acquired" if top >= ACQUIRED else "partial" if top >= PARTIAL else "failed"


class Run:
    """One run of the Boolean task: its settings (row) and the correlation with every term at every evaluation (rho)."""

    def __init__(self, row, steps, fit, rho):
        self.row, self.id, self.seed, self.repeat = row, row["run"], int(row["seed"]), int(row["repeat"])
        self.degrees = DEGREES[row["target"]]
        self.D = self.degrees[-1]
        self.steps = [int(s) for s in steps]
        self.rho = {k: np.asarray(rho[k], float) for k in self.degrees}
        self.fit = float(fit[-1])
        self.top = abs(self.rho[self.D][-1])
        self.status = outcome(self.top)
        self.finite = bool(np.isfinite(self.fit))
        self.parameters = (row["trained"], row["fixed"])

    def learned(self, *degrees):
        return all(abs(self.rho[k][-1]) >= ACQUIRED for k in degrees)

    def half(self, k, after=-1):
        """Half-learning time: the first evaluation (later than `after`) at half of the final correlation or more."""
        a = np.abs(self.rho[k])
        goal = 0.5 * a[-1]
        return next((s for s, v in zip(self.steps, a) if s > after and goal > 1e-6 and v >= goal), None)

    def si(self, degrees=None):
        """Staircase index: geometric mean of the ratios of successive half-learning times. Times at step 0 are left out."""
        t = [t for t in map(self.half, degrees or self.degrees) if t]
        return float(np.exp(np.mean(np.log([b / a for a, b in zip(t, t[1:])])))) if len(t) > 1 else None

    def rank_index(self):
        """Spearman correlation between degree and half-learning time."""
        t = [self.half(k) for k in self.degrees]
        return None if None in t or len(set(t)) == 1 else float(stats.spearmanr(self.degrees, t)[0])


def exact(values):
    """Single-precision numbers that were written with nine digits."""
    return np.asarray(values, np.float32).astype(float)


class Runs:
    """All runs of the article; each property is one group, mostly optimizer -> frozen part -> runs."""

    def __init__(self, folder="data"):
        folder = Path(folder)
        self.table = pd.read_csv(folder / "boolean_runs.csv")
        curves = dict(tuple(pd.read_csv(folder / "boolean_training.csv.gz").groupby("run", sort=False)))
        self.runs = []
        for row in self.table.to_dict("records"):
            c = curves[row["run"]]
            self.runs.append(Run(row, c["step"], exact(c["fit"]), {k: exact(c[f"correlation_{k}"]) for k in DEGREES[row["target"]]}))
        self.copying = pd.read_csv(folder / "copying_runs.csv")
        self.scores = dict(tuple(pd.read_csv(folder / "copying_training.csv.gz").groupby("run", sort=False)))
        # run -> step -> (replacement, block) -> one value per degree
        self.ablation = {}
        a = pd.read_csv(folder / "ablation.csv.gz", keep_default_na=False, na_values=[""])
        values = a.filter(like="degree_").to_numpy(float)
        single = a["replacement"].isin(["none", "mean"])  # the other values are averages or ratios with twelve digits
        values[single] = exact(values[single])
        for run, step, how, block, v in zip(a["run"], a["step"], a["replacement"], a["block"], values):
            self.ablation.setdefault(run, {}).setdefault(int(step), {})[how, block] = v

    def pick(self, set, seeds=None, **settings):
        """Runs of one set with the given settings, sorted by seed."""
        out = [
            r
            for r in self.runs
            if r.row["set"] == set and all(r.row[k] == v for k, v in settings.items()) and (seeds is None or r.seed in seeds)
        ]
        return sorted(out, key=lambda r: (r.seed, r.repeat))

    def frozen(self, set, parts=tuple(ARMS), **settings):
        return {a: self.pick(set, frozen=a, **settings) for a in parts}

    # ------------------------------------------------------------------ freezing
    @cached_property
    def core(self):
        """The main setting: 16 bits, width 128, two layers."""
        return {o: self.frozen("main", optimizer=o) for o in PAIR}

    @cached_property
    def long(self):
        """The main setting with 16,000 steps, seeds 15-44."""
        return {o: self.frozen("long", ("none", "attention"), optimizer=o) for o in PAIR}

    @cached_property
    def by_block(self):
        """(optimizer of the attention blocks, optimizer of the MLP blocks) -> unfrozen runs of the main setting, seeds 15-44."""
        out = {(o, o): self.pick("main", range(15, 45), optimizer=o, frozen="none") for o in PAIR}
        return {**out, **{(a, m): self.pick("by_block", optimizer=m, attention_optimizer=a) for a, m in (PAIR, PAIR[::-1])}}

    @cached_property
    def attention_rates(self):
        """Muon rate of the attention blocks -> runs with the usual Muon rate for the MLP blocks, seeds 15-44. Rate 0 is frozen attention."""
        out = {0.0: self.pick("main", range(15, 45), optimizer="muon", frozen="attention"), 0.02: self.by_block["muon", "muon"]}
        out |= {x: self.pick("by_block", optimizer="muon", attention_optimizer="muon", attention_rate=x) for x in (0.002, 0.006)}
        return dict(sorted(out.items()))

    @cached_property
    def wide(self):
        """24 bits, width 256. The runs with frozen MLP blocks have seeds 0-14, the others 8-22."""
        out = {}
        for o in PAIR:
            new, pilot = self.frozen("bits24", optimizer=o), self.frozen("pilot", optimizer=o, bits=24)
            mlp = pilot["mlp"] + new["mlp"]
            out[o] = {**new, "mlp": mlp, "matched": pilot["none"] + [r for r in new["none"] if r.seed in {r.seed for r in mlp}]}
        return out

    @cached_property
    def deep(self):
        """Four layers."""
        return {o: self.frozen("layers4", optimizer=o) for o in PAIR}

    @cached_property
    def five(self):
        """The target with a fifth degree."""
        pilot = {o: self.frozen("pilot", optimizer=o, target="fifth") for o in PAIR}
        new = self.frozen("degree5", ("none", "attention"))
        return {"adamw": pilot["adamw"], "muon": {**new, "mlp": pilot["muon"]["mlp"], "matched": pilot["muon"]["none"]}}

    @cached_property
    def rates(self):
        """Learning rate -> frozen part -> runs. For Muon the rate of the block matrices."""
        parts = ("none", "attention")
        out = {
            "adamw": {x: self.frozen("adamw_rate", parts, adamw_rate=x) for x in (0.002, 0.004)},
            "muon": {x: self.frozen("muon_rate", parts, matrix_rate=x) for x in (0.01, 0.04)},
        }
        return {o: {x: c for x, c in cells.items() if c["none"]} for o, cells in out.items()}

    @cached_property
    def group_rates(self):
        """Muon runs by the learning rate of the weights that AdamW trains."""
        return {x: self.frozen("group_rate", ("none", "attention"), adamw_rate=x) for x in (3e-4, 3e-3)}

    @cached_property
    def held_out(self):
        """Outcomes on the 8,192 inputs that never occurred in training."""

        def unseen(runs):
            return [SimpleNamespace(top=t, status=outcome(t)) for t in np.abs(exact([r.row["unseen_4"] for r in runs]))]

        return {o: {a: unseen(v) for a, v in self.frozen("held_out", ("none", "attention"), optimizer=o).items()} for o in PAIR}

    @cached_property
    def settings(self):
        """optimizer -> [(setting, frozen part -> runs)]."""
        out = {}
        for o in PAIR:
            rows = [("main setting", self.core[o]), ("held-out inputs", self.held_out[o])]
            rows += [(f"rate {x:g}", c) for x, c in self.rates[o].items()]
            if o == "muon":
                rows += [(f"AdamW rate {x:g}", c) for x, c in self.group_rates.items()]
            out[o] = rows + [("four layers", self.deep[o]), ("24 bits, width 256", self.wide[o]), ("fifth degree", self.five[o])]
        return out

    @cached_property
    def blocks(self):
        """optimizer -> set of frozen blocks -> runs. AdamW and Muon share the runs with all blocks frozen."""
        everything = self.pick("combinations", frozen="+".join(BLOCKS))
        out = {}
        for o in PAIR:
            out[o] = {ARMS[a]: self.pick("main", range(15, 30), optimizer=o, frozen=a) for a in ARMS}
            for r in self.pick("combinations", optimizer=o):
                out[o].setdefault(frozenset(r.row["frozen"].split("+")), []).append(r)
            out[o][frozenset(BLOCKS)] = everything
        return out

    @cached_property
    def pilots(self):
        """optimizer -> [(setting, frozen part -> runs)] for the pilot runs."""
        two = ("none", "attention")
        return {
            "adamw": [
                ("Main setting", self.frozen("pilot", optimizer="adamw", bits=16, target="main")),
                ("24 bits, width 256", self.frozen("pilot", two, optimizer="adamw", bits=24)),
            ],
            "muon": [
                ("Rate 0.01", self.frozen("pilot", optimizer="muon", bits=16, target="main", matrix_rate=0.01)),
                ("24 bits, width 256", self.frozen("pilot", two, optimizer="muon", bits=24)),
                ("Fifth degree", self.frozen("pilot", two, optimizer="muon", target="fifth")),
            ],
            "sgdm": [("SGDM, rate 0.01", self.frozen("pilot", optimizer="sgdm"))],
        }

    @cached_property
    def pilot_blocks(self):
        """Set of frozen blocks -> pilot runs under Muon with a learning rate of 0.02."""
        runs = {}
        for r in self.pick("pilot", optimizer="muon", bits=16, target="main", matrix_rate=0.02):
            runs.setdefault(frozenset() if r.row["frozen"] == "none" else frozenset(r.row["frozen"].split("+")), []).append(r)
        return runs

    # ------------------------------------------------------------------ ablation of trained networks
    @cached_property
    def acquirers(self):
        """Unfrozen runs of the main setting that acquired the degree-4 term."""
        return {o: [r for r in self.order[o] if r.id in self.ablation and r.status == "acquired"] for o in OPTS}

    @cached_property
    def routes(self):
        """Muon runs that acquired the highest degree, with trained and with frozen attention."""

        def of(part):
            return [r for c in (self.wide["muon"], self.five["muon"]) for r in c[part] if r.id in self.ablation and r.status == "acquired"]

        return {"none": self.acquirers["muon"] + of("none"), "attention": of("attention")}

    @cached_property
    def other_seeds(self):
        """Unfrozen runs with seeds 100-114."""
        return {o: self.pick("other_seeds", optimizer=o) for o in PAIR}

    # ------------------------------------------------------------------ order, depth, width and input length
    @cached_property
    def order(self):
        """The unfrozen runs of the main setting under all three optimizers."""
        return {**{o: self.core[o]["none"] for o in PAIR}, "sgdm": self.pick("sgdm")}

    @cached_property
    def order_fine(self):
        """The same runs with an evaluation every 5 steps, if the data contain them."""
        runs = {o: self.pick("main_fine", optimizer=o) for o in OPTS}
        return runs if all(runs.values()) else self.order

    @cached_property
    def sgdm_rates(self):
        return {x: self.pick("sgdm_rate", matrix_rate=x) for x in (0.05, 0.1)}

    @cached_property
    def depth(self):
        """Layers -> optimizer -> runs. One layer had 16,000 steps, two and four layers 4,000."""
        return {
            1: {o: self.pick("layers1", optimizer=o) for o in PAIR},
            2: {o: self.order[o] for o in PAIR},
            4: {o: self.deep[o]["none"] for o in PAIR},
        }

    @cached_property
    def depth_wide(self):
        """24 bits, width 256, 8,000 steps: layers -> optimizer -> runs."""
        return {l: {o: self.pick("bits24_layers", optimizer=o, layers=l) for o in PAIR} for l in (1, 2)}

    @cached_property
    def width(self):
        """Width -> runs under AdamW with 16 bits and two layers."""
        return {w: self.pilots["adamw"][0][1]["none"] if w == 128 else self.pick("widths", width=w) for w in (64, 128, 256, 512)}

    @cached_property
    def grid(self):
        """(bits, width) -> (layers, optimizer) -> runs."""
        return {
            (b, w): {(l, o): self.pick("grid", bits=b, width=w, layers=l, optimizer=o) for l in (2, 4) for o in PAIR}
            for b in (16, 24, 32)
            for w in (256, 512)
        }

    @cached_property
    def replicates(self):
        """optimizer -> seed -> the unchanged run and three runs with slightly changed initial weights."""
        return {
            o: {s: self.pick("main", (s,), optimizer=o, frozen="none") + self.pick("repeats", (s,), optimizer=o) for s in range(15, 25)}
            for o in PAIR
        }

    # ------------------------------------------------------------------ other tasks
    @cached_property
    def induction(self):
        """Tokens -> optimizer -> runs of the copying task."""
        out = {}
        for row in self.copying[self.copying["set"] == "copying"].sort_values("seed").to_dict("records"):
            c = self.scores[row["run"]]
            t = row["emergence_step"]
            out.setdefault(row["tokens"], {o: [] for o in OPTS})[row["optimizer"]].append(
                SimpleNamespace(
                    seed=row["seed"],
                    steps=c["step"].to_numpy(),
                    score=(c["repeated"] - c["first"]).to_numpy(),
                    emergence=None if np.isnan(t) else int(t),
                )
            )
        return dict(sorted(out.items()))

    @cached_property
    def isolated(self):
        """One term of degree 3 alone."""
        return {o: self.pick("single", optimizer=o) for o in OPTS}

    @cached_property
    def targets(self):
        """Targets with terms of unequal weight or without degree 2."""
        return {t: {o: self.pick("targets", target=t, optimizer=o) for o in OPTS} for t in ("decaying", "gapped", "growing")}

    @cached_property
    def subspace(self):
        """Runs of the copying task with the weight change along three idealized directions."""
        out = []
        for row in self.copying[self.copying["set"].str.startswith("directions")].to_dict("records"):
            c = self.scores[row["run"]].iloc[1:]  # nothing has changed at step 0
            out.append(
                {
                    "sweep": "main" if row["set"] == "directions" else "second",
                    "L": row["tokens"],
                    "batch": row["batch"],
                    "seed": row["seed"],
                    "dim": int(row["components"]),
                    "steps": c["step"].to_numpy(),
                    "share": exact(c["share"]),
                }
            )
        return out


def matched(cell):
    """The unfrozen runs with the seeds of the runs with frozen MLP blocks."""
    if "matched" in cell:
        return cell["matched"]
    seeds = {r.seed for r in cell["mlp"]}
    return [r for r in cell["none"] if r.seed in seeds]


def reached(runs, k):
    """Share of the runs that have had a correlation of 0.3 or more with degree k at this or an earlier evaluation."""
    return np.array(runs[0].steps), np.mean([np.maximum.accumulate(np.abs(r.rho[k]) >= ACQUIRED) for r in runs], 0)


def share(runs, k):
    """Share of the runs with a correlation of 0.3 or more with degree k, at every evaluation."""
    return np.array(runs[0].steps), np.mean([np.abs(r.rho[k]) >= ACQUIRED for r in runs], 0)
