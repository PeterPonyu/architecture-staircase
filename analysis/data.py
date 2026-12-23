"""The runs of the article, read from the data tables and grouped as in the figures and tables."""

from functools import cached_property
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats

ACQUIRED, PARTIAL = 0.3, 0.1  # final absolute correlation with the highest-degree term
VISIBLE = 0.001  # smallest share of the variance of its input at which a bit counts as visible to an MLP block
OPTS = ("adamw", "muon", "sgdm")
PAIR = ("adamw", "muon")
BLOCKS = ("a0", "a1", "m0", "m1")  # attention and MLP blocks of layers 0 and 1
TWO = ("none", "attention")
PARTS = ("pattern", "content", "heads3")
FIRST, NEW = range(1000), range(1000, 2000)  # seeds of the first networks and of the networks that were added to repeat the tests or to enlarge groups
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
        self.fit, self.fits = float(fit[-1]), fit
        self.top = abs(self.rho[self.D][-1])
        self.status = outcome(self.top)
        self.finite = bool(np.isfinite(self.fit))
        self.parameters = (row["trained"], row["fixed"])

    def every(self, interval):
        """The same run with an evaluation every `interval` steps."""
        keep = [i for i, s in enumerate(self.steps) if s % interval == 0]
        return Run(self.row, [self.steps[i] for i in keep], self.fits[keep], {k: v[keep] for k, v in self.rho.items()})

    def until(self, last):
        """The same run up to a step."""
        n = self.steps.index(last) + 1
        return Run(self.row, self.steps[:n], self.fits[:n], {k: v[:n] for k, v in self.rho.items()})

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
        self.folder = folder = Path(folder)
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

    def frozen(self, set, parts=tuple(ARMS), seeds=None, **settings):
        return {a: self.pick(set, seeds, frozen=a, **settings) for a in parts}

    # ------------------------------------------------------------------ freezing
    @cached_property
    def core(self):
        """The main setting: 16 bits, width 128, two layers. The runs with frozen MLP blocks have seeds 15-29 and 45 new ones."""
        out = {}
        for o in PAIR:
            mlp = self.pick("main", optimizer=o, frozen="mlp")
            out[o] = {**self.frozen("main", TWO, FIRST, optimizer=o), "mlp": mlp}
            out[o]["matched"] = same_seeds(out[o]["none"] + self.replication.core[o]["none"], mlp)
        out["sgdm"] = self.frozen("sgdm", optimizer="sgdm")
        return out

    @cached_property
    def replication(self):
        """The runs with new seeds that repeat the primary tests, grouped like the first ones."""
        return Replication(self)

    @cached_property
    def long(self):
        """The main setting with 16,000 steps, seeds 15-44."""
        return {o: self.frozen("long", TWO, optimizer=o) for o in OPTS}

    # ------------------------------------------------------------------ attention trained in part or for a part of the time
    @cached_property
    def parts(self):
        """The main setting with a part of every attention block frozen: queries and keys, values and output matrix, or three of four heads."""
        return {o: {**{a: self.core[o][a] for a in TWO}, **self.frozen("parts", PARTS, optimizer=o)} for o in PAIR}

    @cached_property
    def timing(self):
        """optimizer -> "stop" or "start" -> step -> runs with attention trained up to or from this step, seeds 15-44. Stopping at step 0 and
        starting at the last step mean frozen attention."""
        out = {}
        for o in PAIR:
            never, always = ([r for r in self.core[o][a] if r.seed < 45] for a in ("attention", "none"))
            out[o] = {}
            for how, first, last in (("stop", never, always), ("start", always, never)):
                steps = sorted({int(r.row[how]) for r in self.pick(how, optimizer=o)})
                out[o][how] = {0: first, **{t: self.pick(how, optimizer=o, **{how: t}) for t in steps}, 4000: last}
        return out

    @cached_property
    def reset(self):
        """optimizer -> attention after step 4,000 -> runs with 8,000 steps and the same seeds, 15-44: it is trained on, it keeps its weights
        or it returns to its initial weights and stays there."""
        return {
            o: {
                "trained": [r.until(8000) for r in self.long[o]["none"]],
                "kept": self.pick("reset", optimizer=o, stop=4000),
                "initial": self.pick("reset", optimizer=o, reset=4000),
            }
            for o in PAIR
        }

    @cached_property
    def weak(self):
        """Factor on the attention to one bit of the degree-4 term -> Muon runs with frozen attention, seeds 15-44."""
        out = {1.0: [r for r in self.core["muon"]["attention"] if r.seed < 45]}
        return out | {x: self.pick("weak", weak=x) for x in (0.3, 0.1, 0.03, 0.01)}

    @cached_property
    def relevant(self):
        """The main target with 10 input bits, all of which belong to a term."""
        return {o: self.frozen("bits10", TWO, optimizer=o) for o in PAIR}

    @cached_property
    def cosine(self):
        """The main setting with a warm-up and a cosine decay of the learning rates."""
        return {o: self.frozen("cosine", TWO, optimizer=o) for o in PAIR}

    @cached_property
    def decay(self):
        """The main setting with weight decay: 0.1 under AdamW, 0.01 in Muon runs."""
        return {o: self.frozen("decay", TWO, optimizer=o) for o in PAIR}

    @cached_property
    def scales(self):
        """optimizer -> factor on the initial query and key weights -> frozen part -> runs."""
        return {o: {x: self.frozen("scale", TWO, optimizer=o, qk_scale=x) for x in (2, 4, 8)} for o in PAIR}

    @cached_property
    def inside(self):
        return pd.read_csv(self.folder / "inside.csv.gz")

    @cached_property
    def attended(self):
        """run -> table (step, layer) with the effective number of positions to which a head attends from the last position."""
        t = self.inside.drop_duplicates(["run", "step"]).set_index("step")[["run", "positions_0", "positions_1"]]
        return {run: x.drop(columns="run") for run, x in t.groupby("run", sort=False)}

    @cached_property
    def strongest(self):
        """run -> share of the strongest bit before the MLP block of layer 0, at every step with saved weights."""
        t = self.inside.groupby(["run", "step"], sort=False)["share_0"].max()
        return {run: x.droplevel(0) for run, x in t.groupby(level=0, sort=False)}

    @cached_property
    def shares(self):
        """run -> degree of a term (0: bits without a term) -> table (step, bit) with the share of the bit in the variance of the state
        before the MLP block that it reaches best. Every seed has its own assignment of bits to terms."""
        t = self.inside.assign(share=self.inside[["share_0", "share_1"]].max(axis=1))
        tables = {k: x.pivot(index="step", columns="bit", values="share") for k, x in t.groupby(["run", "term"], sort=False)}
        out = {}
        for (run, k), x in tables.items():
            out.setdefault(run, {})[int(k)] = x
        return out

    def seen(self, run, k=4):
        """Part of the bits of the degree-k term that is visible to an MLP block, at every step with saved weights."""
        return (self.shares[run.id][k] >= VISIBLE).mean(axis=1)

    @cached_property
    def by_block(self):
        """(optimizer of the attention blocks, optimizer of the MLP blocks) -> unfrozen runs of the main setting."""
        out = {(o, o): self.core[o]["none"] for o in PAIR}
        return {**out, **{(a, m): self.pick("by_block", optimizer=m, attention_optimizer=a) for a, m in (PAIR, PAIR[::-1])}}

    @cached_property
    def attention_rates(self):
        """Muon rate of the attention blocks -> runs with the usual Muon rate for the MLP blocks. Rate 0 is frozen attention."""
        out = {0.0: self.core["muon"]["attention"], 0.02: self.core["muon"]["none"]}
        out |= {x: self.pick("by_block", optimizer="muon", attention_optimizer="muon", attention_rate=x) for x in (0.002, 0.006)}
        return dict(sorted(out.items()))

    @cached_property
    def wide(self):
        """24 bits, width 256. Under Muon the unfrozen runs and those with frozen attention are the ones of the primary test."""
        out = {}
        for o in PAIR:
            pilot, new = self.frozen("pilot", optimizer=o, bits=24), self.replication.wide[o] if o == "muon" else {"none": []}
            c = self.frozen("bits24", TWO, FIRST if o == "muon" else None, optimizer=o)
            mlp = pilot["mlp"] + self.pick("bits24", optimizer=o, frozen="mlp")
            out[o] = {**c, "mlp": mlp, "matched": pilot["none"] + same_seeds(c["none"] + new["none"], mlp)}
        return out

    @cached_property
    def deep(self):
        """Four layers."""
        return {o: self.frozen("layers4", optimizer=o) for o in PAIR}

    @cached_property
    def five(self):
        """The target with a fifth degree. Under Muon the unfrozen runs and those with frozen attention are the ones of the primary test."""
        pilot = {o: self.frozen("pilot", optimizer=o, target="fifth") for o in PAIR}
        new = {o: self.frozen("degree5", optimizer=o) for o in PAIR}
        mlp = pilot["muon"]["mlp"] + new["muon"]["mlp"]
        return {
            "adamw": {a: pilot["adamw"][a] + new["adamw"][a] for a in ARMS},
            "muon": {
                **self.frozen("degree5", TWO, FIRST, optimizer="muon"),
                "mlp": mlp,
                "matched": pilot["muon"]["none"] + same_seeds(new["muon"]["none"], new["muon"]["mlp"]),
            },
        }

    @cached_property
    def rates(self):
        """Learning rate -> frozen part -> runs. For Muon the rate of the block matrices."""
        parts = TWO
        out = {
            "adamw": {x: self.frozen("adamw_rate", parts, adamw_rate=x) for x in (0.002, 0.004)},
            "muon": {x: self.frozen("muon_rate", parts, matrix_rate=x) for x in (0.01, 0.04)},
        }
        return {o: {x: c for x, c in cells.items() if c["none"]} for o, cells in out.items()}

    @cached_property
    def group_rates(self):
        """Muon runs by the learning rate of the weights that AdamW trains."""
        return {x: self.frozen("group_rate", TWO, adamw_rate=x) for x in (3e-4, 3e-3)}

    @cached_property
    def held_out(self):
        """Outcomes on the 8,192 inputs that never occurred in training."""

        def unseen(runs):
            return [SimpleNamespace(top=t, status=outcome(t)) for t in np.abs(exact([r.row["unseen_4"] for r in runs]))]

        return {o: {a: unseen(v) for a, v in self.frozen("held_out", TWO, optimizer=o).items()} for o in PAIR}

    @cached_property
    def settings(self):
        """optimizer -> [(setting, frozen part -> runs)]. The comparisons of the primary tests are followed by those with new seeds."""
        out, new = {}, self.replication
        for o in PAIR:
            rows = [("main setting", self.core[o]), ("main setting, new seeds", new.core[o])]
            rows += [("held-out inputs", self.held_out[o]), ("weight decay", self.decay[o])]
            rows += [("rate schedule", self.cosine[o]), *((f"rate {x:g}", c) for x, c in self.rates[o].items())]
            if o == "muon":
                rows += [(f"AdamW rate {x:g}", c) for x, c in self.group_rates.items()]
            rows += [(f"initial Q, K × {x}", c) for x, c in self.scales[o].items()]
            rows += [("four layers", self.deep[o]), ("10 bits, all relevant", self.relevant[o])]
            for name, key, first, again in (("24 bits, width 256", "24 bits", self.wide, new.wide), ("fifth degree", "fifth degree", self.five, new.five)):
                rows += [(name, first[o]), *([(f"{key}, new seeds", again[o])] if o in again else [])]
            out[o] = rows
        return out

    @cached_property
    def blocks(self):
        """optimizer -> set of frozen blocks -> runs. AdamW and Muon share the runs with all blocks frozen."""
        everything = self.pick("combinations", frozen="+".join(BLOCKS))
        out, seeds = {}, {r.seed for r in everything}
        for o in PAIR:
            whole = {a: self.core[o][a] + self.replication.core[o].get(a, []) for a in ARMS}
            out[o] = {ARMS[a]: [r for r in runs if r.seed in seeds] for a, runs in whole.items()}
            for r in self.pick("combinations", optimizer=o):
                out[o].setdefault(frozenset(r.row["frozen"].split("+")), []).append(r)
            out[o][frozenset(BLOCKS)] = everything
        return out

    @cached_property
    def pilots(self):
        """optimizer -> [(setting, frozen part -> runs)] for the pilot runs."""
        two = TWO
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
        return {o: self.core[o]["none"] for o in OPTS}

    @cached_property
    def order_fine(self):
        """The same runs with an evaluation every 5 steps, if the data contain them."""
        runs = {o: self.pick("main_fine", FIRST, optimizer=o) for o in OPTS}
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
        """Frozen part -> tokens -> optimizer -> runs of the copying task."""
        out = {a: {} for a in ARMS}
        for row in self.copying[self.copying["set"] == "copying"].sort_values(["tokens", "seed"]).to_dict("records"):
            c = self.scores[row["run"]]
            t = row["emergence_step"]
            out[row["frozen"]].setdefault(row["tokens"], {o: [] for o in OPTS})[row["optimizer"]].append(
                SimpleNamespace(
                    seed=row["seed"],
                    steps=c["step"].to_numpy(),
                    score=(c["repeated"] - c["first"]).to_numpy(),
                    emergence=None if np.isnan(t) else int(t),
                )
            )
        return out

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


class Replication:
    """Runs with new seeds for the primary tests. The unfrozen runs of the main setting were evaluated every 5 steps; the evaluations
    every 50 steps are taken from them."""

    def __init__(self, src):
        self.ablation = src.ablation
        self.order_fine = {o: src.pick("main_fine", NEW, optimizer=o) for o in OPTS}
        self.order = {o: [r.every(50) for r in runs] for o, runs in self.order_fine.items()}
        self.core = {o: {"none": self.order[o], "attention": src.pick("main", NEW, optimizer=o, frozen="attention")} for o in PAIR}
        self.wide = {"muon": src.frozen("bits24", TWO, NEW, optimizer="muon")}
        self.five = {"muon": src.frozen("degree5", TWO, NEW, optimizer="muon")}
        self.acquirers = {o: [r for r in runs if r.id in self.ablation and r.status == "acquired"] for o, runs in self.order.items()}


def same_seeds(runs, others):
    """The runs whose seeds occur among the other runs."""
    seeds = {r.seed for r in others}
    return [r for r in runs if r.seed in seeds]


def matched(cell):
    """The unfrozen runs with the seeds of the runs with frozen MLP blocks."""
    return cell["matched"] if "matched" in cell else same_seeds(cell["none"], cell["mlp"])


def reached(runs, k):
    """Share of the runs that have had a correlation of 0.3 or more with degree k at this or an earlier evaluation."""
    return np.array(runs[0].steps), np.mean([np.maximum.accumulate(np.abs(r.rho[k]) >= ACQUIRED) for r in runs], 0)


def share(runs, k):
    """Share of the runs with a correlation of 0.3 or more with degree k, at every evaluation."""
    return np.array(runs[0].steps), np.mean([np.abs(r.rho[k]) >= ACQUIRED for r in runs], 0)
