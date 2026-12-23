"""Every training run of the article.

A set is a group of runs that belong together, and a run is listed once even if several analyses use it: the runs with
frozen block combinations, for example, are compared with the unfrozen runs of the set "main" with the same seeds.

Networks that were added to repeat the primary tests, or to enlarge a group, have seeds above 1,000.
"""

from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class Run:
    name: str
    set: str
    task: str  # "boolean" or "copying"
    optimizer: str  # "adamw", "muon" or "sgdm"
    seed: int
    length: int = 16  # input bits of the Boolean task or tokens of a sequence
    target: str = "main"  # target of the Boolean task, see boolean.TARGETS
    width: int = 128
    layers: int = 2
    frozen: str = "none"  # "none", "attention", "mlp", blocks such as "a0+m1" (a attention, m MLP, number layer), or a part of the
    # attention blocks: "pattern" (queries and keys), "content" (values and output matrix) or "heads3" (the first three heads)
    start: int = 0  # first step with training of the attention blocks
    stop: int = 0  # step after which the attention blocks are no longer trained (0: trained to the end)
    reset: int = 0  # step at which the attention blocks return to their initial weights and stay there (0: never)
    weak: float = 1.0  # factor on the attention to one bit of the degree-4 term
    qk_scale: float = 1.0  # factor on the initial query and key weights
    adamw_rate: float = 0.001
    matrix_rate: float = 0.02  # learning rate of Muon and SGDM
    attention_optimizer: str = ""  # optimizer of the attention matrices, if they are not trained like the MLP matrices
    attention_rate: float = 0.0  # learning rate of the attention matrices in this case
    schedule: str = "constant"  # or "cosine": linear warm-up of all learning rates, then cosine decay to zero
    decay: float = 0.0  # weight decay of all trained weights (AdamW and Muon)
    batch: int = 4096  # new inputs or sequences per step
    steps: int = 4000
    interval: int = 50  # steps between evaluations
    held_out: bool = False  # evaluate also on inputs that never occur in training
    noise: float = 0.0  # relative size of random noise added to the initial weights
    repeat: int = 0  # number of the noise sample
    save: bool = False  # keep the weights at the steps in SAVED
    directions: bool = False  # follow the weights along three idealized directions


SAVED = (0, 50, 100, 150, 200, 300, 450, 700, 1050, 1650, 2600, 4000, 8000, 16000)

SETS = {
    "main": "16 bits, width 128, two layers; unfrozen, frozen attention, frozen MLP",
    "sgdm": "the main setting under SGDM; unfrozen, frozen attention, frozen MLP",
    "main_fine": "the unfrozen runs of these two sets with an evaluation every 5 steps",
    "combinations": "the other combinations of frozen blocks in the main setting",
    "long": "the main setting with 16,000 steps; unfrozen and frozen attention",
    "by_block": "the main setting with another optimizer or learning rate for the attention blocks than for the MLP blocks",
    "parts": "the main setting with a part of every attention block frozen: queries and keys, values and output matrix, or three heads",
    "stop": "the main setting with attention blocks that are trained only up to a step",
    "start": "the main setting with attention blocks that are trained only from a step on",
    "reset": "the main setting with 8,000 steps; at step 4,000 attention goes back to its initial weights or stays as trained, without further training",
    "weak": "the main setting with frozen attention that attends less to one bit of the degree-4 term",
    "scale": "the main setting with larger initial weights of the queries and keys",
    "cosine": "the main setting with a warm-up and a cosine decay of all learning rates",
    "decay": "the main setting with weight decay",
    "bits10": "10 bits, without bits that do not matter for the target; unfrozen and frozen attention",
    "bits24": "24 bits and width 256",
    "degree5": "target with a fifth degree",
    "layers4": "four layers",
    "muon_rate": "other learning rates of Muon",
    "group_rate": "Muon with other learning rates for the weights that AdamW trains",
    "adamw_rate": "other learning rates of AdamW",
    "held_out": "evaluation on inputs that never occur in training",
    "sgdm_rate": "other learning rates of SGDM",
    "repeats": "seeds repeated after a small change of the initial weights",
    "other_seeds": "unfrozen runs with other seeds, for ablation",
    "layers1": "one layer, 16,000 steps",
    "pilot": "pilot runs of the freezing experiments",
    "widths": "other widths",
    "grid": "input length, width and depth",
    "bits24_layers": "one and two layers with 24 bits, 8,000 steps",
    "targets": "targets with other weights or without degree 2",
    "single": "a single term of degree 3",
    "copying": "copying task",
    "directions": "copying task, weight changes along three directions",
    "directions_fine": "the same with an evaluation every 10 steps",
}
PAIR = ("adamw", "muon")
ALL = ("adamw", "muon", "sgdm")
TWO = ("none", "attention")
MAIN = ("none", "attention", "mlp")


def boolean(label, optimizers, seeds, frozen=("none",), **options):
    """Runs of the Boolean task. The set is the part of the label before the first colon."""
    for o in optimizers:
        for f in frozen:
            for s in seeds:
                part = "" if f == "none" else f"_{f}"
                yield Run(f"{label.replace(':', '_')}_{o}{part}_s{s}", label.split(":")[0], "boolean", o, s, frozen=f, **options)


def copying(label, optimizers, seeds, **options):
    for o in optimizers:
        for s in seeds:
            yield Run(f"{label.replace(':', '_')}_{o}_s{s}", label.split(":")[0], "copying", o, s, **options)


def new(first, n):
    return range(1000 + first, 1000 + first + n)


def _runs():
    yield from boolean("main", PAIR, range(15, 75), save=True)
    yield from boolean("main", PAIR, range(15, 75), ("attention",))
    yield from boolean("main", PAIR, range(15, 30), ("mlp",))
    yield from boolean("sgdm", ("sgdm",), range(15, 75), save=True)
    yield from boolean("main_fine", ALL, range(15, 75), interval=5)
    blocks = ("a0", "a1", "m0", "m1")
    others = ["+".join(c) for n in (1, 2, 3) for c in combinations(blocks, n) if c not in (("a0", "a1"), ("m0", "m1"))]
    yield from boolean("combinations", PAIR, range(15, 30), others)
    yield from boolean("combinations", ("adamw",), range(15, 30), ("+".join(blocks),))  # AdamW trains all other weights in every run
    yield from boolean("long", PAIR, range(15, 45), TWO, steps=16000)
    for name, optimizer, rate, mlp in (
        ("adamw", "adamw", 0.001, "muon"),
        ("muon", "muon", 0.02, "adamw"),
        ("muon0.002", "muon", 0.002, "muon"),
        ("muon0.006", "muon", 0.006, "muon"),
    ):
        yield from boolean(f"by_block:{name}", (mlp,), range(15, 75), attention_optimizer=optimizer, attention_rate=rate)
    yield from boolean("bits24", PAIR, range(8, 23), TWO, length=24, width=256, save=True)
    yield from boolean("bits24", PAIR, range(8, 15), ("mlp",), length=24, width=256)
    yield from boolean("degree5", ("muon",), range(15, 40), TWO, target="fifth", save=True)
    yield from boolean("layers4", PAIR, range(15, 30), MAIN, layers=4)
    for rate in (0.01, 0.04):
        yield from boolean(f"muon_rate:{rate}", ("muon",), range(15, 30), TWO, matrix_rate=rate)
    for rate in (0.0003, 0.003):
        yield from boolean(f"group_rate:{rate}", ("muon",), range(15, 25), TWO, adamw_rate=rate)
    for rate in (0.002, 0.004):
        yield from boolean(f"adamw_rate:{rate}", ("adamw",), range(15, 25), TWO, adamw_rate=rate)
    yield from boolean("held_out", PAIR, range(15, 25), TWO, held_out=True)
    for rate in (0.05, 0.1):
        yield from boolean(f"sgdm_rate:{rate}", ("sgdm",), range(15, 25), matrix_rate=rate)
    for n in (1, 2, 3):
        yield from boolean(f"repeats:{n}", PAIR, range(15, 25), noise=1e-6, repeat=n)
    yield from boolean("other_seeds", ("adamw",), range(100, 115), save=True)
    yield from boolean("other_seeds", ("muon",), range(100, 115), matrix_rate=0.01, save=True)
    yield from boolean("layers1", PAIR, range(15, 25), layers=1, steps=16000)

    yield from boolean("pilot", ("adamw",), range(15), MAIN)
    yield from boolean("pilot:0.01", ("muon", "sgdm"), range(5), MAIN, matrix_rate=0.01)
    yield from boolean("pilot", ("muon",), range(15), ("none", "a0", "a1", "m0", "m1", "+".join(blocks)))
    yield from boolean("pilot:bits24", PAIR, range(8), MAIN, length=24, width=256)
    yield from boolean("pilot:degree5", PAIR, range(15), MAIN, target="fifth")
    for width, n in ((64, 8), (256, 5), (512, 5)):
        yield from boolean(f"widths:{width}", ("adamw",), range(n), width=width)
    for bits in (16, 24, 32):
        for width, n in ((256, 5), (512, 3)):
            for layers in (2, 4):
                yield from boolean(
                    f"grid:{bits}bits_{width}_{layers}layers",
                    PAIR,
                    range(n),
                    length=bits,
                    width=width,
                    layers=layers,
                    steps=8000 if bits == 32 else 4000,
                )
    for layers in (1, 2):
        yield from boolean(f"bits24_layers:{layers}", PAIR, range(3), length=24, width=256, layers=layers, steps=8000)
    for target in ("decaying", "gapped", "growing"):
        yield from boolean(f"targets:{target}", ALL, range(15), target=target)
    yield from boolean("single", ALL, range(5), target="single")

    for tokens in (64, 128, 256):
        yield from copying(f"copying:{tokens}", ALL, range(10), length=tokens, batch=64, steps=3000, interval=5)
    for tokens in (64, 96, 128, 192, 256):
        yield from copying(
            f"directions:{tokens}", ("adamw",), range(9), length=tokens, batch=64, steps=15000, interval=100, directions=True
        )
    for batch, rate in ((64, 0.001), (256, 0.0003)):
        for tokens in (64, 128, 256):
            yield from copying(
                f"directions_fine:{tokens}_batch{batch}",
                ("adamw",),
                range(3),
                length=tokens,
                batch=batch,
                adamw_rate=rate,
                steps=10000,
                interval=10,
                directions=True,
            )

    # the primary tests with new seeds; the evaluations every 50 steps are part of those every 5 steps
    yield from boolean("main_fine", ALL, new(15, 60), interval=5, save=True)
    yield from boolean("main", PAIR, new(15, 60), ("attention",), save=True)
    yield from boolean("bits24", ("muon",), new(8, 30), TWO, length=24, width=256)
    yield from boolean("degree5", ("muon",), new(15, 50), TWO, target="fifth")

    # attention trained in part, for a part of the time or with a schedule
    yield from boolean("parts", PAIR, range(15, 75), ("pattern", "content", "heads3"), save=True)
    for step in (20, 50, 100, 200, 450, 1050):
        yield from boolean(f"stop:{step}", PAIR, range(15, 45), stop=step, save=True)
    for step in (200, 450, 1050, 2000):
        yield from boolean(f"start:{step}", PAIR, range(15, 45), start=step, save=True)
    yield from boolean("reset:initial", PAIR, range(15, 45), steps=8000, reset=4000)
    yield from boolean("reset:held", PAIR, range(15, 45), steps=8000, stop=4000)
    for factor in (0.3, 0.1, 0.03, 0.01):
        yield from boolean(f"weak:{factor}", ("muon",), range(15, 45), ("attention",), weak=factor, save=True)
    for factor in (2, 4, 8):
        yield from boolean(f"scale:{factor}", PAIR, range(15, 45), TWO, qk_scale=float(factor), save=True)
    for o, decay in (("adamw", 0.1), ("muon", 0.01)):
        yield from boolean(f"decay:{decay}", (o,), range(15, 45), TWO, decay=decay)
    yield from boolean("bits10", PAIR, range(15, 75), TWO, length=10)
    yield from boolean("cosine", PAIR, range(15, 45), TWO, schedule="cosine")
    for tokens in (64, 128, 256):
        for f in ("attention", "mlp"):
            yield from copying(f"copying:{tokens}_{f}", ALL, range(10), length=tokens, batch=64, steps=3000, interval=5, frozen=f)

    # freezing under SGDM
    yield from boolean("sgdm", ("sgdm",), range(15, 75), ("attention", "mlp"), save=True)
    yield from boolean("long", ("sgdm",), range(15, 45), TWO, steps=16000)

    # larger groups
    yield from boolean("main", PAIR, new(15, 45), ("mlp",))
    yield from boolean("held_out", PAIR, new(15, 20), TWO, held_out=True)
    for rate in (0.002, 0.004):
        yield from boolean(f"adamw_rate:{rate}", ("adamw",), new(15, 30), TWO, adamw_rate=rate)
    for rate in (0.01, 0.04):
        yield from boolean(f"muon_rate:{rate}", ("muon",), new(15, 15), TWO, matrix_rate=rate)
    for rate in (0.0003, 0.003):
        yield from boolean(f"group_rate:{rate}", ("muon",), new(15, 20), TWO, adamw_rate=rate)
    yield from boolean("layers4", PAIR, new(15, 15), MAIN, layers=4)
    yield from boolean("bits24", ("adamw",), new(8, 15), TWO, length=24, width=256)
    yield from boolean("bits24", PAIR, [*range(15, 23), *new(8, 15)], ("mlp",), length=24, width=256)
    yield from boolean("degree5", ("adamw",), new(15, 30), MAIN, target="fifth")
    yield from boolean("degree5", ("muon",), new(15, 30), ("mlp",), target="fifth")
    yield from boolean("combinations", PAIR, new(15, 15), others)
    yield from boolean("combinations", ("adamw",), new(15, 15), ("+".join(blocks),))
    yield from boolean("layers1", PAIR, new(15, 20), layers=1, steps=16000)


RUNS = list(_runs())
assert len({r.name for r in RUNS}) == len(RUNS) and {r.set for r in RUNS} == set(SETS)
