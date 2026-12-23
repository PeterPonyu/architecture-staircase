"""Short tests: python -m pytest tests"""

import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy import stats

from analysis import collect, statistics
from analysis.data import OPTS, Run, Runs
from staircase import ablation, inside, runs, train
from staircase.boolean import Boolean, pearson, term
from staircase.model import Transformer, block_matrices, freeze, weaken
from staircase.optimizers import orthogonalize

BY_NAME = {r.name: r for r in runs.RUNS}
torch.set_num_threads(1)  # faster for such small networks


def small(name, **changes):
    return replace(BY_NAME[name], width=16, batch=64, steps=100, **changes)


@pytest.mark.parametrize("name, correlation", [("main_adamw_s15", 1 / 2), ("degree5_muon_s15", 1 / math.sqrt(5)), ("single_adamw_s0", 1)])
def test_target(name, correlation):
    """The target is the sum of its terms, which use different bits."""
    task = Boolean(BY_NAME[name], "cpu")
    _, signs, y = task.evaluation
    assert torch.equal(y, sum(term(signs, s) for s in task.positions.values()))
    used = [i for s in task.positions.values() for i in s]
    assert len(used) == len(set(used)) == sum(task.positions)
    assert all(abs(pearson(y, term(signs, s)) - correlation) < 0.03 for s in task.positions.values())


def test_held_out_inputs():
    """Inputs that are reserved for the evaluation do not occur in training."""
    task = Boolean(BY_NAME["held_out_muon_s15"], "cpu")
    seen = []
    task.examples = lambda bits: seen.append(bits) or (_ for _ in ()).throw(StopIteration)
    with pytest.raises(StopIteration):
        task.loss(None, 7)
    assert len(seen[0]) == 4096 and not task.reserved[(seen[0] * (1 << torch.arange(16))).sum(1)].any()


@pytest.mark.parametrize("name", ["main_muon_attention_s15", "main_adamw_mlp_s15", "combinations_muon_a0+m1_s15"])
def test_frozen_weights_do_not_change(name):
    run = small(name)
    torch.manual_seed(run.seed)
    model = Transformer(3, 17, run.width, run.layers)
    start = {b: [m.weight.clone() for m in pair] for b, pair in block_matrices(model).items()}
    freeze(model, run.frozen)
    task, steps = Boolean(run, "cpu"), train.optimizers.build(model, run)
    task.loss(model, 0).backward()
    for o in steps:
        o.step()
    frozen = {"attention": {"a0", "a1"}, "mlp": {"m0", "m1"}, "a0+m1": {"a0", "m1"}}[run.frozen]
    for b, pair in block_matrices(model).items():
        assert all(torch.equal(m.weight, w) == (b in frozen) for m, w in zip(pair, start[b]))


def test_optimizer_by_block(monkeypatch):
    """With the usual optimizer or a rate of zero for the attention blocks, a run equals an unfrozen or a frozen one."""
    monkeypatch.setattr("staircase.boolean.EVALUATION", 512)
    logs = lambda run: list(train.train(run, "cpu"))[1:-1]  # noqa: E731
    slow, usual, frozen = small("by_block_muon0.002_muon_s15"), small("main_muon_s15"), small("main_muon_attention_s15")
    assert logs(replace(slow, attention_rate=0.02)) == logs(usual) != logs(slow)
    assert logs(replace(slow, attention_rate=0.0)) == logs(frozen) != logs(usual)
    for name, muon, other in (("adamw_muon", "m", "a"), ("muon_adamw", "a", "m")):
        run = small(f"by_block_{name}_s15")
        model = Transformer(3, 17, run.width, run.layers)
        weights = {b[0]: {id(m.weight) for m in pair} for b, pair in block_matrices(model).items() if b[1] == "0"}
        of = {type(o).__name__: {id(p) for g in o.param_groups for p in g["params"]} for o in train.optimizers.build(model, run)}
        assert weights[muon] <= of["Muon"] and weights[other] <= of["AdamW"] and len(of["Muon"]) == 4 and len(of) == 2


def test_finer_evaluation_does_not_change_a_run(monkeypatch):
    monkeypatch.setattr("staircase.boolean.EVALUATION", 512)
    coarse, fine = (list(train.train(small(name), "cpu"))[1:-1] for name in ("main_muon_s15", "main_fine_muon_s15"))
    assert len(fine) == 21 and [x for x in fine if x["step"] % 50 == 0] == coarse


def test_orthogonalization():
    s = torch.linalg.svdvals(orthogonalize(torch.randn(64, 16, generator=torch.Generator().manual_seed(0))).float())
    assert 0.6 < s.min() and s.max() < 1.3


def test_half_learning_times():
    row = {"run": "x", "seed": 0, "repeat": 0, "target": "main", "trained": 1, "fixed": 0}
    rho = {1: [0, 0.5, 0.5, 0.5, 0.5], 2: [0, 0.1, 0.5, 0.5, 0.5], 3: [0, 0, 0.2, 0.3, 0.5], 4: [0, 0, 0, 0, -0.4]}
    r = Run(row, [0, 50, 100, 200, 400], [0, 0, 0, 0, 1], {k: np.array(v) for k, v in rho.items()})
    assert [r.half(k) for k in (1, 2, 3, 4)] == [50, 100, 200, 400]
    assert (r.status, r.rank_index()) == ("acquired", pytest.approx(1)) and r.si() == pytest.approx(2)


def test_spacing_comes_from_the_finer_evaluations():
    times = [(20, 45, 180, 600), (25, 55, 200, 800), (30, 70, 260, 900)]  # steps at which three runs learn degrees 1 to 4
    row = {"run": "x", "seed": 0, "repeat": 0, "target": "main", "trained": 1, "fixed": 0}

    def runs(interval):
        s = np.arange(0, 4001, interval)
        return {o: [Run(row, s, 0.0 * s, {k: 0.5 * (s >= t) for k, t in enumerate(ts, 1)}) for ts in times] for o in OPTS}

    r, coarse = statistics.order_test(runs(50), runs(5)), statistics.order_test(runs(50), runs(50))
    assert r["spacing"]["muon"]["mean"] == pytest.approx((180 / 45 * 200 / 55 * 260 / 70) ** (1 / 3))
    assert (r["first_evaluation"], r["spacing"]["muon"]["early"], r["in_order"]["muon"][:2]) == (5, 0, [3, 3])
    assert (coarse["first_evaluation"], coarse["spacing"]["muon"]["early"]) == (50, pytest.approx(1 / 3))
    assert r["index_tests"] == coarse["index_tests"]


def test_equivalence():
    x, y = [1.0, 2.0, 3.0, 4.5], [2.0, 4.0, 4.0, 7.0, 9.0]
    r, w = statistics.tost(x, y, 0), stats.ttest_ind(x, y, equal_var=False)
    assert (r["t"], r["df"]) == pytest.approx((w.statistic, w.df)) and r["p"] == pytest.approx(1 - w.pvalue / 2)
    assert statistics.tost(x, y, 20)["p"] < 0.001 < statistics.tost(x, y, 2)["p"]


def test_statistics():
    assert statistics.newcombe(48, 80, 56, 70) == pytest.approx((0.2, 0.0524, 0.3339), abs=1e-4)  # Newcombe (1998), method 10
    assert statistics.wilson(81, 263) == pytest.approx((0.2553, 0.3662), abs=1e-4)
    assert statistics.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    x = [1, 0, 1, 1, 0, 1, 0, 1]
    cell = lambda k: [SimpleNamespace(status="acquired" if v else "failed") for v in x[:k]]  # noqa: E731
    assert statistics.acquired(cell(5)) == (3, 5)
    b, _, _ = statistics.firth([[1, 0], [1, 1]], [2, 8], [10, 10])  # with one binary factor, adds 1/2 to every cell
    assert b == pytest.approx([math.log(2.5 / 8.5), math.log(8.5 / 2.5) - math.log(2.5 / 8.5)], abs=1e-6)


def test_from_training_to_tables(tmp_path, monkeypatch):
    """Two short runs, their ablation and the data tables; a repeated run gives the same log."""
    (tmp_path / "runs").mkdir(), (tmp_path / "ablation").mkdir()
    monkeypatch.setattr("staircase.boolean.EVALUATION", 512)
    logs = {}
    boolean, copying = small("main_muon_s15"), replace(BY_NAME["directions_64_adamw_s0"], width=16, steps=200)
    for run in (boolean, copying):
        lines = list(train.train(run, "cpu", tmp_path / "weights" / run.name))
        again = list(train.train(run, "cpu"))
        assert lines[:-1] == again[:-1]
        logs[run.name] = lines
        (tmp_path / "runs" / f"{run.name}.jsonl").write_text("\n".join(map(json.dumps, lines)))
    task = Boolean(boolean, "cpu")
    model = Transformer(3, 17, 16, 2)
    model.load_state_dict(torch.load(tmp_path / "weights" / boolean.name / "100.pt", weights_only=True))
    rows, last = ablation.ablate(model, task), list(logs[boolean.name][-2]["correlation"].values())
    assert rows[0][2] == pytest.approx(last, abs=1e-6)
    assert len(rows) == 1 + 3 * 6 and all(len(v) == 4 for *_, v in rows)
    collect.main(tmp_path, tmp_path / "data")
    data = Runs(tmp_path / "data")
    assert [r.id for r in data.core["muon"]["none"]] == [boolean.name] and data.subspace[0]["steps"].tolist() == [100, 200]


def test_attention_can_be_trained_in_part(monkeypatch):
    """Holding all attention weights during the whole run equals freezing; otherwise only the chosen weights keep their values."""
    monkeypatch.setattr("staircase.boolean.EVALUATION", 512)
    logs = lambda run: list(train.train(run, "cpu"))[1:-1]  # noqa: E731
    for o in ("adamw", "muon"):
        usual, frozen = small(f"main_{o}_s15"), small(f"main_{o}_attention_s15")
        assert logs(replace(usual, start=101)) == logs(frozen) != logs(usual) == logs(replace(usual, stop=100))
        late, short, back = (logs(replace(usual, **{k: 50})) for k in ("start", "stop", "reset"))
        assert late[:2] == logs(frozen)[:2] and short[:2] == logs(usual)[:2] == back[:2]
        assert late[2] != logs(frozen)[2] and short[2] != logs(usual)[2] != back[2] != short[2]


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
@pytest.mark.parametrize("part", ["pattern", "content"])
def test_frozen_part_of_attention(part, optimizer, monkeypatch):
    seen = []
    monkeypatch.setattr(train, "Transformer", lambda *a, **k: seen.append(Transformer(*a, **k)) or seen[-1])
    run = small(f"main_{optimizer}_s15", frozen=part)
    list(train.train(run, "cpu"))
    torch.manual_seed(run.seed)
    first = Transformer(3, 17, run.width, run.layers)
    for a, b in zip(first.blocks, seen[0].blocks):
        qk = 2 * run.width
        same = [torch.equal(x, y) for x, y in ((a.qkv.weight[:qk], b.qkv.weight[:qk]), (a.qkv.weight[qk:], b.qkv.weight[qk:]), (a.proj.weight, b.proj.weight))]
        assert same == ([True, False, False] if part == "pattern" else [False, True, True])


def test_shares_and_attention(monkeypatch):
    """The attention weights reproduce the output of the block, and the shares of a sum over the bits are known."""
    monkeypatch.setattr("staircase.boolean.EVALUATION", 2048)
    task = Boolean(small("main_muon_s15"), "cpu")
    torch.manual_seed(1)
    model = Transformer(3, 17, 16, 2)
    layer, x = model.blocks[0], torch.randn(3, 17, 16)
    a = inside.attention(layer, x)
    v = layer.qkv(layer.ln1(x))[..., 32:].view(3, 17, 4, 4)
    out = layer.proj(torch.einsum("bht,bthd->bhd", a, v).reshape(3, 16))
    seen = []
    with ablation.hooks([layer.proj], lambda m, _, y: seen.append(y)):
        layer(x)
    assert torch.allclose(out, seen[0][:, -1], atol=1e-6)
    size = torch.arange(1.0, 17)

    class Sum(torch.nn.Module):
        """A network whose state is the sum of the bits, each in its own direction."""

        def __init__(self):
            super().__init__()
            self.blocks = model.blocks

        def forward(self, tokens):
            for j, b in enumerate(self.blocks):
                state = torch.zeros(len(tokens), 17, 16)
                b(state)
                state[:, -1] = (2.0 * tokens[:, :16] - 1) * size**j
                b.ln2(state)

    shares, _ = inside.look(Sum(), task)
    for j, share in enumerate(shares):
        assert share == pytest.approx((size ** (2 * j) / (size ** (2 * j)).sum()).tolist(), rel=0.05)


def test_learning_rate_schedule():
    run = small("main_adamw_s15", schedule="cosine")
    f = [train.rate_factor(replace(run, steps=4000), s) for s in range(4000)]
    assert f[0] == 1 / 200 and max(f) > 0.99 and f[2000] == pytest.approx(0.5) and f[-1] < 1e-6


@pytest.mark.parametrize("optimizer", ["adamw", "muon", "sgdm"])
def test_frozen_heads(optimizer, monkeypatch):
    seen = []
    monkeypatch.setattr(train, "Transformer", lambda *a, **k: seen.append(Transformer(*a, **k)) or seen[-1])
    run = small(f"{'sgdm' if optimizer == 'sgdm' else 'main'}_{optimizer}_s15", frozen="heads3")
    list(train.train(run, "cpu"))
    torch.manual_seed(run.seed)
    first = Transformer(3, 17, run.width, run.layers)
    for a, b in zip(first.blocks, seen[0].blocks):
        n, w = 3 * run.width // a.heads, run.width
        same = (a.qkv.weight == b.qkv.weight).view(3, w, w)
        assert same[:, :n].all() and same[:, n:].float().mean() < 0.01
        same = a.proj.weight == b.proj.weight
        assert same[:, :n].all() and same[:, n:].float().mean() < 0.01


def test_trend():
    """Without a trend z is 0; the statistic of two groups is that of the usual comparison of two proportions."""
    assert statistics.trend([5, 5, 5], [10, 10, 10]) == (0, 1)
    z, p = statistics.trend([3, 9], [20, 20])
    pooled = 12 / 40
    assert z == pytest.approx((9 / 20 - 3 / 20) / np.sqrt(pooled * (1 - pooled) * 2 / 20)) and p == pytest.approx(2 * stats.norm.sf(z))


def test_weaker_attention_to_one_bit():
    """The factor applies to the weights before they are normalized, and a factor of 1 leaves the network as it is."""
    torch.manual_seed(3)
    task, model = Boolean(BY_NAME["main_muon_s15"], "cpu"), Transformer(3, 17, 16, 2)
    tokens, first = task.evaluation[0][:64], model.blocks[0]
    position = task.positions[4][0]
    x = model.tok_emb(tokens) + model.pos_emb.weight[None]
    usual, before = inside.attention(first, x), model(tokens)
    weaken(model, position, 1.0)
    assert torch.allclose(model(tokens), before, atol=1e-6)
    weaken(model, position, 0.1)
    weak = inside.attention(first, x)
    assert torch.allclose(weak[..., position], 0.1 * usual[..., position] / (1 - 0.9 * usual[..., position]))
    assert torch.allclose(weak.sum(-1), torch.ones(64, 4))
    weaken(model, position, 1e-30)
    flipped = tokens.clone()
    flipped[:, position] = 1 - flipped[:, position]
    assert torch.allclose(model(flipped)[:, -1], model(tokens)[:, -1], atol=1e-6)  # the bit is hidden from the output


@pytest.mark.parametrize("optimizer, factor", [("adamw", 1 - 0.001 * 0.5), ("muon", 1 - 0.02 * 0.5)])
def test_weight_decay(optimizer, factor):
    run = small(f"main_{optimizer}_attention_s15", decay=0.5)
    model = Transformer(3, 17, run.width, run.layers)
    freeze(model, run.frozen)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.zeros_like(p)
    for o in train.optimizers.build(model, run):
        o.step()
    now = dict(model.named_parameters())
    assert torch.equal(now["blocks.0.qkv.weight"], before["blocks.0.qkv.weight"])
    assert torch.allclose(now["blocks.0.fc1.weight"], factor * before["blocks.0.fc1.weight"])
    assert torch.allclose(now["tok_emb.weight"], (1 - 0.001 * 0.5) * before["tok_emb.weight"])


def test_initial_scale_of_queries_and_keys(monkeypatch):
    monkeypatch.setattr("staircase.boolean.EVALUATION", 512)
    seen = {}
    monkeypatch.setattr(train.optimizers, "build", lambda model, run: seen.setdefault(run.qk_scale, [p.detach().clone() for p in model.parameters()]) and [])
    for scale in (1.0, 8.0):
        next(iter(train.train(small("main_muon_s15", qk_scale=scale), "cpu")))
        log = train.train(small("main_muon_s15", qk_scale=scale), "cpu")
        next(log), next(log)
    names = [n for n, _ in Transformer(3, 17, 16, 2).named_parameters()]
    for n, a, b in zip(names, seen[1.0], seen[8.0]):
        if n.endswith("qkv.weight"):
            assert torch.equal(b[:32], 8 * a[:32]) and torch.equal(b[32:], a[32:])
        else:
            assert torch.equal(a, b)
