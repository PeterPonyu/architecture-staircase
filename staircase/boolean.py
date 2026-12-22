"""Boolean task: the input is a sequence of signs, the target a weighted sum of products of disjoint groups of signs."""

import torch
import torch.nn.functional as F

# degree -> weight of its term
TARGETS = {
    "main": {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0},
    "fifth": {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0},
    "gapped": {1: 1.0, 3: 1.0, 4: 1.0},
    "decaying": {k: 2.0**-k for k in (1, 2, 3, 4)},
    "growing": {k: 2.0**k for k in (1, 2, 3, 4)},
    "single": {3: 1.0},
}
EVALUATION = 8192  # inputs per evaluation


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float(torch.dot(a, b) / d) if d > 1e-12 else 0.0


def term(signs, positions):
    """Product of the signs at the given positions, for every input."""
    out = torch.ones(len(signs), device=signs.device)
    for i in positions:
        out = out * signs[:, i]
    return out


def output(model, tokens):
    """The network output f(x): the logit of +1 minus the logit of -1 at the last position."""
    logits = model(tokens)[:, -1]
    return logits[:, 1] - logits[:, 0]


class Boolean:
    vocabulary = 3  # tokens 0 and 1 stand for -1 and +1, token 2 marks the end of the input

    def __init__(self, run, device):
        self.bits, self.batch, self.seed, self.device = run.length, run.batch, run.seed, device
        self.length = run.length + 1
        self.weights = TARGETS[run.target]
        # the seed assigns a group of positions to every term
        order = torch.randperm(self.bits, generator=torch.Generator().manual_seed(self.seed)).tolist()
        self.positions = {}
        for k in self.weights:
            self.positions[k], order = sorted(order[:k]), order[k:]
        self.reserved = self.unseen = None
        if run.held_out:
            g = torch.Generator().manual_seed(77_000 + self.seed)
            codes = torch.randperm(2**self.bits, generator=g)[:EVALUATION]
            self.unseen = self.examples((codes[:, None] >> torch.arange(self.bits)) & 1)
            self.reserved = torch.zeros(2**self.bits, dtype=torch.bool)
            self.reserved[codes] = True
        self.evaluation = self.examples(self.draw(EVALUATION, 10_000 + self.seed)[0])

    def draw(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        return torch.randint(0, 2, (n, self.bits), generator=g), g

    def examples(self, bits):
        """(tokens, signs, target) of the inputs given as bits."""
        signs = (2 * bits - 1).float().to(self.device)
        y = torch.zeros(len(bits), device=self.device)
        for k, w in self.weights.items():
            y = y + w * term(signs, self.positions[k])
        end = torch.full((len(bits), 1), 2)
        return torch.cat([bits, end], dim=1).to(self.device), signs, y

    def loss(self, model, step):
        """Mean squared error on new inputs. Reserved inputs are replaced by further draws."""
        bits, g = self.draw(self.batch, step * 100_003 + self.seed)
        if self.reserved is not None:
            place = 1 << torch.arange(self.bits)
            while (taken := self.reserved[(bits * place).sum(1)]).any():
                bits[taken] = torch.randint(0, 2, (int(taken.sum()), self.bits), generator=g)
        tokens, _, y = self.examples(bits)
        return F.mse_loss(output(model, tokens), y)

    def scores(self, f, signs, y):
        return {
            "mse": F.mse_loss(f, y).item(),
            "fit": pearson(f, y),
            "correlation": {k: pearson(f, term(signs, s)) for k, s in self.positions.items()},
        }

    @torch.no_grad()
    def evaluate(self, model):
        tokens, signs, y = self.evaluation
        out = self.scores(output(model, tokens), signs, y)
        if self.unseen:
            tokens, signs, y = self.unseen
            out["unseen"] = self.scores(output(model, tokens), signs, y)
        return out
