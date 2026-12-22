"""Copying task: a segment of different tokens is repeated four times and the network predicts every next token."""

import torch
import torch.nn.functional as F


def step_seed(seed, step):
    return (seed * 1_000_003 + step * 100_003 + 1) & 0x7FFFFFFF


class Copying:
    vocabulary = 64

    def __init__(self, run, device):
        self.length, self.batch, self.seed, self.device = run.length, run.batch, run.seed, device
        self.segment = run.length // 4
        self.evaluation = self.draw(256, step_seed(50_000_000 + self.seed, 0))

    def draw(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        segment = torch.rand(n, self.vocabulary, generator=g).argsort(dim=1)[:, : self.segment]
        return segment[:, torch.arange(self.length) % self.segment].to(self.device)

    def loss(self, model, step):
        x = self.draw(self.batch, step_seed(self.seed, step))
        return F.cross_entropy(model(x)[:, :-1].reshape(-1, self.vocabulary), x[:, 1:].reshape(-1))

    @torch.no_grad()
    def evaluate(self, model):
        """Accuracy of the next token after a repeated token and after the first occurrence of a token."""
        x = self.evaluation
        right = (model(x).argmax(dim=-1)[:, :-1] == x[:, 1:]).float()
        first, repeated = right[:, : self.segment], right[:, self.segment :]
        return {"repeated": float(repeated.sum()) / repeated.numel(), "first": float(first.sum()) / first.numel()}
