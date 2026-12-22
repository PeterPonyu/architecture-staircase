"""Weight changes in the copying task along three idealized directions (two-layer networks).

The directions are gradients of three measures of an idealized copying circuit (Musat et al., 2025): attention to the
previous token in layer 0, attention to a matching token in layer 1, and copying of the attended token in layer 1.
"""

import torch


def matrices(model):
    """Query, key, value and output matrices of both attention blocks, and the output matrix of the network."""
    out = {}
    for i, layer in enumerate(model.blocks):
        q, k, v = layer.qkv.weight.chunk(3)
        out.update({f"o{i}": layer.proj.weight, f"k{i}": k, f"q{i}": q, f"v{i}": v})
    out["unembed"] = model.unembed.weight
    return {name: w.detach().clone() for name, w in out.items()}


def idealized(model):
    """The three directions at the current weights, each as {matrix: unit-norm change}."""
    w = matrices(model)
    position, token = model.pos_emb.weight, model.tok_emb.weight
    here, before = position[1:], position[:-1]
    moved = (w["o0"] @ w["v0"]) @ token.T  # tokens after the attention block of layer 0
    previous = {"q0": (w["k0"] @ before.T) @ here, "k0": (w["q0"] @ here.T) @ before}
    match = {"q1": (w["k1"] @ moved) @ token, "k1": (w["q1"] @ token.T) @ moved.T}
    copy = {"v1": (w["unembed"] @ w["o1"]).T @ token, "o1": w["unembed"].T @ (w["v1"] @ token.T).T}
    return [{k: t / torch.sqrt(sum((u * u).sum() for u in d.values())) for k, t in d.items()} for d in (previous, match, copy)]


def share(change, directions):
    """Share of the squared norm of a change that lies in the span of the directions, over the matrices they involve."""
    names = [k for d in directions for k in d]
    x = torch.cat([change[k].reshape(-1) for k in names])
    columns = [torch.cat([d.get(k, torch.zeros_like(change[k])).reshape(-1) for k in names]) for d in directions]
    basis, _ = torch.linalg.qr(torch.stack(columns, dim=1))
    along = basis.T @ x
    return float((along @ along) / (x @ x).clamp_min(1e-24))


def components(trajectory, variance=0.9):
    """Number of principal components that explain the given share of the variance of a trajectory."""
    x = torch.stack(trajectory)
    s = torch.linalg.svdvals(x - x.mean(dim=0, keepdim=True)) ** 2
    return int((torch.cumsum(s / s.sum(), dim=0) < variance).sum()) + 1


class Track:
    """Follows the weights of one network from evaluation to evaluation."""

    def __init__(self, model):
        self.start = self.last = matrices(model)
        self.trajectory = []

    @torch.no_grad()
    def evaluate(self, model):
        now = matrices(model)
        out = {"share": share({k: now[k] - self.last[k] for k in now}, idealized(model))}
        self.trajectory.append(torch.cat([(now[k] - self.start[k]).reshape(-1) for k in now]))
        self.last = now
        return out
