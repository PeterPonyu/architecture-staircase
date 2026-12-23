"""AdamW for all weights, or Muon or SGDM for the matrices of the blocks and AdamW for all other weights."""

import torch

from .model import block_matrices


def orthogonalize(g, steps=5):
    """Newton-Schulz iteration that moves the singular values of g towards 1."""
    x = g.bfloat16()
    x = x / (x.norm() + 1e-7)
    tall = g.size(0) > g.size(1)
    if tall:
        x = x.T
    for _ in range(steps):
        a = x @ x.T
        x = 3.4445 * x + (-4.7750 * a + 2.0315 * (a @ a)) @ x
    return x.T if tall else x


class Muon(torch.optim.Optimizer):
    """Muon (Jordan et al., 2024) for matrices: Nesterov momentum, then orthogonalization of the update. Weight decay is separate from the update."""

    def __init__(self, params, lr, momentum=0.95, decay=0.0):
        super().__init__(params, {"lr": lr, "momentum": momentum, "decay": decay})

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g, state = p.grad, self.state[p]
                if "momentum" not in state:
                    state["momentum"] = torch.zeros_like(g)
                m = state["momentum"].mul_(group["momentum"]).add_(g)
                update = orthogonalize(g.add(m, alpha=group["momentum"]))
                scale = max(1.0, g.size(0) / g.size(1)) ** 0.5
                if group["decay"]:
                    p.mul_(1 - group["lr"] * group["decay"])
                p.add_(update.to(p.dtype), alpha=-group["lr"] * scale)


def build(model, run):
    """The optimizers of one run. Frozen weights are left out."""
    attention = {id(m.weight) for block, pair in block_matrices(model).items() if block[0] == "a" for m in pair}
    groups = {}  # (optimizer, learning rate) -> weights
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if run.optimizer == "adamw" or not name.startswith("blocks.") or p.ndim != 2:
            how = "adamw", run.adamw_rate
        else:
            how = run.optimizer, run.matrix_rate
        if run.attention_optimizer and id(p) in attention:
            how = run.attention_optimizer, run.attention_rate
        groups.setdefault(how, []).append(p)
    make = {
        "adamw": lambda weights, rate: torch.optim.AdamW(weights, lr=rate, betas=(0.9, 0.98), weight_decay=run.decay),
        "muon": lambda weights, rate: Muon(weights, rate, decay=run.decay),
        "sgdm": lambda weights, rate: torch.optim.SGD(weights, lr=rate, momentum=0.95, nesterov=True),
    }
    return [make[name](weights, rate) for (name, rate), weights in groups.items()]
