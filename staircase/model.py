"""The decoder-only transformer that both tasks use."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Layer(nn.Module):
    """An attention block (qkv, proj) followed by an MLP block (fc1, fc2), each after a layer normalization."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.mask = None  # added to the attention scores instead of the usual causal mask, see weaken
        self.ln1 = nn.LayerNorm(width)
        self.ln2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.fc1 = nn.Linear(width, 4 * width, bias=False)
        self.fc2 = nn.Linear(4 * width, width, bias=False)

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.heads, c // self.heads).unbind(dim=2)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask, is_causal=self.mask is None)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, c))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class Transformer(nn.Module):
    def __init__(self, vocabulary, length, width=128, layers=2, heads=4):
        super().__init__()
        self.tok_emb = nn.Embedding(vocabulary, width)
        self.pos_emb = nn.Embedding(length, width)
        self.blocks = nn.ModuleList(Layer(width, heads) for _ in range(layers))
        self.ln_f = nn.LayerNorm(width)
        self.unembed = nn.Linear(width, vocabulary, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, tokens):
        """Logits at every position."""
        x = self.tok_emb(tokens) + self.pos_emb(torch.arange(tokens.shape[1], device=tokens.device))[None]
        for layer in self.blocks:
            x = layer(x)
        return self.unembed(self.ln_f(x))


def block_matrices(model):
    """Block -> its two weight matrices. a0 is the attention block of layer 0, m1 the MLP block of layer 1."""
    out = {}
    for i, layer in enumerate(model.blocks):
        out[f"a{i}"] = (layer.qkv, layer.proj)
        out[f"m{i}"] = (layer.fc1, layer.fc2)
    return out


def select(blocks, which):
    """The blocks named by "none", "attention", "mlp" or a list such as "a0+m1"."""
    if which in ("attention", "mlp"):
        return [b for b in blocks if b[0] == which[0]]
    return [] if which in ("none", *PARTS) else which.split("+")


PARTS = {"pattern": 0.5, "content": 0.5, "heads3": 0.75}
"""Parts of every attention block that can be frozen, with their share of its weights: queries and keys, values and output matrix, or
the first three heads."""


def weaken(model, position, factor):
    """Multiply all attention weights on one position by a factor before they are normalized."""
    n = model.pos_emb.num_embeddings
    mask = torch.full((n, n), -math.inf).triu(1)
    mask[:, position] += math.log(factor)
    for layer in model.blocks:
        layer.mask = mask.to(model.pos_emb.weight.device)


def freeze(model, which):
    """Exclude the weight matrices of the selected blocks from training."""
    matrices = block_matrices(model)
    for b in select(matrices, which):
        for m in matrices[b]:
            m.weight.requires_grad_(False)
