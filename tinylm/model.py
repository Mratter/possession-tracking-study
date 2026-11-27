import math

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-5)).to(x.dtype) * self.weight


def rotate(x, angles):
    even, odd = x.float()[..., ::2], x.float()[..., 1::2]
    cos, sin = angles.cos(), angles.sin()
    return torch.stack((even*cos - odd*sin, even*sin + odd*cos), dim=-1).flatten(-2).to(x.dtype)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, f = c["width"], c["hidden"]
        self.heads = c["heads"]
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 2*f, bias=False)
        self.down = nn.Linear(f, d, bias=False)
        self.drop = nn.Dropout(c["dropout"])

    def forward(self, x, past, angles, mask, cache):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, d//self.heads).permute(2, 0, 3, 1, 4).unbind()
        if angles is not None:
            q, k = rotate(q, angles), rotate(k, angles)
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
        weights = scores.float().masked_fill(~mask, float("-inf")).softmax(dim=-1)
        attended = (weights.to(v.dtype) @ v).transpose(1, 2).reshape(b, t, d)
        x = x + self.drop(self.out(attended))
        gate, value = self.up(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.drop(self.down(F.silu(gate) * value))
        return x, (k, v) if cache else None, weights


class Transformer(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, h = c["width"], c["heads"]
        if d % h or (d//h) % 2 or c["position"] not in ("rope", "learned"):
            raise ValueError("Invalid attention configuration")
        self.config = c
        self.embed = nn.Embedding(c["vocab"], d)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c["layers"])])
        self.norm = RMSNorm(d)
        self.register_buffer("frequencies", 10000 ** (-torch.arange(0, d//h, 2).float()/(d//h)), persistent=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        self.pos = nn.Embedding(c["context"], d) if c["position"] == "learned" else None
        if self.pos is not None:
            nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, ids, past=None, cache=False, attention=False):
        offset = past[0][0].shape[2] if past else 0
        end = offset + ids.shape[1]
        if end > self.config["context"]:
            raise ValueError("Context limit exceeded")
        positions = torch.arange(offset, end, device=ids.device)
        mask = positions[:, None] >= torch.arange(end, device=ids.device)
        if self.config.get("story_boundaries"):
            # EOS starts the next segment so its next-word target cannot see the previous story.
            boundaries = ids == self.config["vocab"] - 1
            if past:
                boundaries = torch.cat((past[0][2], boundaries), dim=-1)
            segment = boundaries.cumsum(dim=-1)
            mask = mask & (segment[:, None, offset:, None] == segment[:, None, None, :])
        x = self.embed(ids)
        angles = None
        if self.pos is None:
            angles = positions[:, None] * self.frequencies
        else:
            x = x + self.pos(positions)
        new_cache, maps = [], []
        for i, block in enumerate(self.blocks):
            x, kv, weights = block(x, past[i] if past else None, angles, mask, cache)
            if cache:
                new_cache.append((*kv, boundaries) if self.config.get("story_boundaries") else kv)
            if attention:
                maps.append(weights)
        return F.linear(self.norm(x), self.embed.weight), new_cache, maps

