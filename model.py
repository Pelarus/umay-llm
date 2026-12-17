"""UMAY V0.3 ile aynı katman adlarını kullanan nedensel Transformer."""

import torch
from torch import nn
from torch.nn import functional as F

B, T, D, H, L, V = 16, 256, 320, 5, 6, 8192


class Blok(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D)
        self.proj = nn.Linear(D, D)
        self.ff = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.n1(x))
            .view(b, t, 3, H, d // H)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.n2(x))


class Umay(nn.Module):
    def __init__(self):
        super().__init__()
        self.kelime = nn.Embedding(V, D)
        self.konum = nn.Embedding(T, D)
        self.ag = nn.Sequential(*[Blok() for _ in range(L)], nn.LayerNorm(D))
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.normal_(p, std=0.02)

    def forward(self, x):
        z = self.kelime(x) + self.konum(torch.arange(x.size(1), device=x.device))
        return F.linear(self.ag(z), self.kelime.weight)
