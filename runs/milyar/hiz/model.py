"""UMAY 100M. Giriş ve çıkış için aynı gömme ağırlığı kullanılır."""
import math

import torch
from torch import nn
from torch.nn import functional as F

V, T, D, H, L, FF = 29_584, 1024, 896, 14, 8, 3264
MIMARI = dict(surum="umay05", sozluk=V, baglam=T, boyut=D, baslik=H, katman=L, ff=FF)


class Blok(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1 = nn.LayerNorm(D)
        self.n2 = nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D)
        self.proj = nn.Linear(D, D)
        self.ff = nn.Sequential(nn.Linear(D, FF), nn.GELU(), nn.Linear(FF, D))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, H, d // H).permute(2, 0, 3, 1, 4).unbind()
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.n2(x))


class Umay(nn.Module):
    def __init__(self):
        super().__init__()
        self.kelime = nn.Embedding(V, D)
        self.konum = nn.Embedding(T, D)
        self.ag = nn.Sequential(*[Blok() for _ in range(L)], nn.LayerNorm(D))
        for mod in self.modules():
            if isinstance(mod, (nn.Linear, nn.Embedding)):
                nn.init.normal_(mod.weight, std=0.02)
                if isinstance(mod, nn.Linear):
                    nn.init.zeros_(mod.bias)
        for blok in list(self.ag)[:-1]:
            for katman in (blok.proj, blok.ff[-1]):
                nn.init.normal_(katman.weight, std=0.02 / math.sqrt(2 * L))
        if sum(p.numel() for p in self.parameters()) != 100_000_000:
            raise ValueError("Parametre sayısı değişti.")

    def forward(self, x):
        z = self.kelime(x) + self.konum(torch.arange(x.size(1), device=x.device))
        return F.linear(self.ag(z), self.kelime.weight)
