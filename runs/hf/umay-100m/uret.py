"""UMAY 100M ile metin veya sohbet üretimi.

Örnekler:
  python uret.py "Türkiye'nin başkenti neresidir?"
  python uret.py --metin "Bir varmış bir yokmuş,"
Gereken paketler: torch, tokenizers, safetensors
"""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from model import T, Umay

BURA = Path(__file__).resolve().parent


def yukle(cihaz="cpu"):
    model = Umay()
    model.load_state_dict(load_file(BURA / "model.safetensors"))
    return model.to(cihaz).eval(), Tokenizer.from_file(str(BURA / "tokenizer.json"))


@torch.inference_mode()
def uret(model, tok, metin, uzunluk=200, sicaklik=0.8, top_k=40, tohum=None, sohbet=True):
    if tohum is not None:
        torch.manual_seed(tohum)
    cihaz = next(model.parameters()).device
    ids = tok.encode(metin).ids
    bas = len(ids)
    for _ in range(uzunluk):
        logits = model(torch.tensor([ids[-T:]], device=cihaz))[0, -1].float()
        d, s = torch.topk(logits, top_k)
        yeni = s[torch.multinomial((d / sicaklik).softmax(0), 1)].item()
        if yeni == 0:  # belge sonu
            break
        ids.append(yeni)
        if sohbet and "\nKullanıcı:" in tok.decode(ids[-8:]):
            break
    cikti = tok.decode(ids[bas:])
    return cikti.split("\nKullanıcı:")[0].strip() if sohbet else cikti


def main():
    p = argparse.ArgumentParser(description="UMAY 100M ile üretim")
    p.add_argument("soru", nargs="?", default="Merhaba, nasılsın?")
    p.add_argument("--metin", help="Sohbet biçimi yerine düz metni devam ettir")
    p.add_argument("--uzunluk", type=int, default=200)
    p.add_argument("--sicaklik", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--tohum", type=int)
    p.add_argument("--cihaz", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    model, tok = yukle(a.cihaz)
    if a.metin:
        print(a.metin + uret(model, tok, a.metin, a.uzunluk, a.sicaklik, a.top_k, a.tohum, sohbet=False))
    else:
        print("UMAY:", uret(model, tok, f"Kullanıcı: {a.soru}\nUMAY:", a.uzunluk, a.sicaklik, a.top_k, a.tohum))


if __name__ == "__main__":
    main()
