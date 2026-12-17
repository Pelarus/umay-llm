"""Kayıttan örnek cevap üret, 4-gram tekrarını ölç ve ornekler.md dosyasına yaz.

Kullanım: python ornek.py kayit/en_iyi.pt [--device cuda]
Örnekleme umay.py generate ile aynı: sıcaklık 0,8, top-k 40.
"""
import argparse
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import MIMARI, T, Umay

ROOT = Path(__file__).resolve().parent
SOHBET = [
    "Merhaba, kendini kısaca tanıtır mısın?",
    "Bugün ders çok zor geçti, senin günün nasıl?",
    "Yeni bir arkadaş edinmek istiyorum. Nereden başlayayım?",
    "Seri bağlı iki direncin eşdeğeri nasıl hesaplanır?",
    "İstanbul hakkında kısa bilgi verir misin?",
    "Türkiye'nin başkenti neresidir?",
    "Sınavlara nasıl daha verimli çalışabilirim?",
    "Bana kısa bir hikâye anlatır mısın?",
]
METIN = [
    "Ankara, Türkiye'nin",
    "Osmanlı İmparatorluğu'nun kuruluşu",
    "Merhaba arkadaşlar, bugünkü videomuzda",
    "Fotosentez, bitkilerin",
]
TOHUMLAR = (17, 18)


def tekrar(ids, n=4):
    """Üretilen kısımda kendini tekrar eden n-gram oranı."""
    g = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return 1 - len(set(g)) / len(g) if g else 0.0


@torch.inference_mode()
def uret(model, tok, metin, cihaz, tohum, uzunluk):
    torch.manual_seed(tohum)
    ids = tok.encode(metin).ids
    bas = len(ids)
    for _ in range(uzunluk):
        with torch.autocast(device_type=cihaz, dtype=torch.float16, enabled=cihaz == "cuda"):
            logits = model(torch.tensor([ids[-T:]], device=cihaz))[0, -1].float()
        d, s = torch.topk(logits, 40)
        yeni = s[torch.multinomial((d / .8).softmax(0), 1)].item()
        if yeni == 0:
            break
        ids.append(yeni)
    cikti = tok.decode(ids[bas:])
    return cikti.split("\nKullanıcı:")[0].strip(), tekrar(ids[bas:])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kayit", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=ROOT / "ornekler.md")
    a = p.parse_args()
    k = torch.load(a.kayit, weights_only=True, map_location="cpu", mmap=True)
    tok = Tokenizer.from_file(str(ROOT / "veri" / "tokenizer.json"))
    if k.get("mimari") != MIMARI or k.get("tok") != tok.to_str():
        raise ValueError("Kayıt bu mimari veya sözlükle uyuşmuyor.")
    model = Umay()
    model.load_state_dict(k["model"])
    model.to(a.device).eval()
    adim = k["adim"]
    del k
    t0 = time.perf_counter()
    satirlar = [f"# UMAY 100M örnekleri · adım {adim:,}".replace(",", "."), "",
                f"Kayıt `{a.kayit.name}` · cihaz {a.device} · sıcaklık 0,8 · top-k 40 · tohumlar {TOHUMLAR}. "
                "Tekrar: üretilen tokenlarda kendini tekrar eden 4-gram oranı.", ""]
    oranlar = {"sohbet": [], "metin": []}
    for tur, liste, uzunluk in (("sohbet", SOHBET, 120), ("metin", METIN, 100)):
        satirlar += [f"## {'Sohbet' if tur == 'sohbet' else 'Düz metin devamı'}", ""]
        for soru in liste:
            girdi = f"Kullanıcı: {soru}\nUMAY:" if tur == "sohbet" else soru
            satirlar.append(f"**{soru}**")
            for tohum in TOHUMLAR:
                cevap, oran = uret(model, tok, girdi, a.device, tohum, uzunluk)
                oranlar[tur].append(oran)
                satirlar.append(f"- ({tohum}, tekrar %{oran*100:.0f}) {cevap}".replace("\n", " ⏎ "))
                print(".", end="", flush=True)
            satirlar.append("")
    ort = {t: sum(v) / len(v) for t, v in oranlar.items()}
    satirlar.append(f"Ortalama 4-gram tekrarı: sohbet %{ort['sohbet']*100:.1f} · metin %{ort['metin']*100:.1f} · "
                    f"süre {time.perf_counter()-t0:.0f} sn")
    a.out.write_text("\n".join(satirlar) + "\n", encoding="utf-8")
    print(f"\n{a.out.name} yazıldı · tekrar sohbet %{ort['sohbet']*100:.1f} · metin %{ort['metin']*100:.1f}")


if __name__ == "__main__":
    main()
