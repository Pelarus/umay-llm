"""Eski (8.192) ve yeni (29.584) BPE sözlüklerini aynı metinlerle karşılaştırır, SOZLUK.md yazar.

Kullanım (proje kökünden): runs/.venv/Scripts/python.exe runs/olcut/sozluk.py
"""
import json
import re
from pathlib import Path

import torch
from tokenizers import Tokenizer

KOK = Path(__file__).resolve().parents[2]
BURA = Path(__file__).resolve().parent
SOZLUKLER = {
    "Eski · 8.192 (V0.1–V0.4)": lambda: Tokenizer.from_str(
        torch.load(KOK / "runs/v04_b256/son.pt", map_location="cpu", weights_only=True, mmap=True)["tok"]),
    "Yeni · 29.584 (V0.5)": lambda: Tokenizer.from_file(str(KOK / "runs/v05/veri/tokenizer.json")),
}
BAGLAM = {"Eski · 8.192 (V0.1–V0.4)": 256, "Yeni · 29.584 (V0.5)": 1024}
ORNEKLER = ["gidiyorum", "üniversiteye", "kitaplarımızdan", "İstanbul'da", "arkadaşlarımla",
            "öğretmenlerimizden", "dirençlerin", "fotosentez", "Cumhuriyeti", "Merhaba arkadaşlar,",
            "geliyorsunuz", "anlayamadım", "Çekoslovakyalılaştıramadıklarımızdan"]
HARF = re.compile(r"^[a-zçğıöşüâîû]+$")


def tr(x, nd=0):
    """Türkçe sayı: binlik nokta, ondalık virgül."""
    return f"{x:,.{nd}f}".translate(str.maketrans(",.", ".,"))


def parcala(tok, s):
    return [tok.decode([i]) for i in tok.encode(s).ids]


def main():
    metin = [json.loads(s) for s in (BURA / "metinler.jsonl").read_text(encoding="utf-8").splitlines()]
    alanlar = list(dict.fromkeys(b["alan"] for b in metin))
    tok = {ad: f() for ad, f in SOZLUKLER.items()}
    sonuc = {}
    for ad, t in tok.items():
        r = {}
        for alan in alanlar + ["Tümü"]:
            bel = [b["metin"] for b in metin if alan in (b["alan"], "Tümü")]
            ids = sum((len(t.encode(m).ids) for m in bel), 0)
            kar = sum(map(len, bel))
            kel = [k for m in bel for k in re.findall(r"\w+", m)]
            r[alan] = dict(kar_token=kar / ids, token_kelime=sum(len(t.encode(" " + k).ids) for k in kel) / len(kel),
                           tek=sum(len(t.encode(" " + k).ids) == 1 for k in kel) / len(kel))
        v = t.get_vocab()
        cozulmus = [t.decode([i]) for i in v.values()]
        r["sozluk"] = dict(boyut=len(v),
                           kelime=sum(1 for c in cozulmus if c.startswith(" ") and HARF.match(c[1:].lower() or "x")),
                           turkce=sum(1 for c in cozulmus if re.search("[çğıöşüÇĞİÖŞÜ]", c)))
        sonuc[ad] = r
    adlar = list(tok)
    e, y = (sonuc[a]["Tümü"] for a in adlar)
    satir = [
        "# Sözlük karşılaştırması",
        "",
        "`runs/olcut/sozluk.py` üretir. Metinler `metinler.jsonl` (hiçbir sözlüğün eğitiminde yok, alan başına 40 belge).",
        "İki sözlük de ByteLevel BPE, NFC normalizasyonu, tek özel token `<|son|>`; bilinmeyen karakter oluşmaz.",
        "",
        "## Verimlilik",
        "",
        "| Ölçüt | " + " | ".join(adlar) + " | Değişim |",
        "|---|---:|---:|---:|",
    ]
    for alan in alanlar + ["Tümü"]:
        a, b = sonuc[adlar[0]][alan], sonuc[adlar[1]][alan]
        satir.append(f"| Karakter/token · {alan} | {tr(a['kar_token'], 2)} | {tr(b['kar_token'], 2)} | "
                     f"%{(b['kar_token']/a['kar_token']-1)*100:+.0f} |")
    satir += [
        f"| Token/kelime · Tümü | {tr(e['token_kelime'], 2)} | {tr(y['token_kelime'], 2)} | %{(y['token_kelime']/e['token_kelime']-1)*100:+.0f} |",
        f"| Tek tokenlık kelime · Tümü | %{e['tek']*100:.0f} | %{y['tek']*100:.0f} | {(y['tek']-e['tek'])*100:+.0f} puan |",
        f"| Bağlamın kapsadığı metin | {BAGLAM[adlar[0]]} token ≈ {tr(BAGLAM[adlar[0]]*e['kar_token'])} karakter | "
        f"{BAGLAM[adlar[1]]} token ≈ {tr(BAGLAM[adlar[1]]*y['kar_token'])} karakter | "
        f"×{tr(BAGLAM[adlar[1]]*y['kar_token']/(BAGLAM[adlar[0]]*e['kar_token']), 1)} |",
        "",
        "## Sözlük içeriği",
        "",
        "| | " + " | ".join(adlar) + " |",
        "|---|---:|---:|",
        "| Toplam parça | " + " | ".join(tr(sonuc[a]['sozluk']['boyut']) for a in adlar) + " |",
        "| Boşlukla başlayan tam kelime | " + " | ".join(tr(sonuc[a]['sozluk']['kelime']) for a in adlar) + " |",
        "| Türkçe harf içeren parça | " + " | ".join(tr(sonuc[a]['sozluk']['turkce']) for a in adlar) + " |",
        "",
        "## Örnek bölünmeler",
        "",
        "| Kelime | " + " | ".join(adlar) + " |",
        "|---|---|---|",
    ]
    for k in ORNEKLER:
        satir.append(f"| {k} | " + " | ".join("·".join(p.strip() or "␣" for p in parcala(tok[a], " " + k)) for a in adlar) + " |")
    (BURA / "SOZLUK.md").write_text("\n".join(satir) + "\n", encoding="utf-8")
    print("\n".join(satir))


if __name__ == "__main__":
    main()
