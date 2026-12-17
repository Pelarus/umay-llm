"""UMAY sözlüklerini büyük dil modellerinin sözlükleriyle aynı Türkçe metinlerde karşılaştırır.

Kullanım (proje kökünden): runs/.venv/Scripts/python.exe runs/olcut/sozluk_kiyas.py
Yabancı sözlükler yalnızca ölçüm içindir, UMAY eğitiminde kullanılmaz. İlk çalıştırmada
yabanci_sozlukler/ klasörüne indirilir. Sonuç SOZLUK_KARSILASTIRMA.md dosyasına yazılır.
"""
import json
import re
import urllib.request
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.implementations import BertWordPieceTokenizer

KOK = Path(__file__).resolve().parents[2]
BURA = Path(__file__).resolve().parent
INDIR = BURA / "yabanci_sozlukler"
WHISPER = Path.home() / (".cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/"
                         "snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf/tokenizer.json")
D = 896  # UMAY 100M gizli boyutu: sözlük tablosu = sözlük × D parametre
# (ad, tür, kaynak, açıklama)
SOZLUKLER = [
    ("UMAY eski", "umay_eski", None, "V0.1–V0.4, Türkçe"),
    ("UMAY yeni", "umay_yeni", None, "V0.5, Türkçe"),
    ("GPT-4 (cl100k)", "hf", "Xenova/gpt-4", "OpenAI, çok dilli"),
    ("GPT-4o (o200k)", "hf", "Xenova/gpt-4o", "OpenAI, çok dilli"),
    ("Llama 3", "hf", "NousResearch/Meta-Llama-3-8B", "Meta, çok dilli"),
    ("Qwen 2.5", "hf", "Qwen/Qwen2.5-7B-Instruct", "Alibaba, çok dilli"),
    ("Gemma 3", "hf", "unsloth/gemma-3-4b-it", "Google, çok dilli"),
    ("Whisper", "yerel", WHISPER, "OpenAI konuşma tanıma, çok dilli"),
    ("Türkçe GPT-2 (Cosmos)", "hf", "ytu-ce-cosmos/turkish-gpt2", "YTÜ, Türkçe"),
    ("BERTurk", "bert", "dbmdz/bert-base-turkish-cased", "Türkçe, WordPiece"),
]
ORNEKLER = ["gidiyorum", "üniversiteye", "arkadaşlarımla", "öğretmenlerimizden", "dirençlerin",
            "fotosentez", "geliyorsunuz", "anlayamadım", "Merhaba arkadaşlar"]


def indir(repo, dosya):
    hedef = INDIR / repo.replace("/", "__") / dosya
    if not hedef.exists():
        hedef.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{repo}/resolve/main/{dosya}"
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "umay-olcum"}), timeout=120) as r:
            hedef.with_suffix(".part").write_bytes(r.read())
        hedef.with_suffix(".part").replace(hedef)
    return hedef


def yukle(tur, kaynak):
    if tur == "umay_eski":
        return Tokenizer.from_str(torch.load(KOK / "runs/v04_b256/son.pt", map_location="cpu",
                                             weights_only=True, mmap=True)["tok"])
    if tur == "umay_yeni":
        return Tokenizer.from_file(str(KOK / "runs/v05/veri/tokenizer.json"))
    if tur == "yerel":
        return Tokenizer.from_file(str(kaynak))
    if tur == "bert":
        return BertWordPieceTokenizer(str(indir(kaynak, "vocab.txt")), lowercase=False,
                                      strip_accents=False, clean_text=True)
    return Tokenizer.from_file(str(indir(kaynak, "tokenizer.json")))


def say(t, s):
    return len(t.encode(s, add_special_tokens=False).ids)


def parcalar(t, s):
    e = t.encode(s, add_special_tokens=False)
    p, son = [], -1
    for a, b in e.offsets:
        if a >= son:  # Bayt düzeyinde bölünen harfler aynı aralığı paylaşır, bir kez yaz.
            p.append(s[a:b].strip() or "␣")
            son = b
    return "·".join(x for x in p if x)


def tr(x, nd=0):
    return f"{x:,.{nd}f}".translate(str.maketrans(",.", ".,"))


def main():
    metin = [json.loads(s) for s in (BURA / "metinler.jsonl").read_text(encoding="utf-8").splitlines()]
    alanlar = list(dict.fromkeys(b["alan"] for b in metin))
    kelimeler = [k for b in metin for k in re.findall(r"\w+", b["metin"])]
    sonuc, hata = [], []
    for ad, tur, kaynak, aciklama in SOZLUKLER:
        try:
            t = yukle(tur, kaynak)
        except Exception as e:  # Erişilemeyen sözlük tabloyu durdurmasın.
            hata.append(f"{ad}: {type(e).__name__} {e}")
            print("atlandı", ad, e, flush=True)
            continue
        r = dict(ad=ad, aciklama=aciklama, boyut=t.get_vocab_size())
        for alan in alanlar:
            bel = [b["metin"] for b in metin if b["alan"] == alan]
            r[alan] = sum(map(len, bel)) / sum(say(t, m) for m in bel)
        tum = [b["metin"] for b in metin]
        r["tum"] = sum(map(len, tum)) / sum(say(t, m) for m in tum)
        adet = [say(t, " " + k) for k in kelimeler]
        r["kelime"] = sum(adet) / len(adet)
        r["tek"] = sum(a == 1 for a in adet) / len(adet)
        r["ornek"] = {k: parcalar(t, " " + k) for k in ORNEKLER}  # Metin içindeki gibi, boşlukla.
        sonuc.append(r)
        print(f"{ad}: {r['tum']:.2f} karakter/token · {r['kelime']:.2f} token/kelime", flush=True)
    yeni = next(r for r in sonuc if r["ad"] == "UMAY yeni")
    sirali = sorted(sonuc, key=lambda r: -r["tum"])
    s = [
        "# UMAY sözlüğü ve büyük dil modelleri",
        "",
        "`runs/olcut/sozluk_kiyas.py` üretir. Aynı Türkçe test metinleri (`metinler.jsonl`, alan başına 40 belge, hiçbir",
        "UMAY sözlüğünün eğitiminde yok). Yabancı sözlükler yalnızca ölçüm için indirildi, UMAY eğitiminde kullanılmaz.",
        "Özel tokenlar (BOS, CLS) sayılmaz. Karakter/token yüksekse Türkçe metin daha az parçayla yazılır.",
        "",
        "## Verimlilik (yüksekten düşüğe)",
        "",
        "| Sözlük | Tür | Boyut | Karakter/token | " + " | ".join(alanlar) +
        " | Token/kelime | Tek parça kelime | UMAY yeni'ye göre token | 100M UMAY'da tablo parametresi |",
        "|---|---|---:|---:|" + "---:|" * len(alanlar) + "---:|---:|---:|---:|",
    ]
    for r in sirali:
        kalin = "**" if r["ad"].startswith("UMAY") else ""
        s.append(f"| {kalin}{r['ad']}{kalin} | {r['aciklama']} | {tr(r['boyut'])} | {kalin}{tr(r['tum'], 2)}{kalin} | "
                 + " | ".join(tr(r[a], 2) for a in alanlar)
                 + f" | {tr(r['kelime'], 2)} | %{tr(r['tek'] * 100)} | %{(yeni['tum'] / r['tum'] - 1) * 100:+.0f}"
                 + f" | {tr(r['boyut'] * D / 1e6)}M |")
    s += ["", "\"UMAY yeni'ye göre token\": aynı metin o sözlükle yüzde kaç fazla (+) ya da az (−) token tutar.",
          f"\"Tablo parametresi\": sözlük × {D} (UMAY 100M gizli boyutu). Tüm UMAY 100M modeli 100M parametredir.", "",
          "## Örnek bölünmeler", "",
          "| Kelime | " + " | ".join(r["ad"] for r in sirali) + " |",
          "|---|" + "---|" * len(sirali)]
    for k in ORNEKLER:
        s.append(f"| {k} | " + " | ".join(r["ornek"][k] for r in sirali) + " |")
    if hata:
        s += ["", "## Ölçülemeyenler", ""] + [f"- {h}" for h in hata]
    yol = BURA / "SOZLUK_KARSILASTIRMA.md"
    # Elle yazılan "## Yorum" bölümü yeniden üretimde korunur.
    eski = yol.read_text(encoding="utf-8") if yol.exists() else ""
    yorum = eski[eski.index("\n## Yorum"):] if "\n## Yorum" in eski else ""
    yol.write_text("\n".join(s) + "\n" + yorum, encoding="utf-8")
    print("SOZLUK_KARSILASTIRMA.md yazıldı.")


if __name__ == "__main__":
    main()
