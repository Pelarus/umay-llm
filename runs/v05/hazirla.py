"""V0.5 derlemi. Birim, modelin tahmin ettiği token sayısıdır."""
import argparse
import json
import shutil
import zipfile

from sozluk import (VERI, V, T, SON, WIKI, CHAT, EK, YT, HAM, Tokenizer,
                    kimlik, karistir, satirlar, tutulanlar)
from metin import KOK, EK as EK04, EK_IMZA, sha, json_yaz
import numpy as np


def ozetler(p):
    data = p.read_bytes()
    if len(data) % 16:
        raise ValueError(p)
    return {data[i:i+16] for i in range(0, len(data), 16)}


def akit(tok, belgeler, hedef, dosya, gorulen, hashes):
    """Her metin sonuna kimlik 0 koy. Kota varsa son belge kota sonunda kesilir."""
    buf = []
    adet = 0
    def yaz():
        nonlocal adet
        for kod, (dig, _) in zip(tok.encode_batch_fast([s for _, s in buf]), buf):
            if hedef is not None and adet >= hedef:
                break
            x = np.asarray(kod.ids + [0], dtype="<u2")
            if hedef is not None:
                x = x[:hedef - adet]
            dosya.write(x.tobytes())
            adet += len(x)
            hashes.write(dig)
        buf.clear()

    for s in belgeler:
        dig = kimlik(s)
        if dig in gorulen:
            continue
        gorulen.add(dig)
        buf.append((dig, s))
        if len(buf) >= 128:
            yaz()
            if hedef is not None and adet == hedef:
                break
    if buf:
        yaz()
    if hedef is not None and adet != hedef:
        raise ValueError(f"Yetersiz veri {dosya.name}, {adet} / {hedef}")
    return adet


def konum(split, ad):
    return HAM if split == "train" and ad != "youtube" else VERI


def paket(tok, split, ad, kaynaklar, gorulen, hashes, toplam=None):
    yol = konum(split, ad) / (ad + "_" + split + ".bin")
    temp = yol.with_suffix(".tmp")
    sayim = {}
    with temp.open("wb") as f:
        for isim, hedef in kaynaklar.items():
            if toplam is not None and isim == next(reversed(kaynaklar)):
                hedef = toplam - sum(sayim.values())
                if hedef <= 0:
                    raise ValueError("Kaynak kotası yetersiz.")
            veri = karistir(isim) if split == "train" and isim != "youtube" else satirlar(isim, split)
            sayim[isim] = akit(tok, veri, hedef, f, gorulen, hashes)
            print(split, isim, sayim[isim], flush=True)
        if split == "train" and ad == "youtube":
            # Yalnızca tam blokları al. Son parçada en çok 1023 hedef atılır.
            sayim["youtube"] -= sayim["youtube"] % T
            f.truncate(sayim["youtube"] * 2)
    temp.replace(yol)
    return dict(dosya=yol.name, tokens=sum(sayim.values()), sha256=sha(yol), kaynak=sayim)


def temel(tok):
    val = tutulanlar(WIKI + CHAT + YT)
    if ozetler(HAM / "bpe.hash") & val:
        raise ValueError("Sözlük eğitimine doğrulama sızdı.")
    train = {}
    with (HAM / "temel.hash").open("wb") as h:
        def yaz(ad, k, toplam=None):
            train[ad] = paket(tok, "train", ad, k, val, h, toplam)
        yaz("youtube", {"youtube": None})
        n = train["youtube"]["tokens"]
        print("YouTube tam blok", n // T, flush=True)
        # Eğitim havuzunun %32'si Vikipedi ve DergiPark, %13'ü eski sohbetler.
        eski, bir = n // 16, n * 85 // 100
        yaz("wiki", {"dergi": None, "eski": eski, "wiki0": bir, "wiki1": None}, n * 8 // 5)
        yaz("chat", dict.fromkeys(CHAT), n * 65 // 100)
    json_yaz(HAM / "temel.json", dict(train=train, tok=sha(VERI / "tokenizer.json")))


def bitir(tok):
    if (HAM / "ek04.ok").read_text() != EK_IMZA:
        raise ValueError("Önce V0.4 kaynak denetimini tamamla.")
    ara = json.loads((HAM / "temel.json").read_bytes())
    train = ara["train"]
    tok_sha = sha(VERI / "tokenizer.json")
    if tok_sha != ara["tok"] or any(sha(konum("train", k) / d["dosya"]) != d["sha256"] for k,d in train.items()):
        raise ValueError("Temel aşama değişmiş.")
    val = {}
    n = train["youtube"]["tokens"]
    eski = ozetler(HAM / "temel.hash")
    egitim = eski | ozetler(HAM / "bpe.hash")
    with (HAM / "val.hash").open("wb") as h:
        for ad, isimler in {"eski": ["eski"], "wiki": WIKI[1:], "chat": CHAT,
                            "youtube": YT, "ek_metin": EK[:2], "ek_chat": EK[2:]}.items():
            val[ad] = paket(tok, "val", ad, dict.fromkeys(isimler), egitim, h)
    with (HAM / "ek.hash").open("wb") as h:
        gorulen = eski | ozetler(HAM / "val.hash")
        web = 3*n - train["wiki"]["tokens"]
        train["web"] = paket(tok, "train", "web", {"ek0": n//10, "ek1": web-n//10}, gorulen, h)
        ek_chat = n - train["chat"]["tokens"]
        train["ek_chat"] = paket(tok, "train", "ek_chat", {
            "ek2": n*8//100, "ek3": n//10, "ek4": ek_chat - n*8//100 - n//10}, gorulen, h)
    if (eski | ozetler(HAM / "ek.hash") | ozetler(HAM / "bpe.hash")) & ozetler(HAM / "val.hash"):
        raise ValueError("Bölümler arası ortak belge.")
    if sum(x["tokens"] for x in train.values()) != 5*n:
        raise ValueError("Karışım hatalı.")
    # Metin ve sohbet dosyalarını sırasıyla birleştir, kaynak sayımlarını koru.
    for ad, isimler in {"metin": ("wiki", "web"), "sohbet": ("chat", "ek_chat")}.items():
        yol = VERI / (ad + "_train.bin")
        kaynak = {}
        with yol.with_suffix(".tmp").open("wb") as f:
            for k in isimler:
                d = train.pop(k)
                with (HAM / d["dosya"]).open("rb") as inp:
                    shutil.copyfileobj(inp, f)
                kaynak.update(d["kaynak"])
        yol.with_suffix(".tmp").replace(yol)
        train[ad] = dict(dosya=yol.name, tokens=sum(kaynak.values()), sha256=sha(yol), kaynak=kaynak)
    kaynak = VERI / "atif"
    kaynak.mkdir(exist_ok=True)
    for p in (HAM/"youtube.json", HAM/"videolar.jsonl", HAM/"eski.url.txt", EK04/"meta.json", KOK/"SHA256SUMS"):
        shutil.copyfile(p, kaynak / p.name)
    with zipfile.ZipFile(KOK / "assets/UMAY_Derlem.zip") as z:
        for ad in z.namelist():
            if ad.endswith((".url", ".txt", ".json", "_NOTICE", "_LICENSE")):
                (kaynak / (ad + ".txt" if ad.endswith(".url") else ad)).write_bytes(z.read(ad))
    json_yaz(VERI / "meta.json", dict(surum=5, V=V, T=T, tokenizer=tok_sha, train=train,
                                      val=val, egitim=5*n, dogrulama=sum(x["tokens"] for x in val.values())))
    print("Eğitim", 5*n, "YouTube", n, "oran %20")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("adim", choices=("temel", "bitir"))
    args = p.parse_args()
    tok = Tokenizer.from_file(str(VERI / "tokenizer.json"))
    if tok.get_vocab_size() != V or tok.token_to_id(SON) != 0:
        raise ValueError("Yanlış sözlük")
    (temel if args.adim == "temel" else bitir)(tok)
