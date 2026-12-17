"""Yalnızca UMAY eğitim belgelerinin sabit örneğinden ByteLevel BPE öğren."""
import hashlib
import json
import mmap
import os

os.environ.setdefault("RAYON_NUM_THREADS", "3")

import numpy as np
from tokenizers import Tokenizer, models, trainers, normalizers, pre_tokenizers, decoders
from metin import BURASI, HAM, sha, json_yaz

V, T = 29584, 1024
SON = "<|son|>"
VERI = BURASI / "veri"
WIKI = ["eski", "wiki0", "wiki1"]
CHAT = [f"chat{i}" for i in range(2, 10)]
EK = [f"ek{i}" for i in range(5)]
YT = ["youtube"]


def dosya(ad, split):
    return HAM / f"{ad}{split}.jsonl"


def satirlar(ad, split):
    with dosya(ad, split).open("rb") as f:
        for line in f:
            yield json.loads(line)


def kimlik(s):
    return hashlib.sha256(" ".join(s.split()).encode()).digest()[:16]


def karistir(ad):
    # Dosyanın tamamını Python nesnelerine açmadan belgeleri karıştır.
    with dosya(ad, "train").open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        son = np.flatnonzero(np.frombuffer(mm, dtype=np.uint8) == 10)
        seed = int(hashlib.sha256(ad.encode()).hexdigest()[:8], 16)
        for i in np.random.default_rng(seed).permutation(len(son)):
            yield json.loads(mm[int(son[i-1])+1 if i else 0:int(son[i])])


def tutulanlar(adlar):
    return {kimlik(s) for ad in adlar for s in satirlar(ad, "val")}


def egit():
    VERI.mkdir(exist_ok=True)
    yol = VERI / "tokenizer.json"
    if yol.exists():
        raise FileExistsError("Sözlük zaten hazır. Yeni deney için ayrı klasör kullan.")
    gorulen = tutulanlar(WIKI + CHAT + YT)
    sayim = {}
    # Eğitimden yaklaşık %60 ansiklopedik, %20 sohbet, %20 konuşma (karakter).
    kotalar = {"eski": 1_000_000, "wiki0": 16_000_000, "wiki1": 13_000_000,
               **{k: 100_000 for k in CHAT[:-1]}, "chat9": 9_300_000, "youtube": 10_000_000}

    def ornek():
        with (HAM / "bpe.hash").open("wb") as hashes:
            for ad, hedef in kotalar.items():
                adet = karakter = 0
                for s in karistir(ad):
                    dig = kimlik(s)
                    if dig in gorulen:
                        continue
                    gorulen.add(dig)
                    hashes.write(dig)
                    karakter += len(s)
                    adet += 1
                    yield s
                    if karakter >= hedef:
                        break
                sayim[ad] = dict(belge=adet, karakter=karakter)
                print(ad, sayim[ad], flush=True)

    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    egitici = trainers.BpeTrainer(vocab_size=V, min_frequency=3, special_tokens=[SON],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    tok.train_from_iterator(ornek(), trainer=egitici)
    if tok.get_vocab_size() != V or tok.token_to_id(SON) != 0:
        raise ValueError("Beklenen sözlük boyutu veya bitiş kimliği sağlanmadı.")
    tmp = yol.with_suffix(".tmp")
    tok.save(str(tmp))
    tmp.replace(yol)
    json_yaz(VERI / "sozluk.json", dict(boyut=V, train=sayim, sha256=sha(yol),
                                         belge_ozetleri=sha(HAM / "bpe.hash")))
    print("Sözlük", V, sha(yol))


if __name__ == "__main__":
    egit()
