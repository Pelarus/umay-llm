"""Sözlüklerin aynı doğrulama metinlerindeki token maliyetini karşılaştır."""
import json
from collections import Counter
from itertools import islice

import torch
from tokenizers import Tokenizer
from metin import BURASI, HAM, KOK, json_yaz
from sozluk import WIKI, CHAT, YT, VERI, satirlar


def main():
    k = torch.load(KOK / "assets/UMAY_01.pt", map_location="cpu", weights_only=True)
    eski = Tokenizer.from_str(k["tok"])
    yeni = Tokenizer.from_file(str(VERI / "tokenizer.json"))
    sayim = {}
    for ad, kaynaklar in {"wiki": WIKI, "sohbet": CHAT, "youtube": YT}.items():
        s = Counter()
        for kaynak in kaynaklar:
            it = satirlar(kaynak, "val")
            while batch := list(islice(it, 64)):
                s["belge"] += len(batch)
                for tok in (eski, yeni):
                    enc = tok.encode_batch_fast(batch)
                    s[str(tok.get_vocab_size())] += sum(len(e) for e in enc)
                    if tok is yeni and tok.decode_batch([e.ids for e in enc]) != batch:
                        raise ValueError("Metin geri dönüş hatası.")
        sayim[ad] = dict(s, azalma=100*(1 - s["29584"]/s["8192"]))
        print(ad, sayim[ad])
    videolar = [json.loads(s) for s in (HAM / "videolar.jsonl").read_bytes().splitlines()]
    if len(videolar) != len({r["id"] for r in videolar}):
        raise ValueError("Video tekrarı")
    json_yaz(BURASI / "sozluk_olcumu.json", sayim)


if __name__ == "__main__":
    main()
