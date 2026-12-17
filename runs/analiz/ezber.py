"""Belge sınırlarını aşmadan eğitim ve doğrulama devamlarını karşılaştır."""
import hashlib
import random

import numpy as np
import torch

BAS = 24
DEVAM = 16


def pencereler(veri, tohum):
    x = veri.numpy()
    sonlar = np.flatnonzero(x == 0)
    sira = list(range(len(sonlar)))
    rng = random.Random(tohum)
    rng.shuffle(sira)
    for i in sira:
        ilk = int(sonlar[i-1]) + 1 if i else 0
        son = int(sonlar[i]) - BAS - DEVAM
        if son >= ilk:
            j = rng.randint(ilk, son)
            yield x[j:j+BAS+DEVAM]


def paket(x):
    return x.astype("<u2", copy=False).tobytes()


def icerir(veri, dizi):
    # Bayt aramasında yalnızca token sınırına hizalı eşleşmeler geçerli.
    i = veri.find(dizi)
    while i >= 0 and i % 2:
        i = veri.find(dizi, i + 1)
    return i >= 0


def ornekler(alanlar, akademik, adet, tohum):
    havuz = [paket(x.numpy()) for x, _ in alanlar.values()] + [paket(akademik.numpy())]
    secim = {}
    for i, (ad, (egitim, kontrol)) in enumerate(alanlar.items()):
        gruplar = {}
        for j, (tip, veri) in enumerate([("eğitim", egitim), ("kontrol", kontrol)]):
            secilen = []
            gorulen = set()
            elenen = 0
            for x in pencereler(veri, tohum + 2*i + j):
                hedef = paket(x[BAS:])
                if hedef in gorulen:
                    continue
                gorulen.add(hedef)
                if j and any(icerir(d, hedef) for d in havuz):
                    elenen += 1
                    continue
                secilen.append(x)
                if len(secilen) == adet:
                    break
            if len(secilen) != adet:
                raise ValueError(f"{ad} / {tip} için yalnızca {len(secilen)} uygun belge var.")
            gruplar[tip] = (torch.from_numpy(np.stack(secilen)).long(), elenen)
        secim[ad] = gruplar
    return secim


def eslesme(tahmin, hedef):
    # Nedensel modelde ilk yanlış tokena dek argmax, serbest açgözlü
    # üretimle aynıdır. İlk hatadan sonraki isabetler sayılmaz.
    uzunluk = (tahmin == hedef).int().cumprod(1).sum(1)
    return dict(n=len(uzunluk), tam=int((uzunluk == hedef.size(1)).sum()),
                dort=int((uzunluk >= 4).sum()), en_uzun=int(uzunluk.max()),
                ortalama=float(uzunluk.float().mean()))


@torch.inference_mode()
def ezber_testi(model, secim, cihaz):
    rapor = {}
    for ad, gruplar in secim.items():
        rapor[ad] = {}
        for tip, (x, elenen) in gruplar.items():
            tahmin = []
            for grup in x.split(16):
                skor = model(grup[:, :-1].to(cihaz))[:, BAS-1:]
                tahmin.append(skor.argmax(-1).cpu())
            rapor[ad][tip] = dict(**eslesme(torch.cat(tahmin), x[:, BAS:]),
                                 elenen=elenen, imza=hashlib.sha256(paket(x.numpy())).hexdigest())
    return rapor
