"""Sabit Türkçe sorular, serbest üretim ve karşıt örnekler."""
import re
import unicodedata
from collections import Counter

import torch
from model import T

SORULAR = [
    ("Sohbet", "Bugün ders çok zor geçti, senin günün nasıl?"),
    ("Sohbet", "Yeni bir arkadaş edinmek istiyorum. Nereden başlayayım?"),
    ("Sohbet", "Seri bağlı iki direncin eşdeğeri nasıl hesaplanır?"),
    ("Sohbet", "Sabah otobüsü kaçırdım. Biraz moral verir misin?"),
    ("Sohbet", "Yağmurlu bir akşamı iki cümleyle anlatır mısın?"),
    ("Sohbet", "İlk kez mercimek çorbası yapacağım. Neye dikkat edeyim?"),
    ("Sohbet", "Bana hafta sonu için ücretsiz bir etkinlik önerir misin?"),
    ("Sohbet", "Sınava hazırlanırken uykum geliyor. Ne yapabilirim?"),
]

# İki bağlamda aynı seçeneklerin doğru sırası tersine döner.
# Böylece yalnızca en sık görülen seçeneği tercih etmek %50 getirir.
DIL = [
    ("Kişi", "Ben dün eve", "Biz dün eve", " geldim.", " geldik."),
    ("Kişi", "Sen şimdi kitap", "Siz şimdi kitap", " okuyorsun.", " okuyorsunuz."),
    ("İyelik", "Benim kırmızı", "Senin kırmızı", " kalemim.", " kalemin."),
    ("İyelik", "Bizim yeni", "Sizin yeni", " evimiz.", " eviniz."),
    ("Hâl", "Çocuk annesine", "Çocuk annesini", " sarıldı.", " özledi."),
    ("Hâl", "Ece sınavdan", "Ece sınava", " korkuyor.", " hazırlanıyor."),
    ("Soru eki", "Kapı açık", "Hava soğuk", " mı?", " mu?"),
    ("Soru eki", "Bu senin", "Bunu gördün", " mi?", " mü?"),
    ("Zaman", "Dün sabah erkenden", "Yarın sabah erkenden", " kalktım.", " kalkacağım."),
    ("Kişi", "Ben Türkçe", "Biz Türkçe", " biliyorum.", " biliyoruz."),
]

BAGLAM = [
    ("Kedimin adı {}.", "Kedimin adı ne?", "Pamuk", "Boncuk"),
    ("Salı günü {} şehrine gideceğim.", "Hangi şehre gideceğim?", "Ankara", "İzmir"),
    ("Defterimin rengi {}.", "Defterim ne renk?", "mavi", "sarı"),
    ("Çantama {} koydum.", "Çantama ne koydum?", "elma", "armut"),
    ("Yüzme dersim {} günü.", "Dersim hangi gün?", "salı", "cuma"),
    ("Bisikletimi {} bıraktım.", "Bisikletimi nerede bıraktım?", "bahçede", "garajda"),
]


def baglam_sorulari():
    for bildirim, soru, a, b in BAGLAM:
        for dogru, yanlis in ((a, b), (b, a)):
            metin = bildirim.format(dogru) + "\nUMAY: Anladım.\nKullanıcı: " + soru
            yield metin, dogru, yanlis


def kelimeler(metin):
    s = unicodedata.normalize("NFC", metin).translate(str.maketrans("Iİ", "ıi")).lower()
    return re.findall(r"[^\W_]+", s)


def tekrar(dizi, n=4):
    frekans = Counter(zip(*(dizi[i:] for i in range(n))))
    toplam = sum(frekans.values())
    return toplam - len(frekans), toplam


def oran(pay, payda):
    return pay / payda if payda else None


def yanit_ayir(metin):
    rol = re.search(r"(?m)^[ \t]*(Kullanıcı|UMAY)[ \t]*:", metin)
    return (metin[:rol.start()].strip(), rol[1]) if rol else (metin.strip(), None)


def bicim_uygun(yanit, rol, bitti):
    # Kullanıcı sırasına geçmek doğal bir durma noktasıdır.
    return bool(kelimeler(yanit)) and "�" not in yanit and (
        rol == "Kullanıcı" or (rol is None and bitti)
    )


@torch.inference_mode()
def uret(model, tok, cihaz, metin, tohum, sinir):
    g = torch.Generator(device=cihaz).manual_seed(tohum)
    ids = tok.encode("Kullanıcı: " + metin + "\nUMAY:").ids
    uretilen = []
    for _ in range(sinir):
        x = torch.tensor([ids[-T:]], device=cihaz)
        deger, sira = model(x)[0, -1].topk(40)
        i = torch.multinomial((deger / 0.8).softmax(0), 1, generator=g)
        yeni = sira[i].item()
        if yeni == 0:
            return uretilen, True
        uretilen.append(yeni)
        ids.append(yeni)
    return uretilen, False


def sohbet(model, tok, cihaz, tohum, sinir):
    sorular = [(s, None, None) for _, s in SORULAR] + list(baglam_sorulari())
    satirlar = []
    for i, (soru, dogru, yanlis) in enumerate(sorular):
        ids, bitti = uret(model, tok, cihaz, soru, tohum + i, sinir)
        cevap, rol = yanit_ayir(tok.decode(ids))
        bpe4, bpe_n = tekrar(tok.encode(cevap).ids if rol else ids)
        soz = kelimeler(cevap)
        tekrar4, toplam = tekrar(soz)
        isabet = None
        if dogru:
            isabet = kelimeler(dogru)[0] in soz and kelimeler(yanlis)[0] not in soz
        satirlar.append(dict(soru=soru, cevap=cevap, beklenen=dogru, isabet=isabet,
                             bitis=rol or ("son" if bitti else "sınır"),
                             bicim=bicim_uygun(cevap, rol, bitti),
                             tekrar4=tekrar4, toplam4=toplam, kelime=len(soz),
                             bpe4=bpe4, bpe_n=bpe_n))
    pay = sum(s["tekrar4"] for s in satirlar)
    payda = sum(s["toplam4"] for s in satirlar)
    bp = sum(s["bpe4"] for s in satirlar)
    bn = sum(s["bpe_n"] for s in satirlar)
    return dict(ornekler=satirlar, tekrar4=pay, toplam4=payda, oran4=oran(pay, payda),
                bpe4=bp, bpe_n=bn, bpe_oran=oran(bp, bn),
                yeterli=sum(s["toplam4"] > 0 for s in satirlar),
                bicim=sum(s["bicim"] for s in satirlar),
                baglam=sum(s["isabet"] is True for s in satirlar),
                baglam_n=sum(s["isabet"] is not None for s in satirlar))


@torch.inference_mode()
def dil_testi(model, tok, cihaz):
    def puan(bas, devam):
        # Ortak başlangıcı puanlama. Eklenen boşluk devam tokenlarına aittir.
        a, b = tok.encode(bas).ids, tok.encode(devam).ids
        x = torch.tensor([a + b], device=cihaz)
        logp = model(x[:, :-1])[0, len(a)-1:].log_softmax(-1)
        return logp.gather(1, x[0, len(a):, None]).sum().item()

    sonuc = []
    for tur, x, y, a, b in DIL:
        for bas, dogru, yanlis in ((x, a, b), (y, b, a)):
            fark = puan(bas, dogru) - puan(bas, yanlis)
            sonuc.append(dict(tur=tur, bas=bas, dogru=dogru, yanlis=yanlis, fark=fark))
    return dict(satirlar=sonuc, dogru=sum(s["fark"] > 0 for s in sonuc),
                cift=sum(min(x["fark"], y["fark"]) > 0
                         for x, y in zip(sonuc[::2], sonuc[1::2])))
