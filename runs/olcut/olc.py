"""UMAY ilerleme ölçütleri. Farklı sözlük ve boyuttaki kayıtları aynı testlerle karşılaştırır.

Kullanım (proje kökünden):
    runs/.venv/Scripts/python.exe runs/olcut/olc.py            # kayitlar.json'da ölçülmemiş olanları ölç
    runs/.venv/Scripts/python.exe runs/olcut/olc.py --yeniden  # hepsini baştan ölç

Yeni bir kayıt için kayitlar.json'a satır ekle ve betiği çalıştır. Sonuçlar gecmis.csv ve ILERLEME.md'ye yazılır.
Bütün ölçütler sözlükten bağımsızdır: metin kaybı karakter başına bit, testler tam cümle olasılığıyla seçilir.
"""
import argparse
import csv
import importlib.util
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

KOK = Path(__file__).resolve().parents[2]
BURA = Path(__file__).resolve().parent
KAYNAK = KOK / "runs/v05/metin"
ALANLAR = {"Vikipedi": "wiki1val", "Web": "ek1val", "Sohbet": "chat9val", "YouTube": "youtubeval"}
BELGE, KARAKTER = 40, 3000
TOHUMLAR = (17, 18)
SUTUNLAR = ["ad", "tarih", "parametre", "adim", "egitim_token", "bpc_Vikipedi", "bpc_Web", "bpc_Sohbet",
            "bpc_YouTube", "bpc_ort", "bilgi_dogru", "bilgi_pay", "dilbilgisi", "konu_isabeti",
            "tekrar4", "dongu", "sure_sn"]


def modul(yol, ad):
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def yukle(kayit, surum, cihaz):
    m = modul(KOK / ("model.py" if surum == "v03" else "runs/v05/model.py"), "model_" + surum)
    k = torch.load(KOK / kayit, weights_only=True, map_location="cpu", mmap=True)
    tok = Tokenizer.from_str(k["tok"])
    model = m.Umay()
    model.load_state_dict(k["model"])
    model.to(cihaz).eval()
    if tok.get_vocab_size() != model.kelime.weight.shape[0]:
        raise ValueError("Sözlük ve model uyuşmuyor: " + kayit)
    return model, tok, m.T, k["adim"], sum(p.numel() for p in model.parameters())


def metinler():
    """Sabit test metinleri. İlk çalıştırmada doğrulama bölümlerinden seçilip dondurulur."""
    yol = BURA / "metinler.jsonl"
    if not yol.exists():
        satir = []
        for alan, dosya in ALANLAR.items():
            with (KAYNAK / (dosya + ".jsonl")).open(encoding="utf-8") as f:
                belgeler = [s for s in map(json.loads, f) if len(s) >= 500]
            sec = np.random.default_rng(7).choice(len(belgeler), size=BELGE, replace=False)
            satir += [dict(alan=alan, metin=belgeler[i][:KARAKTER]) for i in sorted(sec)]
        yol.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in satir), encoding="utf-8")
    return [json.loads(s) for s in yol.read_text(encoding="utf-8").splitlines()]


class Olcer:
    def __init__(self, model, tok, T, cihaz):
        self.model, self.tok, self.T, self.cihaz = model, tok, T, cihaz

    @torch.inference_mode()
    def logits(self, ids):
        with torch.autocast(device_type=self.cihaz, dtype=torch.float16, enabled=self.cihaz == "cuda"):
            return self.model(torch.tensor([ids], device=self.cihaz))[0].float()

    def nll(self, metin):
        """Belge sonu (0) ile başlayan metnin toplam negatif log olasılığı (nat). Bağlam T'lik pencerelerle."""
        ids = [0] + self.tok.encode(metin).ids
        top = 0.0
        for s in range(0, len(ids) - 1, self.T):
            parca = ids[s:s + self.T + 1]
            lp = self.logits(parca[:-1]).log_softmax(-1)
            top -= lp[torch.arange(len(parca) - 1), torch.tensor(parca[1:])].sum().item()
        return top

    @torch.inference_mode()
    def uret(self, girdi, tohum, sinir=400):
        torch.manual_seed(tohum)
        ids = self.tok.encode(girdi).ids
        bas = len(ids)
        cikti = ""
        for _ in range(200):
            d, s = torch.topk(self.logits(ids[-self.T:])[-1], 40)
            yeni = s[torch.multinomial((d / .8).softmax(0), 1)].item()
            if yeni == 0:
                break
            ids.append(yeni)
            cikti = self.tok.decode(ids[bas:])
            if len(cikti) >= sinir or "\nKullanıcı:" in cikti:
                break
        return cikti.split("\nKullanıcı:")[0].strip()


def tekrar(metin, n=4):
    k = re.findall(r"\w+", metin.lower())
    g = [tuple(k[i:i + n]) for i in range(len(k) - n + 1)]
    return 1 - len(set(g)) / len(g) if g else 0.0


def olc(kayit, cihaz):
    t0 = time.perf_counter()
    model, tok, T, adim, param = yukle(kayit["yol"], kayit["surum"], cihaz)
    o = Olcer(model, tok, T, cihaz)
    s = json.loads((BURA / "sorular.json").read_text(encoding="utf-8"))
    sonuc = dict(ad=kayit["ad"], tarih=kayit["tarih"], parametre=param, adim=adim, egitim_token=kayit["egitim_token"])
    # 1) Görülmemiş metinde karakter başına bit.
    nat, kar = {}, {}
    for b in metinler():
        nat[b["alan"]] = nat.get(b["alan"], 0) + o.nll(b["metin"])
        kar[b["alan"]] = kar.get(b["alan"], 0) + len(b["metin"])
    for alan in ALANLAR:
        sonuc["bpc_" + alan] = nat[alan] / kar[alan] / math.log(2)
    sonuc["bpc_ort"] = sum(sonuc["bpc_" + a] for a in ALANLAR) / len(ALANLAR)
    # 2) Bilgi: dört seçenekli tamamlama, tam cümle olasılığıyla.
    dogru, pay = 0, 0.0
    for q in s["bilgi"]:
        lp = torch.tensor([-o.nll(q["onek"] + c) for c in [q["dogru"]] + q["yanlis"]])
        dogru += int(lp.argmax() == 0)
        pay += lp.softmax(0)[0].item()
    sonuc["bilgi_dogru"] = dogru / len(s["bilgi"])
    sonuc["bilgi_pay"] = pay / len(s["bilgi"])
    # 3) Dil bilgisi: doğru cümle yanlış eşinden daha olası mı?
    sonuc["dilbilgisi"] = sum(o.nll(a) < o.nll(b) for a, b in s["dilbilgisi"]) / len(s["dilbilgisi"])
    # 4) Sohbet: konu isabeti ve tekrar.
    cevaplar, isabet, tekrarlar = [], 0, []
    for q in s["sohbet"]:
        for tohum in TOHUMLAR:
            c = o.uret(f"Kullanıcı: {q['soru']}\nUMAY:", tohum)
            ok = bool(re.search(q["konu"], c, re.IGNORECASE))
            isabet += ok
            tekrarlar.append(tekrar(c))
            cevaplar.append((q["soru"], tohum, ok, tekrarlar[-1], c))
    n = len(cevaplar)
    sonuc.update(konu_isabeti=isabet / n, tekrar4=sum(tekrarlar) / n,
                 dongu=sum(t > .3 for t in tekrarlar) / n, sure_sn=round(time.perf_counter() - t0))
    yaz_cevaplar(kayit["ad"], cevaplar)
    return sonuc


def dosya_adi(ad):
    ad = ad.translate(str.maketrans("ıİğĞüÜşŞöÖçÇ", "iIgGuUsSoOcC"))
    return re.sub(r"[^0-9A-Za-z]+", "_", ad).strip("_") + ".md"


def yaz_cevaplar(ad, cevaplar):
    d = BURA / "cevaplar"
    d.mkdir(exist_ok=True)
    s = [f"# {ad} · sohbet cevapları", "", "Sıcaklık 0,8 · top-k 40 · en çok 400 karakter. ✓ konu isabeti, tekrar: kelime 4-gram.", ""]
    for soru, tohum, ok, t, c in cevaplar:
        s.append(f"- **{soru}** ({tohum}, {'✓' if ok else '✗'}, tekrar %{t*100:.0f}) {c}".replace("\n", " ⏎ "))
    (d / dosya_adi(ad)).write_text("\n".join(s) + "\n", encoding="utf-8")


def oku():
    yol = BURA / "gecmis.csv"
    if not yol.exists():
        return []
    with yol.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def kaydet(satirlar):
    with (BURA / "gecmis.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUTUNLAR)
        w.writeheader()
        w.writerows(satirlar)


def say(x, ondalik=0):
    return f"{float(x):,.{ondalik}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def rapor(satirlar):
    def yuzde(x):
        return "%" + say(float(x) * 100)
    def bpc(x):
        return say(x, 3)
    sira = [k["ad"] for k in json.loads((BURA / "kayitlar.json").read_text(encoding="utf-8"))]
    satirlar = sorted(satirlar, key=lambda r: sira.index(r["ad"]) if r["ad"] in sira else len(sira))
    olcutler = [
        ("Parametre", lambda r: say(float(r["parametre"]) / 1e6) + "M", ""),
        ("Eğitim adımı", lambda r: say(r["adim"]), ""),
        ("Görülen eğitim tokenı", lambda r: say(float(r["egitim_token"]) / 1e6) + "M", "kendi sözlüğüyle"),
        ("Metin kaybı · Vikipedi", lambda r: bpc(r["bpc_Vikipedi"]), "bit/karakter ↓"),
        ("Metin kaybı · Web", lambda r: bpc(r["bpc_Web"]), "bit/karakter ↓"),
        ("Metin kaybı · Sohbet", lambda r: bpc(r["bpc_Sohbet"]), "bit/karakter ↓"),
        ("Metin kaybı · YouTube", lambda r: bpc(r["bpc_YouTube"]), "bit/karakter ↓"),
        ("**Metin kaybı · ortalama**", lambda r: "**" + bpc(r["bpc_ort"]) + "**", "bit/karakter ↓"),
        ("**Bilgi testi doğru**", lambda r: "**" + yuzde(r["bilgi_dogru"]) + "**", "22 soru, şans %25 ↑"),
        ("Bilgi testi · doğru cevabın payı", lambda r: yuzde(r["bilgi_pay"]), "şans %25 ↑"),
        ("**Dil bilgisi testi**", lambda r: "**" + yuzde(r["dilbilgisi"]) + "**", "20 cümle çifti, şans %50 ↑"),
        ("Sohbet · konu isabeti", lambda r: yuzde(r["konu_isabeti"]), "16 cevap ↑"),
        ("Sohbet · 4-gram tekrar", lambda r: yuzde(r["tekrar4"]), "↓"),
        ("Sohbet · döngüye giren cevap", lambda r: yuzde(r["dongu"]), "tekrar > %30 ↓"),
    ]
    bas = "| Ölçüt | " + " | ".join(r["ad"] for r in satirlar) + " | Not |"
    ayr = "|---|" + "---:|" * len(satirlar) + "---|"
    tablo = [bas, ayr] + [f"| {ad} | " + " | ".join(f(r) for r in satirlar) + f" | {not_} |" for ad, f, not_ in olcutler]
    metin = f"""# UMAY ilerleme ölçütleri

Bu dosya `runs/olcut/olc.py` tarafından üretilir, elle düzenleme. Ham değerler `gecmis.csv`, her modelin sohbet
cevapları `cevaplar/` klasöründe. Yeni kayıt için `kayitlar.json`'a satır ekleyip betiği çalıştır.

{chr(10).join(tablo)}

↓ düşük olan iyi, ↑ yüksek olan iyi. Şans düzeyi rastgele seçimin beklenen sonucudur.

## Ölçütler

- **Metin kaybı (bit/karakter):** Hiçbir modelin eğitimde görmediği sabit metinlerde (alan başına 40 belge, en çok
  3.000 karakter, `metinler.jsonl`) karakter başına ortalama şaşkınlık. Sözlükten bağımsızdır, farklı sözlükleri
  kıyaslamanın doğru yoludur. Metin, modelin kendi bağlam uzunluğunda pencerelere bölünür (10M: 256, 100M: 1.024 token);
  uzun bağlamın getirdiği avantaj da ölçüme dahildir.
- **Bilgi testi:** "Türkiye'nin başkenti …" gibi 22 cümle, dört seçenek. Model tam cümle olasılığı en yüksek seçeneği
  seçer. "Doğru cevabın payı", dört seçenek arasında doğru cevaba verilen ortalama olasılıktır.
- **Dil bilgisi testi:** Biri doğru biri hatalı 20 cümle çifti (zaman, şahıs, ünlü uyumu, hal eki, olumsuzluk).
  Model doğru cümleye daha yüksek olasılık veriyorsa doğru sayılır.
- **Sohbet:** 8 soru × 2 tohum, sıcaklık 0,8, top-k 40, en çok 400 karakter. Konu isabeti, cevapta beklenen anahtar
  kelimenin (ör. başkent sorusunda "Ankara") geçmesidir; kaba bir ölçüttür, cevabın doğruluğunu tam göstermez.
  Tekrar, cevaptaki kelime 4-gramlarının kendini tekrar etme oranıdır.

Testler küçüktür: bilgi testinde bir soru 4,5, dil bilgisinde bir çift 5, sohbette bir cevap 6,25 puan oynatır.
Küçük farkları gürültü say. Test metinleri ve soruları hiçbir eğitim verisine eklenmemelidir.
"""
    (BURA / "ILERLEME.md").write_text(metin, encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--yeniden", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    satirlar = [] if a.yeniden else oku()
    olculen = {r["ad"] for r in satirlar}
    for kayit in json.loads((BURA / "kayitlar.json").read_text(encoding="utf-8")):
        if kayit["ad"] in olculen:
            continue
        r = olc(kayit, a.device)
        satirlar.append(r)
        kaydet(satirlar)
        print(f"{r['ad']}: bpc {r['bpc_ort']:.3f} · bilgi %{r['bilgi_dogru']*100:.0f} · "
              f"dil bilgisi %{r['dilbilgisi']*100:.0f} · konu %{r['konu_isabeti']*100:.0f} · "
              f"tekrar %{r['tekrar4']*100:.0f} · {r['sure_sn']} sn", flush=True)
    rapor(satirlar)
    print("ILERLEME.md güncellendi.")


if __name__ == "__main__":
    main()
