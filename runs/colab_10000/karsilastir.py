"""python -m runs.colab_10000.karsilastir ile indirilen kayıtları denetle."""
import argparse
import hashlib
import json
from html import escape
from pathlib import Path

import torch

from model import Umay
from umay import ROOT, assets
from runs.analiz.__main__ import analiz
from runs.analiz.rapor import oku, yaz, say, tablo


def yukle(yol):
    return torch.load(yol, map_location="cpu", weights_only=True)


def rapor(veri):
    once, son, iyi = veri["kayitlar"]
    ayni = veri["ayni_agirliklar"]
    alanlar = []
    for ad in [*once["kayip"], "Karma"]:
        deger = [r["karma"] if ad == "Karma" else r["kayip"][ad][1]
                 for r in (once, son, iyi)]
        fark = 100 * (deger[1] / deger[0] - 1)
        alanlar.append([ad, *map(say, deger), f"%{fark:+.1f}".replace(".", ",")])
    notlar = ("Son ve en iyi kaydın bütün model ağırlıkları birebir aynı. "
              "İki kayıt ayrı ayrı test edildi ve aynı sonuçları verdi." if ayni else
              f'En düşük karma kayıp {iyi["adim"]}. adımda ölçüldü.')
    kars = [
        "<section><h2>1.500 → 10.000 adım</h2>",
        "<p>Colab · Tesla T4 · 8.500 ek güncelleme · 34.816.000 token tahmini</p>",
        tablo(["Doğrulama", "Başlangıç", "Son", "En iyi", "Son kayıttaki değişim"], alanlar),
        f"<p>{notlar}</p>",
        "<p>Tablolar, aynı örneklerle CPU üzerinde yapılan testleri gösterir. "
        "Eğitim grafikleri T4 günlüğünden gelir. Hesaplama hassasiyeti küçük farklar yaratabilir.</p>",
        "<h3>Aynı soruya iki yanıt</h3><p>Soruyu açarak iki çıktıyı karşılaştır. "
        "Yanıtlar modelin ürettiği haliyle gösterilir. Yanlış bilgiler içerebilir.</p>"]
    for i, (a, b) in enumerate(zip(once["sohbet"]["ornekler"], son["sohbet"]["ornekler"], strict=True), 1):
        kars.append(f'<details><summary>{i} · {escape(a["soru"].splitlines()[-1])}</summary>')
        if a["beklenen"]:
            kars.append(f'<p class="metin">{escape(a["soru"])}</p>')
        kars.append('<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(290px,100%),1fr));gap:16px">')
        for baslik, t in (("1.500 adım", a), ("10.000 adım", b)):
            kars.append(f'<div><b>{baslik}</b><blockquote>{escape(t["cevap"]) or "∅"}</blockquote>'
                        f'<small>Tur sonu · {escape(t["bitis"])}</small></div>')
        kars.append("</div></details>")
    kars.append("</section>")
    return yaz(veri).replace("</section>", "</section>" + "".join(kars), 1)


def karsilastir():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    klasor = ROOT / "runs/deney_10000"
    hedef = ROOT / "runs/raporlar/deney-10000"
    referans = Path(__file__).parent / "referans/sonuc.json"
    veri = json.loads(referans.read_text(encoding="utf8"))
    once = veri["kayitlar"][0]
    ayar = veri["ayar"]
    assert ayar["cihaz"] == "cpu" and ayar["torch"] == str(torch.__version__)
    gecmis = oku(klasor / "metrics.csv")
    assert gecmis[0]["step"] == once["adim"] == 1500
    assert gecmis[-1]["step"] == 10000
    en = min(gecmis, key=lambda r: r["combined"])
    for r in gecmis:
        assert abs(r["combined"] - (0.6*r["new_wiki"] + 0.4*r["chat"])) < 1e-6
    veri["gecmis"] = {"metrics.csv": gecmis}
    ilk = yukle(assets / "UMAY_01.pt")
    yollar = [klasor / ad for ad in ("son.pt", "en_iyi.pt")]
    kayitlar = [yukle(yol) for yol in yollar]
    for k, yol, adim in zip(kayitlar, yollar, (10000, en["step"])):
        assert k["adim"] == adim and k["ilk03"] == ilk["adim"]
        assert k["tok"] == ilk["tok"] and k["kaynaklar"] == ilk["kaynaklar"]
        assert all(torch.equal(k[x], ilk[x]) for x in ("train", "val"))
        assert abs(k["en03"] - en["combined"]) < 1e-6
        model = Umay()
        model.load_state_dict(k["model"])
        opt = torch.optim.AdamW(model.parameters())
        opt.load_state_dict(k["opt"])
        assert all(torch.isfinite(x).all() for x in model.parameters())
        assert all(torch.isfinite(t).all() for s in opt.state.values()
                   for t in s.values() if torch.is_tensor(t))
        assert any(not torch.equal(t, ilk["model"][n]) for n,t in k["model"].items())
        with yol.open("rb") as f:
            print(yol.name, adim, hashlib.file_digest(f, "sha256").hexdigest(), flush=True)
    a, b = kayitlar
    ayni = a["adim"] == b["adim"] and all(
        torch.equal(t, b["model"][n]) for n,t in a["model"].items()
    )
    print("Son ve en iyi model birebir aynı mı?", ayni, flush=True)
    del a, b, kayitlar, ilk, model, opt
    args = argparse.Namespace(device="cpu", samples=once["ezber"]["Sohbet"]["kontrol"]["n"],
                              seed=ayar["tohum"], length=ayar["uzunluk"])
    for sonuc in analiz(args, yollar):
        for alan, gruplar in sonuc["ezber"].items():
            for tip, olcum in gruplar.items():
                assert olcum["imza"] == once["ezber"][alan][tip]["imza"]
        assert [s["soru"] for s in sonuc["sohbet"]["ornekler"]] == [
            s["soru"] for s in once["sohbet"]["ornekler"]]
        veri["kayitlar"].append(sonuc)
    if ayni:
        son, iyi = veri["kayitlar"][1:]
        assert {**son, "dosya": iyi["dosya"]} == iyi
    veri["ayni_agirliklar"] = ayni
    html = rapor(veri)
    hedef.mkdir(exist_ok=False, parents=True)
    (hedef / "sonuc.json").write_text(json.dumps(veri, indent=2, ensure_ascii=False,
                                                allow_nan=False), encoding="utf8")
    (hedef / "rapor.html").write_text(html, encoding="utf8")
    print(hedef)


if __name__ == "__main__":
    karsilastir()
