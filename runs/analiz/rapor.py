"""UMAY günlüklerini ve ölçümlerini çevrimdışı bir HTML raporuna dönüştür."""
import csv
import math
from html import escape

ALAN = {
    "train_loss": ("Eğitim", "#aa4c18"),
    "combined": ("Karma", "#173566"),
    "old_wiki": ("Eski Vikipedi", "#7052ab"),
    "new_wiki": ("Yeni Vikipedi", "#136c91"),
    "chat": ("Sohbet", "#00806a"),
    "grad_norm": ("Gradyan normu", "#ac356a"),
}
COLAB = ["step", "old_wiki", "new_wiki", "chat", "combined"]


def oku(yol):
    with yol.open(encoding="utf-8-sig", newline="") as f:
        satirlar = [r for r in csv.reader(f) if any(k.strip() for k in r)]
    if not satirlar:
        raise ValueError(f"{yol.name} boş.")
    alanlar = satirlar.pop(0) if satirlar[0][0].strip() == "step" else COLAB
    if set(alanlar) not in (set(COLAB), {"step", *ALAN}) or len(set(alanlar)) != len(alanlar):
        raise ValueError(f"{yol.name} sütunları tanınmadı.")
    sonuc = {}
    for i, row in enumerate(satirlar, 1):
        try:
            d = dict(zip(alanlar, row, strict=True))
            adim = int(d.pop("step"))
            if adim < 0 or (sonuc and adim < next(reversed(sonuc))):
                raise ValueError
            satir = sonuc.setdefault(adim, {"step": adim})
            for k, v in d.items():
                if not v.strip() and k in ("train_loss", "grad_norm"):
                    continue  # Yeniden başlatma satırı önceki ölçümü silmesin.
                sayi = float(v)
                if not math.isfinite(sayi) or sayi < 0:
                    raise ValueError
                satir[k] = sayi
        except ValueError as e:
            raise ValueError(f"{yol.name} veri satırı {i} geçersiz veya adım geriye gidiyor.") from e
    if not sonuc:
        raise ValueError(f"{yol.name} ölçüm içermiyor.")
    return list(sonuc.values())


def say(x):
    return f"{x:.4f}".replace(".", ",")


def yuzde(x):
    return "ölçülemedi" if x is None else f"%{100*x:.2f}".replace(".", ",")


def grafik(veri, anahtarlar, baslik):
    alanlar = [k for k in anahtarlar if any(k in r for r in veri)]
    if not alanlar:
        return ""
    deger = [r[k] for r in veri for k in alanlar if k in r]
    ilk, son = veri[0]["step"], veri[-1]["step"]
    pay = max((max(deger)-min(deger)) * 0.10, 0.001)
    alt, ust = max(0, min(deger)-pay), max(deger)+pay
    x = lambda s: 462 if ilk == son else 84 + 756*(s-ilk)/(son-ilk)
    y = lambda v: 222 - 198*(v-alt)/(ust-alt)
    a = [f'<h3>{baslik}</h3>', '<svg viewBox="0 0 900 270" role="img" '
         f'aria-label="{baslik}, yatay eksen adım">']
    for i in range(5):
        v = alt + i*(ust-alt)/4
        a.append(f'<path stroke="#dae3ea" d="M84 {y(v)}h756"/>'
                 f'<text x="75" y="{y(v)+5}" text-anchor="end">{say(v)}</text>')
    for i in sorted({round(i*(len(veri)-1)/5) for i in range(6)}):
        s = veri[i]["step"]
        a.append(f'<text x="{x(s)}" y="248" text-anchor="middle">{s}</text>')
    a.append('<text x="888" y="266" text-anchor="end">Adım</text>')
    for k in alanlar:
        isim, renk = ALAN[k]
        komut, cizgi, noktalar = "M", [], []
        for r in veri:
            if k not in r:
                komut = "M"
                continue
            s, v = r["step"], r[k]
            cizgi.append(f"{komut}{x(s):.2f} {y(v):.2f}")
            komut = "L"
            noktalar.append(f'<circle cx="{x(s)}" cy="{y(v)}" r="{3.6 if len(veri)<100 else 1.6}">'
                            f'<title>{isim} · {s} adım · {say(v)}</title></circle>')
        a.append(f'<path fill="none" stroke="{renk}" stroke-width="2.5" d="{" ".join(cizgi)}"/>'
                 f'<g fill="{renk}">{"".join(noktalar)}</g>')
    a.append("</svg>")
    for k in alanlar:
        isim, renk = ALAN[k]
        a.append(f'<strong style="color:{renk}">● {isim}　</strong>')
    return "".join(a)


def tablo(baslik, satirlar):
    head = "".join(f"<th>{escape(k)}</th>" for k in baslik)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in r) + "</tr>"
                   for r in satirlar)
    return f'<div><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def gecmis_raporu(isim, veri):
    iyi = min(veri, key=lambda r: r["combined"])
    return "".join([
        f"<section><h2>Eğitim geçmişi · {escape(isim)}</h2>",
        f"<p>{len(veri)} ayrı adım. En düşük karma kayıp {iyi['step']}. adımda {say(iyi['combined'])}.</p>",
        "<p>Tek ölçüm eğilim göstermez.</p>" if len(veri) == 1 else "",
        grafik(veri, ["train_loss", "combined"], "Eğitim ve karma doğrulama kaybı"),
        "<p>Eğitim kaybı ölçüm aralığının ortalamasıdır. Karma doğrulama farklı bir veri karışımı kullanır. "
        "Bu iki çizgi arasındaki fark tek başına ezberleme göstergesi değildir.</p>"
        if any("train_loss" in r for r in veri) else "<p>Bu günlükte eğitim kaybı yok.</p>",
        grafik(veri, ["old_wiki", "new_wiki", "chat"], "Alanlara göre doğrulama kaybı"),
        grafik(veri, ["grad_norm"], "Son güncellemede kırpma öncesi gradyan normu"),
        "</section>"])


def ayrinti(r, ayar):
    s, dil = r["sohbet"], r["dil"]
    a = [f'<section><h2>{escape(r["dosya"])} · {r["adim"]}. adım</h2>',
         '<h3>Aynı alandan alınan örneklerde kayıp</h3>']
    en = max(max(c) for c in r["kayip"].values()) or 1
    for ad, c in r["kayip"].items():
        a.append(f"<h4>{escape(ad)}</h4>")
        for etiket, v, renk in zip(["Eğitim", "Doğrulama"], c, ["#aa4c18", "#126779"]):
            a.append(f'<div class="bar">{etiket}<b style="width:{100*v/en:.2f}%;background:{renk}"></b>'
                     f'<strong>{say(v)}</strong></div>')
    a.append("<p>Her bölümde aynı yöntemle 5 × 16 × 256 tahmin. Çubuklar sıfırdan başlar. "
             "Buradaki eğitim ölçümü, günlükteki güncelleme ortalamasından farklıdır.</p>")
    a.append(f'<h3>Birebir devam · {ayar["bas"]} token başlangıç, {ayar["devam"]} token hedef</h3>')
    a.append(tablo(["Alan", "Bölüm", "Tam eşleşme", "Oran", "İlk 4 doğru", "Ort. uzunluk", "En uzun"],
                   ([ad, tip, f'{m["tam"]}/{m["n"]}', yuzde(m["tam"]/m["n"]), m["dort"],
                     say(m["ortalama"]), m["en_uzun"]]
                    for ad, gruplar in r["ezber"].items() for tip, m in gruplar.items())))
    elenen = sum(g["kontrol"]["elenen"] for g in r["ezber"].values())
    a.append(f"<p>Her adımda en olası token seçilir. İlk hatada eşleşme biter. "
             f"Eğitimde bulunan {elenen} kontrol devamı elendi. Eğitim bölümünde bulunmak, "
             "ilgili kaydın bu örneği gördüğünü garanti etmez. Sıfır eşleşme ezberlemeyi dışlamaz.</p>")
    a.append(f'<h3>Yanıt içi tekrar · {yuzde(s["oran4"])}</h3><p>'
             f'{s["toplam4"]} dört kelimelik dizinin {s["tekrar4"]} tanesi aynı yanıtta yeniden geçti. '
             f'{s["yeterli"]}/{len(s["ornekler"])} yanıt en az dört kelime içerdi. '
             f'BPE düzeyinde {s["bpe4"]}/{s["bpe_n"]} dört tokenlık dizi tekrarlandı '
             f'({yuzde(s["bpe_oran"])}). Düşük tekrar tek başına akıcılık göstermez.</p>')
    a.append(f'<details><summary>Dil bilgisi · iki yönü de doğru {dil["cift"]}/{len(dil["satirlar"])//2} çift</summary>'
             '<p>Pozitif fark, modelin beklenen devamı daha olası bulduğunu gösterir. '
             'Aynı iki seçenek ters bağlamlarda sınanır. Eşitlik başarı sayılmaz.</p>')
    a.append(tablo(["Kural", "Başlangıç", "Beklenen", "Diğer", "Log olasılık farkı"],
                   ([t["tur"], t["bas"], t["dogru"], t["yanlis"], say(t["fark"])]
                    for t in dil["satirlar"])))
    a.append("</details><h3>Serbest yanıtlar</h3><p>Biçim testi okunabilir bir sözcük, bozuk karakter "
             "içermeyen bir yanıt ve doğal bir tur sonu arar. Bağlamda beklenen anahtar sözcük bulunmalı, "
             "diğer seçenek geçmemeli. Anlamı ve doğallığı örneklerden ayrıca incele.</p>")
    for i, t in enumerate(s["ornekler"], 1):
        bilgi = "uygun" if t["bicim"] else "eksik"
        ek = ""
        if t["beklenen"]:
            ek = f' · Beklenen {escape(t["beklenen"])} · {"bulundu" if t["isabet"] else "kaçırdı"}'
        a.append(f'<details><summary>{i} · {escape(t["soru"].splitlines()[-1])}</summary>'
                 f'<p class="metin">Kullanıcı: {escape(t["soru"])}</p>'
                 f'<blockquote>{escape(t["cevap"]) or "∅"}</blockquote>'
                 f'<small>Biçim {bilgi} · Bitiş {escape(t["bitis"])} · {t["kelime"]} kelime · '
                 f'Kelime tekrarı {t["tekrar4"]}/{t["toplam4"]} · BPE tekrarı '
                 f'{t["bpe4"]}/{t["bpe_n"]}{ek}</small></details>')
    a.append("</section>")
    return "".join(a)


STIL = """
*{box-sizing:border-box}
body{margin:0;background:#f1f5f7;color:#162f42;font:16px/1.55 system-ui,sans-serif}
main{max-width:1040px;margin:0 auto;padding:22px 16px 70px}
section,header{border-radius:16px;padding:clamp(16px,3vw,32px);background:white;margin:20px 0}
header{color:white;background:#13354b;border-top:5px solid #4bd6bb}
header p{color:#dce7ed;margin:4px 0}h1,h2{margin:0 0 12px;line-height:1.25}
h3{margin:26px 0 8px;color:#126779}h4{margin:14px 0 4px}
p,small{color:#425c6b}div{overflow:auto}table{border-collapse:collapse;width:100%}
td,th{padding:10px 9px;text-align:right;border-bottom:1px solid #dee7ea;white-space:nowrap}
th{background:#edf5f5;font-size:14px}td:first-child,th:first-child{text-align:left}
svg{width:100%;font:15px system-ui;fill:#35566a}
.bar{display:grid;grid-template-columns:98px 1fr 65px;align-items:center;gap:8px;font-size:14px}
.bar b{height:12px;border-radius:0 4px 4px 0}.bar strong{text-align:right}
details{border-top:1px solid #d9e4e9;padding:12px 0}summary{cursor:pointer;font-weight:600}
blockquote,.metin{white-space:pre-wrap;overflow-wrap:anywhere}
blockquote{margin:10px 0;padding:16px;background:#f0f6f8;border-left:3px solid #126779}
@media print{body{background:white}section{break-inside:avoid}header, .bar b{print-color-adjust:exact}}
"""


def yaz(veri):
    ayar, kayitlar = veri["ayar"], veri["kayitlar"]
    a = ['<!doctype html><html lang="tr"><meta charset="utf-8">'
         '<meta name="viewport" content="width=device-width, initial-scale=1">'
         f'<title>UMAY · Deney raporu</title><style>{STIL}</style>'
         '<main><header><h1>UMAY · Deney raporu</h1>'
         '<p>Karma kayıp = %60 yeni Vikipedi + %40 sohbet doğrulama kaybı</p>']
    if kayitlar:
        a.append(f'<p>{ayar["cihaz"].upper()} · PyTorch {escape(ayar["torch"])} · '
                 f'Tohum {ayar["tohum"]} · En olası {ayar["top_k"]} token · '
                 f'Sıcaklık {str(ayar["sicaklik"]).replace(".", ",")} · '
                 f'En fazla {ayar["uzunluk"]} token</p>')
    a.append("</header>")
    if kayitlar:
        ozet = []
        for r in kayitlar:
            s, d = r["sohbet"], r["dil"]
            ozet.append([r["dosya"], r["adim"], say(r["karma"]), f'{s["bicim"]}/{len(s["ornekler"])}',
                         f'{d["dogru"]}/{len(d["satirlar"])}', f'{s["baglam"]}/{s["baglam_n"]}',
                         yuzde(s["oran4"]), yuzde(s["bpe_oran"])])
        a.append('<section><h2>Kayıt sonuçları</h2>')
        a.append(tablo(["Kayıt", "Adım", "Karma", "Biçim", "Dil bilgisi", "Bağlam", "Kelime 4’lü", "BPE 4’lü"], ozet))
        if not veri["gecmis"]:
            a.append("<p>Eğitim günlüğü bulunmadı. Zaman içindeki değişim henüz ölçülemiyor.</p>")
        a.append("</section>")
    for isim, seri in veri["gecmis"].items():
        a.append(gecmis_raporu(isim, seri))
    for r in kayitlar:
        a.append(ayrinti(r, ayar))
    return "".join(a) + "</main></html>"

