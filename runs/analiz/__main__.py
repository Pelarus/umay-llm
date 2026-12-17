"""UMAY kayıtlarını eğitim yapmadan değerlendir ve çevrimdışı rapor oluştur."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from model import B, T, V, Umay
from umay import ROOT, assets, dogrula, yukle
from .ezber import BAS, DEVAM, ornekler, ezber_testi
from .olcum import sohbet, dil_testi


def kayit_oku(yol, imza):
    k = torch.load(yol, map_location="cpu", weights_only=True)
    kimlik = hashlib.sha256((k["tok"] + "\n".join(k["kaynaklar"])).encode()).hexdigest()
    tok = Tokenizer.from_str(k["tok"])
    if kimlik != imza or tok.get_vocab_size() != V or tok.token_to_id("<|son|>") != 0:
        raise ValueError(f"{yol.name} sözlüğü veya kaynakları uyuşmuyor.")
    model = Umay()
    model.load_state_dict(k["model"])
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Geçersiz ağırlık")
    return model.eval(), tok, k["adim"], k["train"], k["val"]


@torch.inference_mode()
def kayip(model, veri, cihaz):
    # umay.py eval ile aynı beş grup, her alan için aynı RNG başlangıcı.
    g = torch.Generator().manual_seed(7)
    toplam = 0
    for _ in range(5):
        konum = torch.randint(len(veri) - T, (B, 1), generator=g)
        z = veri[konum + torch.arange(T + 1)].to(cihaz, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.float16, enabled=cihaz == "cuda"):
            skor = model(z[:, :-1])
            toplam += F.cross_entropy(skor.flatten(0, 1), z[:, 1:].reshape(-1)).item()
    return toplam / 5


def analiz(args, yollar):
    dogrula()
    with zipfile.ZipFile(assets / "UMAY_Derlem.zip") as z:
        imza = z.read("imza.txt").decode().strip()
        model, tok, adim, eski, val = kayit_oku(yollar[0], imza)
        alanlar = {
            "Eski Vikipedi": (eski, val),
            "Yeni Vikipedi": (yukle(z, "wiki", "train"), yukle(z, "wiki", "val")),
            "Sohbet": (yukle(z, "chat", "train"), yukle(z, "chat", "val")),
        }
        akademik = torch.frombuffer(bytearray(z.read("dergi.bin")), dtype=torch.uint16).int()
    print("Kontrol devamları tüm eğitim bölümlerinde aranıyor.", flush=True)
    secim = ornekler(alanlar, akademik, args.samples, args.seed)
    sonuc = []
    for i, yol in enumerate(yollar):
        if i:
            model, tok, adim, a, b = kayit_oku(yol, imza)
            if not torch.equal(eski, a) or not torch.equal(val, b):
                raise ValueError("Kayıtların eski Vikipedi bölümleri farklı.")
        print(yol.name, adim, "• Kayıplar ölçülüyor.", flush=True)
        model.to(args.device)
        kayiplar = {alan: [kayip(model, x, args.device) for x in veriler]
                    for alan, veriler in alanlar.items()}
        karma = 0.6 * kayiplar["Yeni Vikipedi"][1] + 0.4 * kayiplar["Sohbet"][1]
        print(f"Karma {karma:.4f} • Dil ve devam testleri çalışıyor.", flush=True)
        sonuc.append(dict(dosya=yol.name, adim=adim, kayip=kayiplar, karma=karma,
                          ezber=ezber_testi(model, secim, args.device),
                          dil=dil_testi(model, tok, args.device),
                          sohbet=sohbet(model, tok, args.device, args.seed, args.length)))
    return sonuc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT/"runs"/"v03", help="Kayıt ve CSV klasörü")
    p.add_argument("--checkpoint", type=Path, action="append", help="Karşılaştırmak için yinele")
    p.add_argument("--csv", type=Path, help="metrics.csv veya başlıksız olcum.csv")
    p.add_argument("--graphs-only", action="store_true", help="Yalnızca CSV grafikleri")
    p.add_argument("--report", type=Path, help="runs altında yeni bir çıktı klasörü")
    p.add_argument("--samples", type=int, default=32, help="Alan ve bölüm başına belge sayısı")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--length", type=int, default=72, help="Yanıt başına token sınırı")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    if args.samples < 1 or not 1 <= args.length <= T or not 0 <= args.seed < 2**32:
        p.error("Örnek sayısı pozitif, uzunluk 1–256, tohum 0–4294967295 olmalı.")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("Bu PyTorch ortamında CUDA kullanılamıyor.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    from .rapor import oku, yaz

    csvler = [args.csv] if args.csv else [
        f for f in (args.out/"metrics.csv", args.out/"olcum.csv") if f.is_file()
    ]
    if args.graphs_only and not csvler:
        p.error("Grafik için --csv veya günlük içeren bir --out klasörü gerekli.")
    try:
        gecmis = {f.name: oku(f) for f in csvler}
    except (OSError, ValueError) as hata:
        p.error(str(hata))
    yollar = args.checkpoint or [
        f for f in (args.out/"son.pt", args.out/"en_iyi.pt") if f.is_file()
    ] or [assets/"UMAY_01.pt"]
    if args.graphs_only and args.checkpoint:
        p.error("--graphs-only ile kayıt seçilemez.")
    from datetime import datetime
    hedef = args.report or ROOT/"runs"/"raporlar"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if not hedef.resolve().is_relative_to((ROOT/"runs").resolve()) or hedef.exists():
        p.error("Rapor için runs altında henüz var olmayan bir klasör seç.")
    sonuclar = [] if args.graphs_only else analiz(args, yollar)
    veri = dict(ayar=dict(tohum=args.seed, uzunluk=args.length, cihaz=args.device,
                          torch=str(torch.__version__), bas=BAS, devam=DEVAM,
                          top_k=40, sicaklik=0.8, gruplar=5, kayip_tohumu=7),
                gecmis=gecmis, kayitlar=sonuclar)
    metin = json.dumps(veri, ensure_ascii=False, indent=2, allow_nan=False)
    html = yaz(veri)
    hedef.mkdir(parents=True, exist_ok=False)
    (hedef/"sonuc.json").write_text(metin, encoding="utf8")
    (hedef/"rapor.html").write_text(html, encoding="utf8")
    print(hedef/"rapor.html")


if __name__ == "__main__":
    main()
