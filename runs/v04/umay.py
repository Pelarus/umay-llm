"""UMAY V0.4 eğitim, değerlendirme ve kayıt aracı.

V0.3 ile aynı model, sözlük, doğrulama ölçümü ve kayıt biçimi. --ek verilmezse V0.3 ile
aynı çalışır. --ek ile ek derlem eklenir ve tüm eğitim blokları tek karışık sırayla
okunur: bir tur, her 256 tokenlık bloğun tam bir kez okunduğu adım sayısıdır.
"""

import argparse, hashlib, json, math, sys, time, zipfile, tempfile, csv
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

ROOT = next(
    p
    for p in Path(__file__).resolve().parents
    if (p / "model.py").is_file() and (p / "assets").is_dir()
)
sys.path.insert(0, str(ROOT))
from model import Umay, B, T, V

assets = ROOT / "assets"


def ek_yukle(klasor):
    """Ek derlemi oku. Dönüş: eğitim akışları, metin ve sohbet doğrulaması, imza."""
    ham = (klasor / "meta.json").read_bytes()
    meta = json.loads(ham)
    akis, dogrulama = [], {"metin": [], "sohbet": []}
    for m in meta["kaynaklar"]:
        for split in ("train", "val"):
            x = np.fromfile(klasor / (m["key"] + split + ".bin"), dtype="<u2")
            if len(x) != m["tokens"][split] or (len(x) and int(x.max()) >= V):
                raise ValueError("Ek derlem bozuk: " + m["key"] + split)
            t = torch.from_numpy(x.astype("int32"))
            if split == "train":
                akis.append((m["key"], t))
            else:
                dogrulama[m["tur"]].append(t)
    dogrulama = {k: torch.cat(v) for k, v in dogrulama.items()}
    return akis, dogrulama, hashlib.sha256(ham).hexdigest()


def dogrula():
    for row in (ROOT / "SHA256SUMS").read_text().splitlines():
        sha, name = row.split()
        with (ROOT / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"Dosya bozuk veya değişmiş: {name}")
        print("SHA-256 OK", name)


def yukle(z, prefix, split, eski=None):
    a = [] if eski is None else [eski]
    for i in range(2) if prefix == "wiki" else range(2, 10):
        key = prefix + str(i)
        m = json.loads(z.read(key + ".json"))
        x = np.frombuffer(z.read(key + split + ".bin"), dtype="<u2")
        if len(x) != m["tokens"][split] or int(x.max()) >= V:
            raise ValueError(key)
        a.append(torch.from_numpy(x.astype("int32")))
    return torch.cat(a)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["check", "smoke", "eval", "generate", "train"])
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "v03")
    p.add_argument("--target", type=int)
    p.add_argument("--ek", type=Path, help="ek_hazirla.py çıktı klasörü")
    p.add_argument(
        "--tur", type=int, help="--ek ile: hedef = V0.4 başlangıcı + tur × bir tur"
    )
    p.add_argument(
        "--batch", type=int, default=B,
        help="--ek ile eğitim dizisi sayısı; öğrenme hızı √(batch/16) ile ölçeklenir. Doğrulama 16 ile kalır.",
    )
    p.add_argument("--prompt", default="Bugün okul nasıl geçti?")
    p.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = p.parse_args()
    torch.manual_seed(17)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cihaz = args.device
    if cihaz == "cuda" and not torch.cuda.is_available():
        p.error("CUDA bulunamadı.")
    klasor = args.out
    src = args.checkpoint or next(
        (
            f
            for f in [klasor / "son.pt", klasor / "en_iyi.pt", assets / "UMAY_01.pt"]
            if f.exists()
        ),
        assets / "UMAY_01.pt",
    )
    if args.action in ("check", "smoke"):
        dogrula()
    if args.action == "smoke":
        tmpdir = tempfile.TemporaryDirectory()
        klasor = Path(tmpdir.name)
    son = klasor / "son.pt"
    eniyi = klasor / "en_iyi.pt"
    if args.batch != B and args.ek is None:
        p.error("--batch yalnızca --ek ile kullanılır.")
    if args.tur is not None and (args.ek is None or args.target is not None):
        p.error("--tur yalnızca --ek ile ve --target olmadan kullanılır.")
    if args.action == "train":
        if args.tur is None and (args.target is None or not 1 <= args.target <= 1_000_000):
            p.error("--target 1 ile 1000000 arasında olmalı.")
        if args.checkpoint and (son.exists() or eniyi.exists()):
            p.error("Açık kayıt seçtiğinde yeni bir --out dizini kullan.")
    print("Açılıyor", src, cihaz)
    kayit = torch.load(src, map_location="cpu", weights_only=True)
    tok = Tokenizer.from_str(kayit["tok"])
    train, val, kaynaklar = kayit["train"], kayit["val"], kayit["kaynaklar"]
    imza = hashlib.sha256((kayit["tok"] + "\n".join(kaynaklar)).encode()).hexdigest()
    ilk = kayit.get("ilk03", kayit["adim"])
    en = kayit.get("en03", float("inf"))
    bekle = kayit.get("bekle03", 0)
    if args.action != "generate":
        with zipfile.ZipFile(assets / "UMAY_Derlem.zip") as z:
            if imza != z.read("imza.txt").decode().strip() or tok.get_vocab_size() != V:
                raise ValueError("Kayıt ve veri sözlüğü uyuşmuyor.")
            wiki = yukle(z, "wiki", "train", train)
            chat = yukle(z, "chat", "train")
            kontrol = yukle(z, "wiki", "val")
            diyalog = yukle(z, "chat", "val")
            akademik = torch.from_numpy(
                np.frombuffer(z.read("dergi.bin"), dtype="<u2").astype("int32")
            )
            atif = json.loads(z.read("atif.json"))
        toplam = len(wiki) + len(chat) + len(akademik)
        print("Eğitim", toplam, "Doğrulama", len(kontrol) + len(diyalog) + len(val))
        if toplam != 302032997 or len(kontrol) + len(diyalog) + len(val) != 3173236:
            raise ValueError("Beklenmeyen veri boyutu")
    ek_akis, ek_val, ek_imza = [], {}, None
    ilk04 = kayit.get("ilk04", kayit["adim"])
    if args.ek and args.action != "generate":
        ek_akis, ek_val, ek_imza = ek_yukle(args.ek)
        if kayit.get("ek04") not in (None, ek_imza):
            raise ValueError("Kayıt farklı bir ek derlemle eğitilmiş. Aynı klasörü kullan.")
        if kayit.get("ek04") and kayit.get("batch04", B) != args.batch:
            p.error(f"Bu kayıt --batch {kayit.get('batch04', B)} ile eğitildi.")
        ekt = sum(len(t) for _, t in ek_akis)
        print("Ek eğitim", ekt, "Ek doğrulama", sum(map(len, ek_val.values())))
    elif kayit.get("ek04") and args.action != "generate":
        p.error("Bu kayıt ek derlemle eğitildi. --ek klasörünü ver.")
    model = Umay().to(cihaz)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.1)
    amp = cihaz == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    adim = 0
    if kayit:
        model.load_state_dict(kayit["model"])
        opt.load_state_dict(kayit["opt"])
        if amp and kayit.get("scaler"):
            scaler.load_state_dict(kayit["scaler"])
        adim = kayit["adim"]
        del kayit
    print(
        f"{sum(p.numel() for p in model.parameters()):,} parametre • {adim} adım tamamlandı"
    )

    @torch.inference_mode()
    def tamamla(metin, uzunluk=64):
        model.eval()
        ids = tok.encode(metin).ids or [0]
        for _ in range(uzunluk):
            skor = model(torch.tensor([ids[-T:]], device=cihaz))[0, -1]
            deger, sira = torch.topk(skor, 40)
            yeni = sira[torch.multinomial((deger / 0.8).softmax(0), 1)].item()
            if yeni == 0:
                break
            ids.append(yeni)
        return tok.decode(ids)

    if args.action == "generate":
        print(
            tamamla("Kullanıcı: " + args.prompt + "\nUMAY:", 72).split("\nKullanıcı:")[
                0
            ]
        )
        return
    if args.action == "check":
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Geçersiz ağırlık")
        print("Kontrol tamamlandı.")
        return
    if ek_akis:
        akislar = [wiki, chat, akademik] + [t for _, t in ek_akis]
        adetler = torch.tensor([(len(t) - 1) // T for t in akislar])
        sinir = torch.cumsum(adetler, 0)
        TUR = int(sinir[-1]) // args.batch
        print(
            f"Bir tur {TUR:,} adım • {int(sinir[-1]):,} blok • V0.4 başlangıcı {ilk04:,}"
        )
        if args.tur is not None:
            args.target = ilk04 + args.tur * TUR
            print("Hedef", args.target)
    if args.action == "train" and not 1 <= args.target <= 1_000_000:
        p.error("Hedef 1 ile 1000000 arasında olmalı.")
    if args.action == "train" and args.target <= adim:
        p.error("Hedef mevcut adımdan büyük olmalı.")
    if args.action != "eval":
        klasor.mkdir(parents=True, exist_ok=True)
    HEDEF = adim + 1 if args.action == "smoke" else args.target
    DURAKLAT = True
    ornek_sayisi = 1 if args.action == "smoke" else 5
    periyot = max(1, round(len(wiki) / (13 * len(akademik))))
    sira = {}

    def bloklar(data, bas, n, kod):
        adet = (len(data) - 1) // T
        if not n:
            return torch.empty((0, T + 1), dtype=torch.int32)
        sec = []
        while n:
            tur, i = divmod(bas, adet)
            if kod not in sira or sira[kod][0] != tur:
                g = torch.Generator().manual_seed(91000 + kod + tur * 10)
                sira[kod] = (tur, torch.randperm(adet, generator=g))
            a = min(n, adet - i)
            sec.append(sira[kod][1][i : i + a])
            bas += a
            n -= a
        return data[torch.cat(sec)[:, None] * T + torch.arange(T + 1)]

    def karisik(adim):
        # Her turda tüm blokların yeni bir permütasyonu; adım j, j. 16'lık dilimi alır.
        tur, i = divmod(adim - ilk04, TUR)
        if sira.get("tur") != tur:
            g = torch.Generator().manual_seed(94000 + tur)
            sira["tur"], sira["sira"] = tur, torch.randperm(int(sinir[-1]), generator=g)
        sec = sira["sira"][i * args.batch : (i + 1) * args.batch]
        kim = torch.searchsorted(sinir, sec, right=True)
        yerel = sec - torch.cat([torch.zeros(1, dtype=sinir.dtype), sinir])[kim]
        return torch.stack(
            [
                akislar[k][j * T : j * T + T + 1]
                for k, j in zip(kim.tolist(), yerel.tolist())
            ]
        )

    def grup(adim):
        if ek_akis:
            return karisik(adim)
        i = adim - ilk
        say = (i + periyot - 1) // periyot
        ek = int(i % periyot == 0)
        return torch.cat(
            [
                bloklar(wiki, 13 * i - say, 13 - ek, 1),
                bloklar(chat, 3 * i, 3, 2),
                bloklar(akademik, say, ek, 3),
            ]
        )

    def kayip(z):
        z = z.to(cihaz, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            return F.cross_entropy(model(z[:, :-1]).flatten(0, 1), z[:, 1:].reshape(-1))

    @torch.no_grad()
    def ornek(data):
        g = torch.Generator().manual_seed(7)
        return (
            sum(
                kayip(
                    data[
                        torch.randint(len(data) - T, (B, 1), generator=g)
                        + torch.arange(T + 1)
                    ]
                ).item()
                for _ in range(ornek_sayisi)
            )
            / ornek_sayisi
        )

    @torch.no_grad()
    def olc():
        model.eval()
        eski, w, c = map(ornek, (val, kontrol, diyalog))
        model.train()
        v = 0.60 * w + 0.40 * c
        if not math.isfinite(v):
            raise RuntimeError("Geçersiz hata")
        # Ek ölçümler bilgi içindir; erken durdurma V0.3 karma ölçüsüyle kalır.
        model.eval()
        ekler = [ornek(ek_val[k]) if len(ek_val.get(k, ())) > T else "" for k in ("metin", "sohbet")] if ek_akis else []
        model.train()
        ekyazi = "".join(
            f" • ek {ad} {x:.4f}" for ad, x in zip(("metin", "sohbet"), ekler) if x != ""
        )
        print(
            f"{adim:,} • eski {eski:.4f} • yeni Vikipedi {w:.4f} • sohbet {c:.4f} • karma {v:.4f}{ekyazi}"
        )
        if args.action != "eval":
            path = klasor / "metrics.csv"
            with path.open("a", newline="") as h:
                writer = csv.writer(h)
                if h.tell() == 0:
                    writer.writerow(
                        [
                            "step",
                            "train_loss",
                            "old_wiki",
                            "new_wiki",
                            "chat",
                            "combined",
                            "grad_norm",
                        ]
                        + (["ek_metin", "ek_sohbet"] if ek_akis else [])
                    )
                writer.writerow(
                    [
                        adim,
                        sum(losses) / len(losses) if losses else "",
                        eski,
                        w,
                        c,
                        v,
                        grad,
                    ]
                    + ekler
                )
            losses.clear()
        return v

    def sakla(p):
        tmp = p.with_suffix(".tmp")
        torch.save(
            dict(
                model=model.state_dict(),
                opt=opt.state_dict(),
                adim=adim,
                scaler=scaler.state_dict(),
                tok=tok.to_str(),
                train=train,
                val=val,
                kaynaklar=kaynaklar,
                akademik=akademik,
                atif=atif,
                ilk03=ilk,
                en03=en,
                bekle03=bekle,
                imza=imza,
                **(dict(ilk04=ilk04, ek04=ek_imza, batch04=args.batch) if ek_akis else {}),
            ),
            tmp,
        )
        tmp.replace(p)

    bas = adim
    losses = []
    grad = ""
    if args.action == "train" and bekle >= 6:
        print("Kayıt erken durdurma eşiğinde. Önce ölçümleri incele.")
        return
    v = olc()
    if args.action == "eval":
        return
    if not eniyi.exists() or en == float("inf"):
        if en == float("inf") or v <= en:
            en = v
            sakla(eniyi)
    if not son.exists():
        sakla(son)
    t0 = time.perf_counter()
    while adim < HEDEF:
        if DURAKLAT and bekle >= 6:
            print("Doğrulama hatası 6 ölçümdür iyileşmedi. En iyi kayıt korundu.")
            break
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = 0.0005 * math.sqrt(args.batch / B) * min(
            1, (adim + 1) / 60, math.sqrt(600 / (adim + 1))
        )
        loss = kayip(grup(adim))
        if not torch.isfinite(loss):
            raise RuntimeError("Kayıt korunuyor. Hücreleri baştan çalıştır.")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        once = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() < once:
            continue
        grad = float(norm)
        losses.append(loss.item())
        adim += 1
        if (adim - bas) % 100 == 0:
            hiz = (adim - bas) / (time.perf_counter() - t0)
            print(
                f"{adim:,} • {hiz:.2f} adım/sn • kalan yaklaşık {(HEDEF-adim)/hiz/3600:.1f} GPU saati"
            )
        if adim % 500 == 0 or adim == HEDEF:
            v = olc()
            if v < en:
                en, bekle = v, 0
                sakla(eniyi)
            else:
                bekle += 1
            sakla(son)
    print("Son adım", adim, "• en düşük doğrulama hatası", en)
    if args.action == "smoke":
        r = torch.load(son, map_location="cpu", weights_only=True)
        assert r["adim"] == bas + 1
        fresh = Umay()
        fresh.load_state_dict(r["model"])
        assert torch.equal(fresh.kelime.weight, model.kelime.weight.detach().cpu())
        print("Geçici eğitim ve yeniden yükleme başarılı.")


if __name__ == "__main__":
    main()
