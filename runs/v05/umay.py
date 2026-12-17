"""UMAY V0.5 • 100M parametre, 29.584 BPE, 1.024 bağlam."""
import argparse
import csv
import hashlib
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from model import V, T, MIMARI, Umay

ROOT = Path(__file__).resolve().parent
KARISIM = {"metin": 3, "sohbet": 1, "youtube": 1}
OLCUM = {"wiki": .32, "ek_metin": .28, "chat": .13, "ek_chat": .07, "youtube": .20}
B = 15


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Derlem:
    def __init__(self, yer):
        self.imza = sha(yer / "meta.json")
        m = json.loads((yer / "meta.json").read_bytes())
        tok = yer / "tokenizer.json"
        if (m["surum"], m["V"], m["T"], m["tokenizer"]) != (5, V, T, sha(tok)):
            raise ValueError("Sözlük veya derlem sürümü uyuşmuyor.")
        self.tok = Tokenizer.from_file(str(tok))
        if self.tok.get_vocab_size() != V or self.tok.token_to_id("<|son|>") != 0:
            raise ValueError("Sözlük hatası")
        self.train, self.val, self.siralar = {}, {}, {}
        for split, bolum in (("train", self.train), ("val", self.val)):
            for ad, bilgi in m[split].items():
                p = yer / bilgi["dosya"]
                x = np.memmap(p, mode="r", dtype="<u2")
                if (len(x) != bilgi["tokens"] or len(x) < T or int(x.max()) >= V
                        or sha(p) != bilgi["sha256"]):
                    raise ValueError("Bozuk veya eksik veri " + p.name)
                bolum[ad] = x
        n = len(self.train["youtube"])
        if (n % T or m["egitim"] != 5*n or m["dogrulama"] != sum(map(len, self.val.values()))
                or set(self.val) != set(OLCUM) | {"eski"}
                or {k: len(v) for k,v in self.train.items()} != {k: n*w for k,w in KARISIM.items()}):
            raise ValueError("Eğitim dağılımı veya doğrulama yanlış.")
        self.blok = n // T
        print(f"Eğitim {5*n:,} • YouTube {n:,} (%20) • doğrulama {m['dogrulama']:,}")
        print(f"Adım başına {B*T:,} tahmin • {B*T//5:,} YouTube • havuz {self.blok*5/B:.1f} adım")

    def sec(self, ad, bas, adet):
        n = len(self.train[ad]) // T
        while adet:
            tur, i = divmod(bas, n)
            if ad not in self.siralar or self.siralar[ad][0] != tur:
                seed = 95000 + list(KARISIM).index(ad) + 10 * tur
                self.siralar[ad] = tur, np.random.default_rng(seed).permutation(n)
            al = min(n-i, adet)
            yield from self.siralar[ad][1][i:i+al]
            bas += al
            adet -= al

    def grup(self, adim, batch=B, t=T):
        if adim < 0 or batch < 5 or batch % 5 or not 1 <= t <= T:
            raise ValueError("Geçersiz adım, grup veya bağlam.")
        z = np.empty((batch, t+1), dtype=np.int64)
        i = 0
        for ad, agirlik in KARISIM.items():
            adet = batch // 5 * agirlik
            x = self.train[ad]
            for j in self.sec(ad, adim*adet, adet):
                bas = int(j)*T
                # Her bloğun ilk girdisi bir önceki token ya da belge sonu.
                z[i, 0] = x[bas-1] if bas else 0
                z[i, 1:] = x[bas:bas+t]
                i += 1
        return torch.from_numpy(z)


def uyum(k, veri):
    if k.get("mimari") != MIMARI or k.get("derlem") != veri.imza or k.get("batch") != B:
        raise ValueError("V0.5 mimarisi, sözlüğü, derlemi veya grup boyutu uyuşmuyor.")
    if k.get("tok") != veri.tok.to_str() or not 0 <= k["adim"] <= 1_000_000:
        raise ValueError("Kayıt kimliği yanlış.")


def uret(model, tok, soru, cihaz):
    model.eval()
    ids = tok.encode("Kullanıcı: " + soru + "\nUMAY:").ids
    with torch.inference_mode():
        for _ in range(72):
            logits = model(torch.tensor([ids[-T:]], device=cihaz))[0, -1]
            d, s = torch.topk(logits, 40)
            yeni = s[torch.multinomial((d / .8).softmax(0), 1)].item()
            if yeni == 0:
                break
            ids.append(yeni)
    print(tok.decode(ids).split("\nKullanıcı:")[0])


def calistir(a):
    torch.manual_seed(17)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    smoke = a.action == "smoke"
    cihaz = a.device
    amp = cihaz == "cuda"
    if amp:
        if not torch.cuda.is_available():
            raise ValueError("CUDA yok.")
        print(torch.cuda.get_device_name(0), "boş GiB", round(torch.cuda.mem_get_info()[0] / 2**30, 2))
    veri = Derlem(a.data)
    klasor = a.out
    son, iyi = klasor / "son.pt", klasor / "en_iyi.pt"
    src = a.checkpoint or next((p for p in (son, iyi) if p.exists()), None)
    if a.action == "train":
        if a.target is None or not 1 <= a.target <= 1_000_000:
            raise ValueError("Toplam hedef 1 ile 1.000.000 adım arasında olmalı.")
        if a.checkpoint and (son.exists() or iyi.exists()):
            raise ValueError("Açık kayıt seçtiğinde boş bir çıktı klasörü kullan.")
    if a.action in ("generate", "eval") and not src:
        raise ValueError("Önce V0.5 kaydı gerekli.")
    adim, bekle, en = 0, 0, float("inf")
    if src:
        # Windows'ta yeniden yazılacak son.pt üzerinde açık eşleme bırakma.
        k = torch.load(src, weights_only=True, map_location="cpu", mmap=a.action != "train")
        uyum(k, veri)
        adim, bekle, en = k["adim"], k["bekle"], k["en"]
        print("Kayıt", src, "adım", adim)
    else:
        print("Yeni model, sıfırdan başlatılıyor.")
    model = Umay()
    if src:
        model.load_state_dict(k["model"])
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Geçersiz ağırlık.")
    print(MIMARI, "parametre", sum(p.numel() for p in model.parameters()))
    if a.action == "check":
        veri.grup(adim)
        print("Kontrol tamamlandı.")
        return
    model.to(cihaz)
    if a.action == "generate":
        return uret(model, veri.tok, a.prompt, cihaz)

    def kayip(z):
        z = z.to(cihaz)
        with torch.autocast(device_type=cihaz, dtype=torch.float16, enabled=amp):
            y = model(z[:, :-1])
            return F.cross_entropy(y.flatten(0, 1), z[:, 1:].reshape(-1))

    @torch.inference_mode()
    def olc():
        model.eval()
        olcum = {}
        t = 128 if smoke else T
        for ad, x in veri.val.items():
            rng = np.random.default_rng(7)
            bas = rng.integers(0, len(x)-t, size=1 if smoke else 20)
            z = torch.from_numpy(x[bas[:, None] + np.arange(t+1)].astype(np.int64))
            olcum[ad] = sum(float(kayip(b))*len(b) for b in z.split(a.micro)) / len(z)
        model.train()
        if not all(map(math.isfinite, olcum.values())):
            raise ValueError("Doğrulama kaybı geçersiz.")
        olcum["karma"] = sum(olcum[ad]*w for ad,w in OLCUM.items())
        print(adim, " • ".join(f"{ad} {v:.4f}" for ad, v in olcum.items()), flush=True)
        return olcum

    if a.action == "eval":
        olc()
        return
    hedef = adim + 1 if smoke else a.target
    if hedef < adim:
        raise ValueError("Hedef kayıt adımından küçük.")
    if adim == hedef or (bekle >= 6 and not smoke):
        print("Hedefe veya erken durdurma eşiğine ulaşıldı.")
        return
    klasor.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.1, foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if src:
        opt.load_state_dict(k["opt"])
        if amp and k["scaler"]:
            scaler.load_state_dict(k["scaler"])
        del k

    def kaydet(yol):
        tmp = yol.with_suffix(".tmp")
        torch.save(dict(mimari=MIMARI, batch=B, derlem=veri.imza, tok=veri.tok.to_str(),
                        adim=adim, bekle=bekle, en=en, model=model.state_dict(),
                        opt=opt.state_dict(), scaler=scaler.state_dict()), tmp)
        tmp.replace(yol)

    def yaz(sonuc):
        with (klasor / "metrics.csv").open("a", encoding="utf8", newline="") as f:
            satir = dict(step=adim, train_loss=sum(kayiplar)/len(kayiplar) if kayiplar else "",
                         grad_norm=norm, **sonuc)
            w = csv.DictWriter(f, fieldnames=satir.keys())
            if f.tell() == 0:
                w.writeheader()
            w.writerow(satir)
        kayiplar.clear()

    kayiplar, norm = [], ""
    if not src and not smoke:
        ilk = olc()
        en = ilk["karma"]
        yaz(ilk)
        kaydet(iyi)
        kaydet(son)
    bas, t0 = adim, time.perf_counter()
    batch, t = (5, 128) if smoke else (B, T)
    while adim < hedef and (smoke or bekle < 6):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = .0003 * min(1., (adim+1)/300, math.sqrt(2000/(adim+1)))
        ort = 0.
        for b in veri.grup(adim, batch, t).split(a.micro):
            loss = kayip(b) * (len(b)/batch)
            if not torch.isfinite(loss):
                raise ValueError("Eğitim kaybı geçersiz.")
            scaler.scale(loss).backward()
            ort += float(loss.detach())
        scaler.unscale_(opt)
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=not amp)
        eski = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() < eski:
            continue
        norm = float(grad)
        kayiplar.append(ort)
        adim += 1
        if adim % 50 == 0:
            hiz = (adim-bas)/(time.perf_counter()-t0)
            print(f"{adim:,}/{hedef:,} • {hiz:.2f} adım/sn • {hiz*B*T:,.0f} token/sn", flush=True)
        if adim % 500 == 0 or adim == hedef:
            sonuc = olc()
            if sonuc["karma"] < en:
                en, bekle = sonuc["karma"], 0
                if not smoke:
                    kaydet(iyi)
            else:
                bekle += 1
            kaydet(son)
            yaz(sonuc)
    if smoke:
        r = torch.load(son, weights_only=True, map_location="cpu", mmap=True)
        uyum(r, veri)
        with torch.device("meta"):
            yeni = Umay()
        yeni.load_state_dict(r["model"], assign=True)
        if (r["adim"] != bas+1 or not r["opt"]["state"] or
                not all(torch.equal(a.cpu(), b) for a,b in zip(model.parameters(), yeni.parameters()))):
            raise ValueError("Yeniden yükleme hatası.")
        print("Geçici 5 × 128 CPU/GPU testi ve yeniden yükleme başarılı. Eğitim ilerlemesi kaydedilmedi.")
    elif bekle >= 6:
        print("Altı ölçümde iyileşme yok. En iyi kayıt korundu.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["check", "smoke", "train", "eval", "generate"])
    p.add_argument("--data", type=Path, default=ROOT / "veri")
    p.add_argument("--out", type=Path, default=ROOT / "kayit")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--target", type=int)
    p.add_argument("--micro", type=int, default=3)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--prompt", default="Bugün okul nasıl geçti?")
    a = p.parse_args()
    if not 1 <= a.micro <= B:
        p.error("Mikro grup 1 ile 15 arasında olmalı.")
    if a.action == "smoke":
        with tempfile.TemporaryDirectory(dir=ROOT) as d:
            a.out = Path(d)
            calistir(a)
    else:
        calistir(a)


if __name__ == "__main__":
    main()
