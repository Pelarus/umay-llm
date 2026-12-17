"""UMAY 1B • 100M parametre, 29.584 BPE, 1.024 bağlam."""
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
IMZA = "050b497c4d9506dee9307dceb0e38c567d41ec27932ba2e392f6635c9406e9e8"
ESKI = "ee6b4b0ea1a0a2792469f75c83ad47a758b71b801b21bd0c0c7a128485d2f5e7"
OLCUM = {"wiki": .30, "ek_metin": .30, "chat": .15, "ek_chat": .15, "yeni_sohbet": .10}
B = 15


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Derlem:
    def __init__(self, yer):
        self.imza = sha(yer / "meta.json")
        m = json.loads((yer / "meta.json").read_bytes())
        tok = yer / "tokenizer.json"
        if self.imza != IMZA or (m["V"], m["T"], m["tokenizer"]) != (V, T, sha(tok)):
            raise ValueError("Sözlük veya derlem sürümü uyuşmuyor.")
        self.tok = Tokenizer.from_file(str(tok))
        if self.tok.get_vocab_size() != V or self.tok.token_to_id("<|son|>") != 0:
            raise ValueError("Sözlük hatası")
        self.train, self.val = {}, {}
        for split, bolum in (("train", self.train), ("val", self.val)):
            for ad, bilgi in m[split].items():
                p = yer / bilgi["dosya"]
                x = np.memmap(p, mode="r", dtype="<u2")
                if (len(x) != bilgi["tokens"] or len(x) < T or int(x.max()) >= V
                        or sha(p) != bilgi["sha256"]):
                    raise ValueError("Bozuk veya eksik veri " + p.name)
                bolum[ad] = x
        self.diziler = list(self.train.values())
        self.sonlar = np.cumsum([len(x) for x in self.diziler])
        self.n = int(self.sonlar[-1])
        if (self.n != m["egitim"] or self.n != 10**9 or
                sum(map(len,self.val.values())) != m["dogrulama"] or
                set(self.val) != set(OLCUM) | {"eski"} or
                any(x[-1] != 0 for x in self.diziler)):
            raise ValueError("Derlem sayımı uyuşmuyor.")
        self.tur = math.ceil(self.n / (B*T))
        self.sira = self.epoch = None
        print(f"Eğitim {self.n:,} • doğrulama {m['dogrulama']:,} • tur {self.tur:,} adım")

    def bloklar(self, adim):
        epoch, i = divmod(adim, self.tur)
        if self.epoch != epoch:
            # Tam blokları karıştır. Son yarım blok turun sonunda kalır.
            n, kalan = divmod(self.n,T)
            self.sira = np.random.default_rng(96000+epoch).permutation(n)
            if kalan:
                self.sira = np.append(self.sira,n)
            self.epoch = epoch
        return self.sira[i*B:(i+1)*B]

    def grup(self, adim, batch=B, t=T):
        if adim < 0 or not 1 <= batch <= B or not 1 <= t <= T:
            raise ValueError("Geçersiz grup.")
        ids = self.bloklar(adim)[:batch]
        z = np.full((len(ids),t+1),-100,dtype=np.int64)
        for row,idx in zip(z,ids):
            pos = int(idx)*T
            j = int(self.sonlar.searchsorted(pos,side="right"))
            off = pos - (int(self.sonlar[j-1]) if j else 0)
            row[0] = self.diziler[j][off-1] if off else 0
            col = 1
            while col <= t and j < len(self.diziler):
                x = self.diziler[j]
                n = min(t+1-col,len(x)-off)
                row[col:col+n] = x[off:off+n]
                col += n
                off = 0
                j += 1
        return torch.from_numpy(z)


def hedef_adim(istenen, tur):
    return max(istenen, tur)


def durabilir(adim, tur, bekle):
    return adim >= tur and bekle >= 6


def islenen(adim, veri):
    tur, kalan = divmod(adim, veri.tur)
    return tur*veri.n + kalan*B*T


def uyum(k, veri, aktar=False):
    if k.get("mimari") != MIMARI or k.get("derlem") != (ESKI if aktar else veri.imza) or k.get("batch") != B:
        raise ValueError("Kayıt mimarisi, sözlüğü, derlemi veya grup boyutu uyuşmuyor.")
    if not aktar and k.get("islenen") != islenen(k["adim"], veri):
        raise ValueError("Kayıt ile veri sayacı uyuşmuyor.")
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
    if a.init and (src or a.action not in ("check","smoke","train")):
        raise ValueError("Ağırlık aktarımı için boş bir kayıt klasörü kullan.")
    if a.action == "train":
        if a.target is None or not 1 <= a.target <= 1_000_000:
            raise ValueError("Toplam hedef 1 ile 1.000.000 adım arasında olmalı.")
        if a.checkpoint and (son.exists() or iyi.exists()):
            raise ValueError("Açık kayıt seçtiğinde boş bir çıktı klasörü kullan.")
    if a.action in ("generate", "eval") and not src:
        raise ValueError("Önce 1B kaydı gerekli.")
    adim, bekle, en = 0, 0, float("inf")
    if src:
        # Windows'ta yeniden yazılacak son.pt üzerinde açık eşleme bırakma.
        k = torch.load(src, weights_only=True, map_location="cpu", mmap=a.action != "train")
        uyum(k, veri)
        adim, bekle, en = k["adim"], k["bekle"], k["en"]
        print("Kayıt", src, "adım", adim)
    elif a.init:
        k = torch.load(a.init, weights_only=True, map_location="cpu", mmap=True)
        uyum(k, veri, aktar=True)
        print("V0.5 ağırlıkları", k["adim"], "adım. Yeni deney 0. adımdan başlar.")
    else:
        print("Yeni model, sıfırdan başlatılıyor.")
    model = Umay()
    if src or a.init:
        model.load_state_dict(k["model"])
        if a.init:
            del k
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

    # Hız: eğitim adımında derlenmiş model. Ağırlıklar ortak, kayda orijinal model yazılır.
    # Doğrulama derlenmemiş modelle yapılır, böylece ölçüm eski kodla aynı yoldan geçer.
    hizli = torch.compile(model) if amp and a.action == "train" else model

    def kayip(z, f=model):
        z = z.to(cihaz)
        with torch.autocast(device_type=cihaz, dtype=torch.float16, enabled=amp):
            y = f(z[:, :-1].clamp_min(0))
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
    hedef = adim + 1 if smoke else hedef_adim(a.target, veri.tur)
    if not smoke:
        print(f"Toplam hedef {hedef:,} • zorunlu ilk tur {veri.tur:,} adım")
    if hedef < adim:
        raise ValueError("Hedef kayıt adımından küçük.")
    if adim == hedef or (not smoke and durabilir(adim, veri.tur, bekle)):
        print("Hedefe veya erken durdurma eşiğine ulaşıldı.")
        return
    klasor.mkdir(parents=True, exist_ok=True)
    # Hız: GPU'da aynı AdamW formülü tek birleşik çekirdekle (fused) çalışır.
    opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.1,
                            **(dict(fused=True) if amp else dict(foreach=False)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if src:
        opt.load_state_dict(k["opt"])
        if amp:
            # Eski kayıtlar fused bayrağı taşımaz; bayrağı ve adım sayaçlarını GPU'ya uyarla.
            for g in opt.param_groups:
                g["fused"], g["foreach"] = True, None
            for p in model.parameters():
                if p in opt.state and "step" in opt.state[p]:
                    opt.state[p]["step"] = opt.state[p]["step"].to(p.device, torch.float32)
        if amp and k["scaler"]:
            scaler.load_state_dict(k["scaler"])
        del k

    def opt_durum():
        # Kayıt eski kodla da yüklenebilsin: bayraklar özgün ayara döner.
        d = opt.state_dict()
        for g in d["param_groups"]:
            g["fused"], g["foreach"] = None, False
        return d

    def kaydet(yol):
        tmp = yol.with_suffix(".tmp")
        torch.save(dict(mimari=MIMARI, batch=B, derlem=veri.imza, tok=veri.tok.to_str(),
                        adim=adim, islenen=islenen(adim, veri), bekle=bekle, en=en, model=model.state_dict(),
                        opt=opt_durum(), scaler=scaler.state_dict()), tmp)
        tmp.replace(yol)

    def yaz(sonuc):
        with (klasor / "metrics.csv").open("a", encoding="utf8", newline="") as f:
            satir = dict(step=adim, tokens=islenen(adim,veri), train_loss=sum(kayiplar)/len(kayiplar) if kayiplar else "",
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
    while adim < hedef and (smoke or not durabilir(adim, veri.tur, bekle)):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = .0003 * min(1., (adim+1)/300, math.sqrt(2000/(adim+1)))
        ort = 0.
        z = veri.grup(adim, batch, t)
        adet = int((z[:, 1:] != -100).sum())
        for b in z.split(a.micro):
            # Son gruptaki dolgu hedeflerini çapraz entropi yok sayar.
            loss = kayip(b, hizli) * (int((b[:, 1:] != -100).sum())/adet)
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
        if not smoke and islenen(adim,veri)-islenen(adim-1,veri) != adet:
            raise RuntimeError("Geçerli eğitim hedefi sayısı yanlış.")
        if adim % 500 == 0 or adim == hedef or adim % veri.tur == 0:
            sonuc = olc()
            if sonuc["karma"] < en:
                en, bekle = sonuc["karma"], 0
                if not smoke:
                    kaydet(iyi)
            else:
                bekle += 1
            kaydet(son)
            yaz(sonuc)
            if not smoke and adim % veri.tur == 0:
                print(f"Tam tur kaydedildi • {islenen(adim, veri):,} tahmin • {son}",flush=True)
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
    elif durabilir(adim, veri.tur, bekle):
        print("Altı ölçümde iyileşme yok. En iyi kayıt korundu.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["check", "smoke", "train", "eval", "generate"])
    p.add_argument("--data", type=Path, default=ROOT / "veri")
    p.add_argument("--out", type=Path, default=ROOT / "kayit")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--init", type=Path)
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
