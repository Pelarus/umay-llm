"""UMAY 100M (1B token eğitimi) için yerel sohbet penceresi.

Kullanım: runs\\.venv\\Scripts\\pythonw.exe runs\\milyar\\sohbet_100m.py [kayit.pt]
Varsayılan kayıt runs/milyar/kayit/son.pt. Örnekleme ornek.py ile aynı: sıcaklık 0,8, top-k 40.
"""
from pathlib import Path
from queue import Queue
import secrets
import sys
from threading import Thread
import tkinter as tk
from tkinter.scrolledtext import ScrolledText

BURA = Path(__file__).resolve().parent
sys.path.insert(0, str(BURA / "hiz"))
KAYIT = Path(sys.argv[1]) if len(sys.argv) > 1 else BURA / "kayit" / "son.pt"
UZUNLUK = 160


def yukle():
    import torch
    from tokenizers import Tokenizer
    from model import MIMARI, T, Umay

    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    k = torch.load(KAYIT, weights_only=True, map_location="cpu", mmap=True)
    if k.get("mimari") != MIMARI:
        raise ValueError("Kayıt 100M mimarisiyle uyuşmuyor.")
    tok = Tokenizer.from_str(k["tok"])
    model = Umay()
    model.load_state_dict(k["model"])
    model.to(cihaz).eval()
    adim = k["adim"]
    del k

    @torch.inference_mode()
    def uret(metin, tohum):
        torch.manual_seed(tohum)
        ids = tok.encode(metin).ids
        bas = len(ids)
        for _ in range(UZUNLUK):
            with torch.autocast(device_type=cihaz, dtype=torch.float16, enabled=cihaz == "cuda"):
                logits = model(torch.tensor([ids[-T:]], device=cihaz))[0, -1].float()
            d, s = torch.topk(logits, 40)
            yeni = s[torch.multinomial((d / .8).softmax(0), 1)].item()
            if yeni == 0:
                return ids[bas:], True
            ids.append(yeni)
            if "\nKullanıcı:" in tok.decode(ids[-8:]):
                return ids[bas:], True
        return ids[bas:], False

    def cevap(soru, gecmis, tohum):
        metin = f"Kullanıcı: {soru}\nUMAY:"
        tur = 0
        for s, c in reversed(gecmis):
            yeni = f"Kullanıcı: {s}\nUMAY: {c}\n{metin}"
            if len(tok.encode(yeni).ids) + UZUNLUK > T:
                break
            metin, tur = yeni, tur + 1
        if len(tok.encode(metin).ids) + UZUNLUK > T:
            raise ValueError("Mesaj çok uzun. Biraz kısaltıp tekrar dene.")
        ids, bitti = uret(metin, tohum)
        yanit = tok.decode(ids).split("\nKullanıcı:")[0].strip()
        durum = "Tur bitti" if bitti else f"{UZUNLUK} token sınırına ulaştı"
        return yanit, f"{durum}   ·   Kullanılan önceki tur sayısı {tur}"

    return cevap, adim, cihaz


def main():
    pencere = tk.Tk()
    pencere.title("UMAY 100M • Yerel sohbet")
    pencere.geometry("760x610")
    pencere.minsize(580, 440)
    fon, koyu, yesil = "#eef3f5", "#153349", "#006e63"
    pencere.configure(bg=fon)
    baslik = tk.Frame(pencere, bg=koyu, padx=22, pady=16)
    baslik.pack(fill="x")
    tk.Label(baslik, text="UMAY 100M", font=("Segoe UI", 20, "bold"), bg=koyu, fg="white").pack(side="left")
    etiket = tk.StringVar(value="Yükleniyor…")
    tk.Label(baslik, textvariable=etiket, font=("Segoe UI", 11), bg=koyu, fg="#a1ecdf").pack(side="right")
    ayarlar = tk.Frame(pencere, bg=fon)
    ayarlar.pack(fill="x", padx=18, pady=10)
    hafiza = tk.BooleanVar(value=False)
    secim = tk.Checkbutton(ayarlar, text="Önceki mesajları kullan", variable=hafiza,
                           font=("Segoe UI", 10), bg=fon, fg=koyu)
    secim.pack(side="left")
    durum = tk.StringVar(value="Model yükleniyor…")
    tk.Label(pencere, textvariable=durum, bg=fon, fg=koyu, anchor="w",
             font=("Segoe UI", 10)).pack(side="bottom", fill="x", padx=20, pady=(0, 12))
    satir = tk.Frame(pencere, bg=fon)
    satir.pack(side="bottom", fill="x", padx=20, pady=12)
    alan = tk.Entry(satir, font=("Segoe UI", 13), relief="flat", fg=koyu)
    alan.pack(side="left", fill="x", expand=True, ipady=9, padx=(0, 10))
    ekran = ScrolledText(pencere, wrap="word", font=("Segoe UI", 12), bg="white", fg=koyu,
                         padx=18, pady=14, relief="flat", state="disabled")
    ekran.pack(fill="both", expand=True, padx=20)
    for rol, renk in [("Sen", koyu), ("UMAY", yesil), ("Bilgi", "#586973")]:
        ekran.tag_configure(rol, foreground=renk, font=("Segoe UI", 11, "bold"))
    kuyruk, gecmis = Queue(), []
    model = None
    baglam = False

    def yaz(rol, metin):
        ekran.config(state="normal")
        ekran.insert("end", rol + "\n", rol)
        ekran.insert("end", metin + "\n\n")
        ekran.config(state="disabled")
        ekran.see("end")

    def calistir(soru=None, tekrar=False):
        try:
            if soru is None:
                kuyruk.put(("model", yukle()))
            else:
                gec = gecmis[:-1] if tekrar else gecmis
                kuyruk.put(("cevap", (soru, tekrar, model(soru, gec if baglam else [], secrets.randbits(32)))))
        except Exception as hata:
            kuyruk.put(("hata", str(hata)))

    def kilit(mesgul):
        for kontrol in [gonder, temizle, secim, alan]:
            kontrol.config(state="disabled" if mesgul else "normal")
        yeniden.config(state="disabled" if mesgul or not gecmis else "normal")
        if not mesgul:
            alan.focus_set()

    def oku():
        nonlocal model
        if kuyruk.empty():
            pencere.after(70, oku)
            return
        tur, veri = kuyruk.get()
        if tur == "model":
            model, adim, cihaz = veri
            etiket.set(f"{adim:,} adım   •   {cihaz.upper()}   •   Yerel".replace(",", "."))
            durum.set("Hazır   ·   Mesajını yazıp Enter’a bas.")
        elif tur == "hata":
            yaz("Bilgi", veri)
            durum.set("Model açılamadı." if model is None else "Mesaj gönderilemedi.")
        else:
            soru, tekrar, (yanit, bilgi) = veri
            if tekrar:
                gecmis.pop()
            else:
                yaz("Sen", soru)
                alan.config(state="normal")
                alan.delete(0, "end")
            gecmis.append((soru, yanit))
            yaz("UMAY" if yanit else "Bilgi", yanit or "Model boş yanıt verdi.")
            durum.set(bilgi)
        kilit(model is None)

    def sor(tekrar=False):
        nonlocal baglam
        if str(gonder["state"]) == "disabled":
            return
        soru = gecmis[-1][0] if tekrar else alan.get().strip()
        if not soru:
            return
        baglam = hafiza.get()
        kilit(True)
        durum.set("UMAY yanıt üretiyor…")
        Thread(target=calistir, args=(soru, tekrar), daemon=True).start()
        pencere.after(70, oku)

    def sifirla():
        gecmis.clear()
        ekran.config(state="normal")
        ekran.delete("1.0", "end")
        ekran.config(state="disabled")
        alan.delete(0, "end")
        yaz("Bilgi", "Mesajlar diske kaydedilmez. Bu bir ara kayıt (eğitim sürüyor), yanıtlar hatalı olabilir.")
        durum.set("Hazır   ·   Mesajını yazıp Enter’a bas.")
        kilit(False)

    def buton(kutu, yazi, islem, renk):
        b = tk.Button(kutu, text=yazi, command=islem, bg=renk, fg="white",
                      font=("Segoe UI", 10, "bold"), relief="flat", padx=12, pady=6)
        b.pack(side="right", padx=(6, 0))
        return b

    gonder = buton(satir, "Gönder", sor, yesil)
    temizle = buton(ayarlar, "Yeni sohbet", sifirla, koyu)
    yeniden = buton(ayarlar, "Tekrar üret", lambda: sor(True), yesil)
    alan.bind("<Return>", lambda e: sor())
    kilit(True)
    yaz("Bilgi", "Mesajlar diske kaydedilmez. Bu bir ara kayıt (eğitim sürüyor), yanıtlar hatalı olabilir.")
    Thread(target=calistir, daemon=True).start()
    pencere.after(70, oku)
    pencere.mainloop()


if __name__ == "__main__":
    main()
