"""UMAY'ın yerel sohbet penceresi. Proje kökünden python -m runs.sohbet."""
import hashlib
from pathlib import Path
from queue import Queue
import secrets
from threading import Thread
import tkinter as tk
from tkinter.scrolledtext import ScrolledText
import zipfile


def yukle():
    import torch
    from runs.analiz.__main__ import kayit_oku
    from runs.analiz.olcum import uret, yanit_ayir
    from model import T

    torch.set_num_threads(min(4, torch.get_num_threads()))
    dizin = Path(__file__).resolve().parent
    # Önce V0.4 (18.931 adım), yoksa V0.3 deneyi (10.000 adım). SHA-256 ve adım sabittir.
    adaylar = [
        (dizin / "v04_b256/son.pt", "1811c1eb09ad328c7601f6f3062aee21354d48e94374b6bc8531dd6cd1be0502", 18931),
        (dizin / "deney_10000/son.pt", "047c71e567d502acadbe9c1dd17f4f7f155e1ba3875dd8444bab759a0cdcca07", 10000),
    ]
    dosya, sha, beklenen = next(a for a in adaylar if a[0].is_file())
    with dosya.open("rb") as f:
        if sha and hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"{dosya} değişmiş. Dosyayı kontrol et.")
    with zipfile.ZipFile(dizin.parent / "assets/UMAY_Derlem.zip") as z:
        imza = z.read("imza.txt").decode().strip()
    model, tok, adim, _, _ = kayit_oku(dosya, imza)
    if adim != beklenen:
        raise ValueError("Beklenmeyen kayıt adımı.")

    def cevap(soru, gecmis, tohum):
        metin = soru
        def boyut():
            return len(tok.encode("Kullanıcı: " + metin + "\nUMAY:").ids)
        if boyut() > T:
            raise ValueError("Mesaj 256 tokenı aşıyor. Biraz kısaltıp tekrar dene.")
        tur = 0
        for s, c in reversed(gecmis):
            eski = metin
            metin = f"{s}\nUMAY: {c}\nKullanıcı: {metin}"
            if boyut() > T:
                metin = eski
                break
            tur += 1
        ids, bitti = uret(model, tok, "cpu", metin, tohum, 72)
        y, rol = yanit_ayir(tok.decode(ids))
        durum = "72 token sınırına ulaştı" if not bitti and not rol else "Tur bitti"
        return y, f"{durum}   ·   Kullanılan önceki tur sayısı {tur}"
    return cevap


def main():
    pencere = tk.Tk()
    pencere.title("UMAY • Yerel sohbet")
    pencere.geometry("760x610")
    pencere.minsize(580, 440)
    fon, koyu, yesil = "#eef3f5", "#153349", "#006e63"
    pencere.configure(bg=fon)
    baslik = tk.Frame(pencere, bg=koyu, padx=22, pady=16)
    baslik.pack(fill="x")
    tk.Label(baslik, text="UMAY", font=("Segoe UI", 20, "bold"), bg=koyu, fg="white").pack(side="left")
    tk.Label(baslik, text="10.000 adım   •   CPU   •   Yerel", font=("Segoe UI", 11),
             bg=koyu, fg="#a1ecdf").pack(side="right")
    ayarlar = tk.Frame(pencere, bg=fon)
    ayarlar.pack(fill="x", padx=18, pady=10)
    hafiza = tk.BooleanVar(value=False)
    secim = tk.Checkbutton(ayarlar, text="Önceki mesajları kullan", variable=hafiza,
                           font=("Segoe UI", 10), bg=fon, fg=koyu)
    secim.pack(side="left")
    durum = tk.StringVar(value="Model yükleniyor…")
    tk.Label(pencere, textvariable=durum, bg=fon, fg=koyu, anchor="w",
             font=("Segoe UI", 10)).pack(side="bottom", fill="x", padx=20, pady=(0,12))
    satir = tk.Frame(pencere, bg=fon)
    satir.pack(side="bottom", fill="x", padx=20, pady=12)
    alan = tk.Entry(satir, font=("Segoe UI", 13), relief="flat", fg=koyu)
    alan.pack(side="left", fill="x", expand=True, ipady=9, padx=(0,10))
    ekran = ScrolledText(pencere, wrap="word", font=("Segoe UI", 12), bg="white", fg=koyu,
                         padx=18, pady=14, relief="flat", state="disabled")
    ekran.pack(fill="both", expand=True, padx=20)
    for rol, renk in [("Sen", koyu), ("UMAY", yesil), ("Bilgi", "#586973")]:
        ekran.tag_configure(rol, foreground=renk, font=("Segoe UI", 11, "bold"))
    kuyruk, gecmis = Queue(), []
    model = None

    def yaz(rol, metin):
        ekran.config(state="normal")
        ekran.insert("end", rol+"\n", rol)
        ekran.insert("end", metin+"\n\n")
        ekran.config(state="disabled")
        ekran.see("end")

    def calistir(soru=None, tekrar=False):
        try:
            if soru is None:
                kuyruk.put(("model", yukle()))
            else:
                gec = gecmis[:-1] if tekrar else gecmis
                sonuc = model(soru, gec if baglam else [], secrets.randbits(32))
                kuyruk.put(("cevap", (soru, tekrar, sonuc)))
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
            model = veri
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

    baglam = False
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
        yaz("Bilgi", "Mesajlar diske kaydedilmez. UMAY henüz öğreniyor, yanıtlar hatalı olabilir.")
        durum.set("Hazır   ·   Mesajını yazıp Enter’a bas.")
        kilit(False)

    def buton(kutu, yazi, islem, renk):
        b = tk.Button(kutu, text=yazi, command=islem, bg=renk, fg="white",
                      font=("Segoe UI", 10, "bold"), relief="flat", padx=12, pady=6)
        b.pack(side="right", padx=(6,0))
        return b
    gonder = buton(satir, "Gönder", sor, yesil)
    temizle = buton(ayarlar, "Yeni sohbet", sifirla, koyu)
    yeniden = buton(ayarlar, "Tekrar üret", lambda: sor(True), yesil)
    alan.bind("<Return>", lambda e: sor())
    kilit(True)
    yaz("Bilgi", "Mesajlar diske kaydedilmez. UMAY henüz öğreniyor, yanıtlar hatalı olabilir.")
    Thread(target=calistir, daemon=True).start()
    pencere.after(70, oku)
    pencere.mainloop()


if __name__ == "__main__":
    main()
