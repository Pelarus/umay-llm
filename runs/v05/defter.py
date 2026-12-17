"""Yerel eğitim kodunu ve veriyi değişiklik yapmadan Colab paketi haline getir."""
import zipfile
from pathlib import Path
from metin import sha, json_yaz

HERE = Path(__file__).resolve().parent
ZIP = HERE / "UMAY_100M.zip"
NB = HERE / "UMAY_100M.ipynb"


def paket():
    dosyalar = [HERE / ad for ad in ("umay.py", "model.py", "test_umay.py", "README.md", "sozluk_olcumu.json")]
    dosyalar.extend(sorted(f for f in (HERE / "veri").rglob("*") if f.is_file() and f.suffix != ".tmp"))
    gecici = ZIP.with_suffix(".part")
    with zipfile.ZipFile(gecici, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for f in dosyalar:
            z.write(f, f.relative_to(HERE).as_posix())
    with zipfile.ZipFile(gecici, "r") as z:
        for f in dosyalar:
            if z.read(f.relative_to(HERE).as_posix()) != f.read_bytes():
                raise ValueError(f.name)
    gecici.replace(ZIP)
    return sha(ZIP)


def olustur(ozet):
    cells = []

    def ekle(s, kod=True):
        s = s.strip()
        cell = dict(cell_type="code" if kod else "markdown", metadata={}, source=s.splitlines(True))
        if kod:
            compile(s, "UMAY_100M", "exec")
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    ekle("""
# UMAY 100M · Türkçe ön eğitim
Bu defter **UMAY_100M.zip** içindeki yerel Python kodunu çalıştırır. Sözlük 29.584 parçalı, bağlam 1.024 token.
Her adımda 9 genel metin, 3 sohbet ve 3 Türkçe YouTube dizisi kullanılır.

1. ZIP dosyasını açmadan kendi Drive'ında **UMAY** klasörüne yerleştir. Çalışma zamanı olarak T4 veya daha büyük bir GPU seç.
2. İlk çalıştırmada **EGIT** kapalıyken veri ve mimariyi denetle. Eğitime hazır olduğunda **EGIT** kutusunu işaretleyip tümünü çalıştır.
3. Kaydın yoksa eğitim sıfırdan başlar. Bağlantı kesilirse aynı defteri yeniden çalıştır. **UMAY/v05_100m** içinde son ve en iyi kayıtlar ile metrics.csv tutulur.

Doğrulama her 500 adımda ve hedefte yapılır. Altı ölçümde iyileşme olmazsa eğitim durur.
""", False)
    ekle("""
EGIT = False  # @param {type:"boolean"}
HEDEF = 10000  # @param {type:"integer"}
MIKRO = 3  # @param {type:"integer"}
""")
    ekle("""
from pathlib import Path
import hashlib, subprocess, sys, zipfile, torch
from google.colab import drive

if EGIT and not torch.cuda.is_available():
    raise RuntimeError("Önce Colab çalışma zamanında GPU seç.")
if not 1 <= HEDEF <= 1_000_000:
    raise ValueError("Toplam hedef 1 ile 1.000.000 arasında olmalı.")
drive.mount("/content/drive")
ana = Path("/content/drive/MyDrive/UMAY")
arsiv = ana / "UMAY_100M.zip"
kayit = ana / "v05_100m"
yer = Path("/content/umay_v05")
if not arsiv.is_file():
    raise FileNotFoundError(arsiv)
with arsiv.open("rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != "PAKET_OZETI":
        raise ValueError("ZIP eksik veya bu defter farklı bir pakete ait.")
with zipfile.ZipFile(arsiv) as z:
    z.extractall(yer)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tokenizers==0.23.3"], check=True)
print("PyTorch", torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
""".replace("PAKET_OZETI", ozet))
    ekle("""
def umay(eylem, *args):
    komut = [sys.executable, "-u", "umay.py", eylem, "--out", str(kayit),
             "--device", "cuda" if torch.cuda.is_available() else "cpu", "--micro", str(MIKRO)]
    # Çıktıyı satır satır akıt; subprocess.run Colab hücresine yazmaz.
    with subprocess.Popen(komut + list(args), cwd=yer, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
        for satir in p.stdout:
            print(satir, end="", flush=True)
    if p.returncode:
        raise subprocess.CalledProcessError(p.returncode, komut + list(args))

umay("check")
if EGIT:
    umay("train", "--target", str(HEDEF))
else:
    print("Denetim bitti. Eğitim kapalı.")
""")
    ekle("""
if EGIT:
    for ad in ("en_iyi.pt", "son.pt"):
        if (kayit / ad).is_file():
            umay("eval", "--checkpoint", str(kayit / ad))
    print((kayit / "metrics.csv").read_text()[-2400:])
    for soru in ("Bugün ders çok zor geçti, senin günün nasıl?",
                 "Yeni bir arkadaş edinmek istiyorum. Nereden başlayayım?",
                 "Seri bağlı iki direncin eşdeğeri nasıl hesaplanır?"):
        umay("generate", "--prompt", soru)
""")
    json_yaz(NB, dict(cells=cells, metadata=dict(accelerator="GPU",
              kernelspec=dict(name="python3", display_name="Python 3"),
              colab=dict(gpuType="T4", provenance=[])), nbformat=4, nbformat_minor=0))
    print(ZIP.name, ZIP.stat().st_size, ozet, NB.name)


if __name__ == "__main__":
    olustur(paket())
