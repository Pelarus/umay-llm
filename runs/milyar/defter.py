"""Yerel eğitim kodunu ve veriyi değişiklik yapmadan Colab paketi haline getir."""
import zipfile
from pathlib import Path
import hashlib, json
def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def json_yaz(p,val):
    p.write_text(json.dumps(val,ensure_ascii=False,indent=1),encoding="utf8")

HERE = Path(__file__).resolve().parent
ZIP = HERE / "UMAY_100M_1B.zip"
NB = HERE / "UMAY_100M_1B.ipynb"


def paket():
    dosyalar = [HERE / ad for ad in ("umay.py","model.py","test_umay.py","EGITIM.md","README.md")]
    gecici = HERE / "veri.part"
    if not gecici.exists():
        with zipfile.ZipFile(gecici,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for p in sorted((HERE/"veri").rglob("*")):
                if p.is_file():
                    z.write(p,p.relative_to(HERE).as_posix())
    with zipfile.ZipFile(gecici,"a") as z:
        for p in dosyalar:
            z.write(p,p.name)
    with zipfile.ZipFile(gecici) as z:
        if len(set(z.namelist())) != len(z.namelist()):
            raise ValueError("Tekrarlı dosya")
        for p in dosyalar:
            if z.read(p.name)!=p.read_bytes():raise ValueError(p)
        if z.testzip() is not None:raise ValueError("Arşiv hatası")
    gecici.replace(ZIP)
    return sha(ZIP)


def olustur(ozet):
    cells = []

    def ekle(s, kod=True):
        s = s.strip()
        cell = dict(cell_type="code" if kod else "markdown", metadata={}, source=s.splitlines(True))
        if kod:
            compile(s, "UMAY_100M_1B", "exec")
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    ekle("""
# UMAY 100M · Türkçe ön eğitim
Bu defter **UMAY_100M_1B.zip** içindeki yerel Python kodunu çalıştırır. Sözlük 29.584 parçalı, bağlam 1.024 token.
**1 milyar eğitim tokenı** · %40,64 web, %19,36 bilgi, %20 sohbet, %20 edebiyat. YouTube derlemi yok.
Bir tur 65.105 adım sürer. İlk tam tur zorunludur. 10.000. adımda kayıt alınır ve eğitim devam eder. HEDEF toplam adımdır. Aynı defterde artırarak devam edebilirsin.
Bellek yetmezse MIKRO değerini 1 yap. Bu ayar toplam grup büyüklüğünü değiştirmez.

1. ZIP dosyasını açmadan kendi Drive'ında **UMAY** klasörüne yerleştir. Çalışma zamanı olarak T4 veya daha büyük bir GPU seç.
2. İlk çalıştırmada **EGIT** kapalıyken veri ve mimariyi denetle. Eğitime hazır olduğunda **EGIT** kutusunu işaretleyip tümünü çalıştır.
3. Kaydın yoksa eğitim sıfırdan başlar. Bağlantı kesilirse aynı defteri yeniden çalıştır. **UMAY/v06_1b** içinde son ve en iyi kayıtlar ile metrics.csv tutulur.

4. **V05_AKTAR** isteğe bağlıdır. Daha önce YouTube da görmüş UMAY/v05_100m/en_iyi.pt ağırlıklarıyla başlatır. Yeni iyileştirici ve adım sayacı kullanır. Kayıtları **UMAY/v06_1b_aktarim** altında tutar. Devam ederken aynı seçimi koru.

Doğrulama her 500 adımda ve hedefte yapılır. Altı ölçümde iyileşme olmazsa erken durdurma yalnız ilk tam turdan sonra uygulanır. Tam turu gören model **son.pt** dosyasıdır. **en_iyi.pt** daha erken bir adıma ait olabilir.
""", False)
    ekle("""
EGIT = False  # @param {type:"boolean"}
V05_AKTAR = False  # @param {type:"boolean"}
HEDEF = 65105  # @param {type:"integer"}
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
if HEDEF < 65105:
    HEDEF = 65105
    print("İlk tam tur zorunlu. Hedef 65.105 adıma yükseltildi.")
drive.mount("/content/drive")
ana = Path("/content/drive/MyDrive/UMAY")
arsiv = ana / "UMAY_100M_1B.zip"
kayit = ana / ("v06_1b_aktarim" if V05_AKTAR else "v06_1b")
onceki = ana / "v05_100m" / "en_iyi.pt"
if not 1 <= MIKRO <= 15:
    raise ValueError("MIKRO 1 ile 15 arasında olmalı.")
yer = Path("/content/umay_1b")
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
    if V05_AKTAR and eylem in ("train","check") and not any((kayit/n).exists() for n in ("son.pt","en_iyi.pt")):
        if not onceki.is_file():
            raise FileNotFoundError(onceki)
        komut.extend(["--init",str(onceki)])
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
if EGIT and (kayit / "son.pt").is_file():
    for ad in ("en_iyi.pt", "son.pt"):
        if (kayit / ad).is_file():
            umay("eval", "--checkpoint", str(kayit / ad))
    print((kayit / "metrics.csv").read_text()[-2400:])
    for soru in ("Bugün ders çok zor geçti, senin günün nasıl?",
                 "Yeni bir arkadaş edinmek istiyorum. Nereden başlayayım?",
                 "Seri bağlı iki direncin eşdeğeri nasıl hesaplanır?"):
        umay("generate", "--checkpoint", str(kayit / "son.pt"), "--prompt", soru)
""")
    json_yaz(NB, dict(cells=cells, metadata=dict(accelerator="GPU",
              kernelspec=dict(name="python3", display_name="Python 3"),
              colab=dict(gpuType="T4", provenance=[])), nbformat=4, nbformat_minor=0))
    print(ZIP.name, ZIP.stat().st_size, ozet, NB.name)


if __name__ == "__main__":
    olustur(paket())
