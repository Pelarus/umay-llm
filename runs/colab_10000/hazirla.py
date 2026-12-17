"""Yereldeki eğitim yolunu ve mimariyi aynen kullanan Colab defterini oluştur."""
from pathlib import Path
import json

root = Path(__file__).resolve().parents[2]
cells = []


def ekle(s, kod=True):
    cell = {"cell_type": "code" if kod else "markdown", "metadata": {},
            "source": s.strip().splitlines(keepends=True)}
    if kod:
        cell.update(outputs=[], execution_count=None)
        compile(s.strip(), "colab", "exec")
    cells.append(cell)


ekle("""# UMAY · 10.000 adım
GPU üzerinde aynı sözlük ve AdamW durumuyla devam eder. Başlangıç dosyaları Drive içindeki
UMAY klasöründen okunur. Sonuçlar UMAY/deney_10000 altına yazılır.
Geçici bağlantı koparsa aynı defter son kayıttan devam eder. Altı ölçüm boyunca iyileşme
olmazsa mevcut erken durdurma kuralı geçerlidir.""", False)
ekle("""
from pathlib import Path
import hashlib, shutil, subprocess, sys, tempfile, torch
from google.colab import drive

HEDEF = 10_000
if not torch.cuda.is_available():
    raise RuntimeError("GPU oturumu gerekli. CPU üzerinde eğitim başlatılmadı.")
print("GPU", torch.cuda.get_device_name(0), "PyTorch", torch.__version__, "Hedef", HEDEF)
drive.mount("/content/drive")
ana = Path("/content/drive/MyDrive/UMAY")
cikti = ana / "deney_10000"
calisma = Path(tempfile.mkdtemp(prefix="umay_", dir="/content"))
""")
ekle("""
from importlib.metadata import version, PackageNotFoundError
try:
    kurulu = version("tokenizers")
except PackageNotFoundError:
    kurulu = None
if kurulu != "0.23.3":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tokenizers==0.23.3"], check=True)
for ad in ("UMAY_01.pt", "UMAY_Derlem.zip"):
    kaynak = ana / ad
    if not kaynak.is_file():
        raise FileNotFoundError(kaynak)
    (calisma / "assets").mkdir(exist_ok=True)
    shutil.copyfile(kaynak, calisma / "assets" / ad)
""")
for ad in ("model.py", "umay.py", "SHA256SUMS"):
    metin = (root/ad).read_text(encoding="utf8")
    ekle(f'(calisma / "{ad}").write_text({metin!r}, encoding="utf8")')

ekle("""
def umay(eylem, *secenek):
    subprocess.run([sys.executable, "-u", "umay.py", eylem, "--out", str(cikti),
                    "--device", "cuda", *secenek], cwd=calisma, check=True)

def adim(yol):
    return torch.load(yol, map_location="cpu", weights_only=True)["adim"]

son = cikti / "son.pt"
eniyi = cikti / "en_iyi.pt"
ilk = calisma / "assets" / "UMAY_01.pt"
umay("check")
bas = adim(son if son.is_file() else eniyi if eniyi.is_file() else ilk)
print("Devam adımı", bas, "Hedef", HEDEF)
if not 1500 <= bas <= HEDEF:
    raise RuntimeError("Beklenmeyen başlangıç adımı.")
if not son.exists() and not eniyi.exists():
    for klasor in ("v03", "v02"):
        for ad in ("son.pt", "en_iyi.pt"):
            aday = ana / klasor / ad
            if aday.is_file() and adim(aday) > bas:
                print("Yeni kayıt", aday, adim(aday))
                raise RuntimeError("Daha yeni kaydın uyumunu ve adımını önce incele.")
if bas < HEDEF:
    umay("train", "--target", str(HEDEF))
""")
ekle("""
for yol in (son, eniyi):
    if not yol.exists():
        print("Eksik kayıt", yol.name)
        continue
    with yol.open("rb") as f:
        print(yol.name, adim(yol), hashlib.file_digest(f, "sha256").hexdigest())
    umay("eval", "--checkpoint", str(yol))
print((cikti / "metrics.csv").read_text())
if not son.exists() or adim(son) != HEDEF:
    print("Hedefe ulaşılmadı. Kayıtları ve erken durdurma durumunu incele.")
else:
    print("10.000 adım doğrulandı. Son ve en iyi kayıt karşılaştırmaya hazır.")
""")
nb = dict(nbformat=4, nbformat_minor=0, cells=cells,
          metadata=dict(accelerator="GPU", colab={"name": "UMAY_10000.ipynb",
                        "gpuType": "T4"}, kernelspec={"name": "python3", "display_name": "Python 3"}))
hedef = Path(__file__).with_name("UMAY_10000.ipynb")
hedef.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf8")
print(hedef, len(cells), "hücre")
