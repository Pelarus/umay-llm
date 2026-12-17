"""runs/v04 kodunu gömerek Colab defteri UMAY_04.ipynb dosyasını üret."""
from pathlib import Path
import json

v04 = Path(__file__).resolve().parent
root = v04.parents[1]
cells = []


def ekle(s, kod=True):
    s = s.strip()
    cell = {"cell_type": "code" if kod else "markdown", "metadata": {},
            "source": s.splitlines(keepends=True)}
    if kod:
        cell.update(outputs=[], execution_count=None)
        compile(s, "colab", "exec")
    cells.append(cell)


ekle("""# UMAY V0.4 · ek derlem, bir tam tur, batch 256
1. Ek kaynaklar indirilir, UMAY_03 kurallarıyla temizlenir, eski derlemle çakışanlar atılır,
   8.192'lik mevcut sözlükle tokenlaştırılır. Sonuç Drive'da `UMAY/ek04` altında kalır.
2. `deney_10000/son.pt` kaydından devam edilir. Eski ve yeni tüm eğitim blokları tek karışık
   sırayla, her biri tam bir kez okunana kadar eğitilir (`--tur 1`).
3. Kayıtlar her 500 adımda `UMAY/v04` altına yazılır. Bağlantı koparsa **Tümünü çalıştır**
   yeterli: hazır kaynaklar atlanır, eğitim son kayıttan sürer.

Çalışma zamanı: **GPU (T4)**.""", False)
ekle("""
from pathlib import Path
import shutil, subprocess, sys, torch
from google.colab import drive

if not torch.cuda.is_available():
    raise RuntimeError("Çalışma zamanı > Çalışma zamanı türünü değiştir > T4 GPU seç.")
print("GPU", torch.cuda.get_device_name(0), "PyTorch", torch.__version__)
drive.mount("/content/drive")
ana = Path("/content/drive/MyDrive/UMAY")
ek_drive = ana / "ek04"
cikti = ana / "v04_b256"
calisma = Path("/content/umay04")
(calisma / "assets").mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tokenizers==0.23.3", "pyarrow", "requests"], check=True)
for ad in ("UMAY_01.pt", "UMAY_Derlem.zip"):
    hedef = calisma / "assets" / ad
    if not hedef.is_file():
        shutil.copyfile(ana / ad, hedef)
baslangic = calisma / "deney_10000_son.pt"
if not baslangic.is_file():
    shutil.copyfile(ana / "deney_10000" / "son.pt", baslangic)
""")
for ad, yol in (("model.py", root / "model.py"), ("SHA256SUMS", root / "SHA256SUMS"),
                ("umay.py", v04 / "umay.py"), ("ek_hazirla.py", v04 / "ek_hazirla.py")):
    ekle(f'(calisma / "{ad}").write_text({yol.read_text(encoding="utf8")!r}, encoding="utf8")')
ekle("""
# 1) Ek derlem: Drive'a kaynak kaynak yazılır, yarıda kalırsa kaldığı yerden sürer.
subprocess.run([sys.executable, "-u", "ek_hazirla.py", "--kayit", str(baslangic),
                "--derlem", "assets/UMAY_Derlem.zip", "--out", str(ek_drive),
                "--tmp", "/content/indirme", "--sil"], cwd=calisma, check=True)
ek = Path("/content/ek04")
if not (ek / "meta.json").is_file() or (ek / "meta.json").read_bytes() != (ek_drive / "meta.json").read_bytes():
    shutil.rmtree(ek, ignore_errors=True)
    shutil.copytree(ek_drive, ek)
print((ek / "meta.json").read_text()[:3000])
""")
ekle("""
# 2) Eğitim: bir tam tur. Kayıt varsa oradan devam eder.
def umay(eylem, *secenek):
    subprocess.run([sys.executable, "-u", "umay.py", eylem, "--out", str(cikti), "--ek", str(ek),
                    "--device", "cuda", "--batch", "256", *secenek], cwd=calisma, check=True)

umay("check", "--checkpoint", str(baslangic))
if (cikti / "son.pt").is_file():
    umay("train", "--tur", "1")
else:
    umay("train", "--checkpoint", str(baslangic), "--tur", "1")
""")
ekle("""
# 3) Sonuç: aynı koşullarda ölçüm ve örnek yanıtlar
for ad in ("son.pt", "en_iyi.pt"):
    if (cikti / ad).is_file():
        umay("eval", "--checkpoint", str(cikti / ad))
for soru in ("Bugün ders çok zor geçti, senin günün nasıl?",
             "Yeni bir arkadaş edinmek istiyorum. Nereden başlayayım?",
             "Seri bağlı iki direncin eşdeğeri nasıl hesaplanır?"):
    umay("generate", "--prompt", soru)
print((cikti / "metrics.csv").read_text()[-3000:])
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
      "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "nbformat": 4, "nbformat_minor": 0}
(v04 / "UMAY_04.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf8")
print("UMAY_04.ipynb", len(cells), "hücre")

