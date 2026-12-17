"""UMAY eğitim kaydını Hugging Face paketine dönüştürür: yalnız ağırlıklar, safetensors.

Kullanım: python donustur.py [kayıt.pt]   (varsayılan ../milyar/kayit/son.pt)
AdamW ve ölçekleyici durumu atılır; ağırlıklar fp32 kalır.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

BURA = Path(__file__).resolve().parent
PAKET = BURA / "umay-100m"
sys.path.insert(0, str(PAKET))
from model import MIMARI, Umay  # noqa: E402

kayit = Path(sys.argv[1]) if len(sys.argv) > 1 else BURA.parent / "milyar" / "kayit" / "son.pt"
k = torch.load(kayit, weights_only=True, map_location="cpu", mmap=True)
durum = {a: t.contiguous().clone() for a, t in k["model"].items()}
save_file(durum, PAKET / "model.safetensors", metadata={"format": "pt"})

ayar = dict(MIMARI, adim=int(k["adim"]), islenen_token=int(k["islenen"]), parametre=100_000_000,
            sozluk_dosyasi="tokenizer.json", belge_sonu=0)
(PAKET / "config.json").write_text(json.dumps(ayar, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

# Doğrulama: yeni dosyadan yüklenen model, orijinal kayıtla aynı çıktıyı vermeli.
torch.manual_seed(0)
x = torch.randint(1, MIMARI["sozluk"], (2, 64))
a, b = Umay(), Umay()
a.load_state_dict(k["model"])
b.load_state_dict(load_file(PAKET / "model.safetensors"))
a.eval(), b.eval()
with torch.inference_mode():
    fark = (a(x) - b(x)).abs().max().item()
print(f"adım {ayar['adim']:,} • token {ayar['islenen_token']:,} • en büyük çıktı farkı {fark}")
assert fark == 0.0
