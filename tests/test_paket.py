"""Veri ve ağırlık gerektirmeyen testler (CI): mimari, sözlük ve üretim döngüsü.

Çalıştırma: python -m unittest discover -s tests -v
"""
import filecmp
import sys
import unittest
from pathlib import Path

import torch
from tokenizers import Tokenizer

KOK = Path(__file__).resolve().parents[1]
MILYAR = KOK / "runs" / "milyar"
PAKET = KOK / "runs" / "hf" / "umay-100m"
sys.path.insert(0, str(PAKET))

from model import MIMARI, T, V, Umay  # noqa: E402
from uret import uret  # noqa: E402


class TestMimari(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = Umay().eval()

    def test_parametre_sayisi(self):
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 100_000_000)

    def test_mimari(self):
        self.assertEqual(MIMARI, dict(surum="umay05", sozluk=29_584, baglam=1024, boyut=896,
                                      baslik=14, katman=8, ff=3264))

    def test_ortak_gomme(self):
        # Çıkış katmanı ayrı ağırlık taşımaz, giriş gömmesini kullanır.
        self.assertFalse(any("cikis" in a or "head" in a for a in self.model.state_dict()))

    def test_ileri_gecis(self):
        x = torch.randint(1, V, (2, 32))
        with torch.inference_mode():
            y = self.model(x)
        self.assertEqual(tuple(y.shape), (2, 32, V))
        self.assertTrue(torch.isfinite(y).all())

    def test_nedensellik(self):
        # Sonraki tokenlar önceki konumların çıktısını değiştirmemeli.
        x = torch.randint(1, V, (1, 16))
        z = x.clone()
        z[0, 10:] = torch.randint(1, V, (6,))
        with torch.inference_mode():
            fark = (self.model(x)[0, :10] - self.model(z)[0, :10]).abs().max().item()
        self.assertLess(fark, 1e-5)

    def test_paket_model_kopyasi(self):
        # Hugging Face paketindeki model.py eğitim koduyla aynı olmalı.
        self.assertTrue(filecmp.cmp(MILYAR / "model.py", PAKET / "model.py", shallow=False))


class TestSozluk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer.from_file(str(MILYAR / "veri" / "tokenizer.json"))

    def test_boyut(self):
        self.assertEqual(self.tok.get_vocab_size(), V)

    def test_gidis_donus(self):
        for metin in ["Bugün üniversiteye ilk kez gittim.",
                      "Kullanıcı: Türkiye'nin başkenti neresidir?\nUMAY: Ankara.",
                      "Çığ, ağaç, şövalye, ölçü, İstanbul, ıhlamur."]:
            self.assertEqual(self.tok.decode(self.tok.encode(metin).ids), metin)

    def test_turkce_verim(self):
        # Türkçe metin için sözlük karakter başına az token üretmeli.
        metin = "Türkçe doğal dil işleme için sıfırdan eğitilmiş bir sözlük kullanıyoruz."
        self.assertLess(len(self.tok.encode(metin).ids) / len(metin), 0.3)

    def test_paket_sozluk_kopyasi(self):
        p = PAKET / "tokenizer.json"
        if p.exists():
            self.assertTrue(filecmp.cmp(MILYAR / "veri" / "tokenizer.json", p, shallow=False))


class TestUretim(unittest.TestCase):
    def test_uretim_dongusu(self):
        torch.manual_seed(0)
        model = Umay().eval()
        tok = Tokenizer.from_file(str(MILYAR / "veri" / "tokenizer.json"))
        cikti = uret(model, tok, "Kullanıcı: Merhaba\nUMAY:", uzunluk=8, tohum=1)
        self.assertIsInstance(cikti, str)

    def test_baglam_siniri(self):
        self.assertEqual(T, 1024)


if __name__ == "__main__":
    unittest.main()
