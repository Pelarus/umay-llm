"""Proje kökünde python -m unittest runs.analiz.test_analiz -v"""
from pathlib import Path
import tempfile
import unittest

import torch
from .ezber import BAS, DEVAM, icerir, pencereler, ornekler, eslesme, ezber_testi
from .olcum import kelimeler, tekrar, yanit_ayir, bicim_uygun, oran, sohbet
from .rapor import grafik, oku, yaz

BASLIK = "step,train_loss,old_wiki,new_wiki,chat,combined,grad_norm\n"


class GrafikTesti(unittest.TestCase):
    def oku(self, metin):
        with tempfile.TemporaryDirectory() as klasor:
            yol = Path(klasor) / "metrics.csv"
            yol.write_text(metin, encoding="utf8")
            return oku(yol)

    def test_python_ve_tekrar(self):
        rows = self.oku(BASLIK + "1500,,5,5,6,5.4,\n2000,4,4,4,5,4.4,2\n2000,,4,4,5,4.4,\n")
        self.assertEqual(len(rows), 2)
        self.assertNotIn("train_loss", rows[0])
        self.assertEqual(rows[1]["train_loss"], 4)
        self.assertEqual(rows[1]["grad_norm"], 2)
        self.assertEqual(grafik(rows, ["train_loss"], "Kaybı").count("<circle"), 1)

    def test_colab_tek_nokta(self):
        rows = self.oku("1500,5,5,6,5.4\n")
        self.assertEqual(grafik(rows, ["train_loss", "grad_norm"], ""), "")
        html = yaz(dict(ayar={}, kayitlar=[], gecmis={"<test>": rows}))
        self.assertIn("&lt;test&gt;", html)
        self.assertIn("Tek ölçüm", html)
        self.assertEqual(html.count("<circle"), 4)

    def test_boslukta_cizgiyi_kes(self):
        rows = self.oku(BASLIK+"1,2,3,4,5,6,7\n2,,4,5,6,7,\n3,1,3,4,5,6,5\n")
        self.assertIn("M84.00 40.50 M840.00 205.50", grafik(rows, ["train_loss"], ""))

    def test_bozuk_veri(self):
        for s in ["", BASLIK, "5,2,3,4\n", "1,nan,3,4,5\n", "2,3,4,5,6\n1,2,3,4,5\n"]:
            with self.subTest(s=s), self.assertRaises(ValueError):
                self.oku(s)


class EzberTesti(unittest.TestCase):
    def test_sinir_ve_tohum(self):
        x = torch.tensor([2]*39 + [0] + [3]*45 + [0] + [4]*41 + [0])
        a = [list(row) for row in pencereler(x, 7)]
        self.assertEqual(a, [list(row) for row in pencereler(x, 7)])
        self.assertCountEqual(a, [[3]*40, [4]*40])

    def test_kayma(self):
        self.assertFalse(icerir(b"123456", b"23"))
        self.assertTrue(icerir(b"123423", b"23"))

    def test_kontrol_kopya_ele(self):
        x = torch.tensor([2]*40 + [0])
        val = torch.tensor([3]*BAS + [9]*DEVAM + [0])
        with self.assertRaises(ValueError):
            ornekler({"sohbet": (x, val)}, torch.tensor([9]*DEVAM), 1, 0)

    def test_ilk_yanlis(self):
        x = torch.tensor([[1, 2, 3, 4], [2, 2, 2, 2]])
        y = torch.tensor([[1, 0, 3, 4], [2, 2, 2, 2]])
        m = eslesme(x, y)
        self.assertEqual((m["tam"], m["dort"], m["ortalama"]), (1, 1, 2.5))

    def test_nedensel_hizalama(self):
        # Her adımda girdi tokenının bir fazlasını öneren örnek model.
        model = lambda x: torch.nn.functional.one_hot(x + 1, 64).float()
        x = torch.arange(1, BAS+DEVAM+1).unsqueeze(0)
        y = x.clone()
        y[0, BAS] = 1
        sonuc = ezber_testi(model, {"test": {"a": (x, 0), "b": (y, 0)}}, "cpu")["test"]
        self.assertEqual(sonuc["a"]["tam"], 1)
        self.assertEqual(sonuc["b"]["en_uzun"], 0)


class TurkceTesti(unittest.TestCase):
    def test_tekrar(self):
        self.assertEqual(kelimeler("İZMİR, IĞDIR!"), ["izmir", "ığdır"])
        self.assertEqual(tekrar(kelimeler("bir iki üç dört BİR iki üç dört.")), (1, 5))
        self.assertEqual(tekrar([1]*6), (2, 3))
        self.assertEqual(tekrar(["kısa"]), (0, 0))
        self.assertIsNone(oran(0, 0))

    def test_rol(self):
        yanit, rol = yanit_ayir(" İyiyim.\nKullanıcı: Ya sen?\nUMAY: İyiyim.")
        self.assertEqual((yanit, rol), ("İyiyim.", "Kullanıcı"))
        self.assertTrue(bicim_uygun(yanit, rol, False))
        self.assertFalse(bicim_uygun("�", None, True))
        self.assertFalse(bicim_uygun("evet", "UMAY", True))
        self.assertFalse(bicim_uygun("", None, True))
        self.assertFalse(bicim_uygun("yarım", None, False))

    def test_cevaba_soru_karismiyor(self):
        from unittest.mock import patch
        class Tok:
            def decode(self, ids):
                return "Pamuk."
        with patch("runs.analiz.olcum.uret", return_value=([1], True)):
            s = sohbet(None, Tok(), "cpu", 17, 72)
        self.assertEqual(s["baglam"], 1)
        self.assertEqual(s["toplam4"], 0)
        self.assertIsNone(s["bpe_oran"])


if __name__ == "__main__":
    unittest.main()
