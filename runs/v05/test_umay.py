"""UMAY 100M yerel veri, örnekleme ve model kontrolleri."""
import json
import unittest

import numpy as np
import torch
from umay import B, T, V, ROOT, KARISIM, MIMARI, Umay, Derlem, uyum


class VeriTesti(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.veri = Derlem(ROOT / "veri")

    def test_video_ayrimi(self):
        kimlikler = set()
        adet = {"train": 0, "val": 0}
        with (ROOT / "veri/atif/videolar.jsonl").open("rb") as f:
            for satir in f:
                d = json.loads(satir)
                self.assertNotIn(d["id"], kimlikler)
                self.assertEqual(adet[d["split"]], d["satir"])
                adet[d["split"]] += d["adet"]
                kimlikler.add(d["id"])
        meta = json.loads((ROOT / "veri/atif/youtube.json").read_bytes())
        for ad, n in adet.items():
            self.assertEqual(n, meta["sayim"][ad])

    def test_sayim_ve_tur(self):
        v = self.veri
        self.assertEqual(B % 5, 0)
        self.assertGreaterEqual(v.blok, 10000 * (B//5))
        for ad, agirlik in KARISIM.items():
            n = len(v.train[ad]) // T
            self.assertEqual(n, v.blok * agirlik)
            sira = np.fromiter(v.sec(ad, 0, n), dtype=int)
            np.testing.assert_array_equal(np.sort(sira), np.arange(n))
            gecis = list(v.sec(ad, n-2, 5))
            self.assertEqual(gecis[:2], sira[-2:].tolist())
            self.assertEqual(gecis[2:], list(v.sec(ad, n, 3)))

    def test_karisim_devam(self):
        v = self.veri
        for adim in (0, 1, 499, 9999, v.blok//(B//5), 999999):
            z = v.grup(adim)
            self.assertEqual(z.shape, (B, T+1))
            i = 0
            for ad, agirlik in KARISIM.items():
                adet = B//5 * agirlik
                for j in v.sec(ad, adim*adet, adet):
                    bas = int(j)*T
                    np.testing.assert_array_equal(z[i, 1:].numpy(), v.train[ad][bas:bas+T])
                    i += 1
            self.assertEqual(i, B)
            v.siralar.clear()
            self.assertTrue(torch.equal(z, v.grup(adim)))

    def test_sozluk_ve_kayit(self):
        v = self.veri
        s = "Kullanıcı: İğde ağacını gördün mü? 🌳\nUMAY: Evet, gördüm."
        self.assertEqual(v.tok.decode(v.tok.encode(s).ids), s)
        k = dict(mimari=MIMARI, derlem=v.imza, tok=v.tok.to_str(), adim=0, batch=B)
        uyum(k, v)
        for alan, yanlis in (("derlem", "v04"), ("mimari", {}), ("tok", ""), ("batch", 16)):
            with self.assertRaises(ValueError):
                uyum({**k, alan: yanlis}, v)
        with self.assertRaises(ValueError):
            uyum({"adim": 18931}, v)

    @torch.inference_mode()
    def test_nedensellik(self):
        torch.set_num_threads(3)
        m = Umay().eval()
        self.assertEqual(sum(p.numel() for p in m.parameters()), 100_000_000)
        x = torch.randint(V, (1, 16))
        y = x.clone()
        y[:, 8:] = (y[:, 8:] + 1) % V
        torch.testing.assert_close(m(x)[:, :8], m(y)[:, :8])


if __name__ == "__main__":
    unittest.main()
