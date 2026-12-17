import unittest
import numpy as np
import torch
from umay import durabilir, hedef_adim, islenen, Derlem,ROOT,T,B,OLCUM

class TestDerlem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v=Derlem(ROOT/"veri")

    def test_tur(self):
        v=self.v
        self.assertEqual(v.tur,65105)
        ids=np.concatenate([v.bloklar(i) for i in range(v.tur)])
        np.testing.assert_array_equal(np.sort(ids),np.arange(976563))
        self.assertEqual(len(ids)*T-512,10**9)
        self.assertAlmostEqual(sum(OLCUM.values()),1)

    def test_zorunlu_tur(self):
        v=self.v
        self.assertEqual(hedef_adim(10000,v.tur),65105)
        self.assertEqual(hedef_adim(70000,v.tur),70000)
        self.assertFalse(any(durabilir(i,v.tur,100) for i in range(v.tur)))
        self.assertTrue(durabilir(v.tur,v.tur,6))
        self.assertEqual(islenen(65104,v),999997440)
        self.assertEqual(islenen(65105,v),10**9)
        self.assertEqual(islenen(65106,v),10**9+15360)

    def test_son(self):
        z=self.v.grup(65104)
        self.assertEqual(z.shape,(3,1025))
        self.assertEqual(int((z[:,1:]!=-100).sum()),2560)
        self.assertTrue((z[-1,513:]==-100).all())
        self.assertEqual(z[-1,512],0)
        self.assertTrue(torch.isfinite(torch.nn.functional.cross_entropy(
            torch.zeros(3*1024,2),torch.where(z[:,1:]==-100,-100,1).reshape(-1))))

    def test_devam(self):
        v=self.v
        ilk=v.grup(0)
        a=v.grup(10000)
        self.assertFalse(torch.equal(ilk,v.grup(v.tur)))
        self.assertTrue(torch.equal(a,v.grup(10000)))

    def test_sinir(self):
        v=self.v
        v.bloklar(0)
        for j,end in enumerate(v.sonlar[:-1]):
            block,r=divmod(int(end),T)
            if not r: continue
            i=int(np.flatnonzero(v.sira==block)[0])
            row=v.grup(i//B)[i%B]
            self.assertEqual(int(row[r]),0)
            self.assertEqual(int(row[r+1]),int(v.diziler[j+1][0]))
            self.assertEqual(int(row[r-1]),int(v.diziler[j][-2]))

if __name__=="__main__":
    unittest.main()
