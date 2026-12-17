"""UMAY metinlerini ayırımı değiştirmeden eski 8K BPE'den geri aç."""
from pathlib import Path
import hashlib
import json
import zipfile

import numpy as np
from tokenizers import Tokenizer

BURASI = Path(__file__).resolve().parent
KOK = BURASI.parents[1]
HAM = BURASI / "metin"
EK = BURASI / "ek04"
IMZA = "8e9d604ddd52828f116afd6c98cba967ba4f34b201dc765e2f6159c0fc3d542f"
EK_IMZA = "3a77a786dd21fce7eabf19ba266dde4c2e0b299ffc6d18249c0eac059fd3c5bc"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def json_yaz(p, d):
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes((json.dumps(d, ensure_ascii=False, indent=2) + "\n").encode())
    tmp.replace(p)


def cozumle(tok, dizi, yol):
    if not len(dizi) or int(dizi.max()) >= 8192 or dizi[-1] != 0:
        raise ValueError(yol)
    sonlar = np.flatnonzero(dizi == 0)
    gecici = yol.with_suffix(".tmp")
    i = atilan = 0
    with gecici.open("wb") as f:
        for j in range(0, len(sonlar), 256):
            grup = []
            for son in sonlar[j:j+256]:
                grup.append(dizi[i:son].tolist())
                i = int(son) + 1
            for belge in tok.decode_batch(grup):
                if not belge or "�" in belge or "<|son|>" in belge:
                    atilan += 1
                    continue
                f.write(json.dumps(belge, ensure_ascii=False).encode() + b"\n")
    gecici.replace(yol)
    print(yol.name, len(sonlar) - atilan, "belge, elenen", atilan, flush=True)


def ana(ek=False, kismi=False):
    import torch
    torch.set_num_threads(2)
    HAM.mkdir(exist_ok=True)
    for row in (KOK / "SHA256SUMS").read_text().splitlines():
        dig, name = row.split()
        if sha(KOK / name) != dig:
            raise ValueError(name)
    k = torch.load(KOK / "assets/UMAY_01.pt", weights_only=True, map_location="cpu")
    tok = Tokenizer.from_str(k["tok"])
    if hashlib.sha256((k["tok"] + "\n".join(k["kaynaklar"])).encode()).hexdigest() != IMZA:
        raise ValueError("UMAY 8K sözlüğü yanlış.")
    if ek or kismi:
        if kismi:
            kaynaklar = [json.loads(p.read_bytes()) for p in sorted(EK.glob("ek[0-4].json"))]
        else:
            m = (EK / "meta.json").read_bytes().replace(b"\r\n", b"\n")
            if hashlib.sha256(m).hexdigest() != EK_IMZA or json.loads(m)["imza"] != IMZA:
                raise ValueError("V0.4 derlemi 18.931 adımlık kayda uymuyor.")
            kaynaklar = json.loads(m)["kaynaklar"]
        for r in kaynaklar:
            for split in ("train", "val"):
                key = r["key"] + split
                x = np.memmap(EK / (key + ".bin"), mode="r", dtype="<u2")
                if len(x) != r["tokens"][split]:
                    raise ValueError(key)
                yol = HAM / (key + ".jsonl")
                imza = HAM / (key + ".sha")
                dig = sha(EK / (key + ".bin"))
                if yol.exists() and imza.exists() and imza.read_text() == dig + sha(yol):
                    continue
                cozumle(tok, x, yol)
                imza.write_text(dig + sha(yol))
        if not kismi:
            (HAM / "eski.url.txt").write_bytes(("\n".join(k["kaynaklar"]) + "\n").encode())
            (HAM / "ek04.ok").write_text(EK_IMZA)
        return
    with zipfile.ZipFile(KOK / "assets/UMAY_Derlem.zip") as z:
        if z.read("imza.txt").decode().strip() != IMZA:
            raise ValueError("Eski veri uyuşmuyor.")
        for split in ("val", "train"):
            cozumle(tok, k[split].numpy(), HAM / ("eski" + split + ".jsonl"))
            for i in range(10):
                ad = ("wiki" if i < 2 else "chat") + str(i)
                key = ad + split
                x = np.frombuffer(z.read(key + ".bin"), dtype="<u2")
                if len(x) != json.loads(z.read(ad + ".json"))["tokens"][split]:
                    raise ValueError(key)
                cozumle(tok, x, HAM / (key + ".jsonl"))
                del x
        cozumle(tok, np.frombuffer(z.read("dergi.bin"), dtype="<u2"), HAM / "dergitrain.jsonl")


if __name__ == "__main__":
    import sys
    ana("--ek" in sys.argv, "--kismi" in sys.argv)
