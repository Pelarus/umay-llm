"""UMAY V0.4 ek derlemini hazırla.

Kaynakları sabit Hugging Face revizyonlarından indirir. UMAY_03 defterindeki temizleme,
kişisel veri maskeleme, tekrar ayıklama (eski derlemin hash'leri dahil) ve hash tabanlı
%1 doğrulama ayrımını aynen uygular. Sözlük kayıttaki 8.192'lik BPE'dir, yeni sözlük yok.
Yarıda kalırsa aynı komutla kaldığı kaynaktan devam eder.

python ek_hazirla.py --kayit son.pt --derlem UMAY_Derlem.zip --out ek04 --tmp indirme
"""

import argparse, collections, gzip, hashlib, json, os, re, time, zipfile
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import requests
import torch
from tokenizers import Tokenizer

M = 1_000_000
HF = "https://huggingface.co/datasets/{repo}/resolve/{sha}/{f}"
FW = "000_0000{}.parquet"
# key, tür, repo, revizyon, dosyalar, biçim, eğitim token sınırı, lisans
KAYNAKLAR = [
    ("ek0", "metin", "wikimedia/wikisource", "f31a033f5f3d2107b3e864e578710df104a00baa",
     ["20231201.tr/train-00000-of-00001.parquet"], "metin", None, "CC BY-SA 3.0 / GFDL"),
    ("ek1", "metin", "HuggingFaceFW/fineweb-2", "af9c13333eb981300149d5ca60a8e9d659b276b9",
     ["data/tur_Latn/train/" + FW.format(i) for i in range(3)], "web", 190 * M, "ODC-By 1.0"),
    ("ek2", "sohbet", "serhatkagans/turkish-chat-sft-v3", "e53f32ef4b6fa8be987c2f5dc462a2466586112f",
     ["data/train-00000-of-00001.parquet"], "mesaj", None, "Apache 2.0"),
    ("ek3", "sohbet", "Aykanugur157/tr-wiki-qa", "24bf8d8c5551dc7ccfe729e0eaa815ce332d260e",
     ["data/train.parquet"], "soru", None, "CC BY-SA 4.0"),
    ("ek4", "sohbet", "malhajar/OpenOrca-tr", "e15f1876b52e85b229a3fedcd2091ce1e26ca787",
     None, "orca", 70 * M, "MIT"),
]

tr = re.compile("[çğıöşüÇĞİÖŞÜ]")
pii = re.compile(
    r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}|(?<!\d)(?:\+?90|0)?5\d{2}[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}(?!\d)|\b[1-9]\d{10}\b"
)
uzun_sayi = re.compile(r"(?<!\d)\d[\d -]{8,}\d(?!\d)")
kimlik = re.compile(r"(?i)gsm|t\.?\s?c\.? kimlik|iddianame|sanık|şüpheli")
YASAK = ("<think", "yedikule", "marul ai", "<|", "`" * 3)


def indir(url, p):
    if p.is_file():
        return
    print("İndiriliyor", url, flush=True)
    for tur in range(4):
        try:
            with requests.get(url, stream=True, timeout=(25, 120)) as r:
                r.raise_for_status()
                with p.with_suffix(".part").open("wb") as h:
                    for b in r.iter_content(4 * 1024 * 1024):
                        h.write(b)
            p.with_suffix(".part").replace(p)
            return
        except requests.RequestException:
            if tur == 3:
                raise
            time.sleep(10 * (tur + 1))


def orca_dosyalari(sha):
    r = requests.get(
        f"https://huggingface.co/api/datasets/malhajar/OpenOrca-tr/tree/{sha}/data", timeout=60
    )
    r.raise_for_status()
    return sorted("data/" + x["path"].split("/")[-1] for x in r.json() if x["path"].endswith(".parquet"))


def satirlar(p):
    for batch in pq.ParquetFile(p).iter_batches(512):
        yield from batch.to_pylist()


def sohbet(mesajlar):
    lines = []
    for m in mesajlar:
        if m["role"] == "system":
            continue
        s = (m.get("content") or "").strip()
        if (
            m["role"] != ("user", "assistant")[len(lines) % 2]
            or m.get("tool_calls")
            or not s
            or any(k in s.lower() for k in YASAK)
        ):
            return ""
        lines.append(("Kullanıcı: ", "UMAY: ")[len(lines) % 2] + s)
    return "\n".join(lines) if len(lines) % 2 == 0 else ""


def web_iyi(s):
    # Web metni için ek eleme: menü/liste yığınları ve bağlantı dolu sayfalar.
    satir = [x for x in s.splitlines() if x.strip()]
    if not satir or s.count("http") > 3:
        return False
    if sum(len(x) < 30 for x in satir) / len(satir) > 0.5:
        return False
    return sum(c.isalpha() or c.isspace() for c in s) / len(s) > 0.85


def metne(bicim, r):
    if bicim == "metin":
        return r["text"].strip()
    if bicim == "web":
        s = r["text"].strip()
        return s if web_iyi(s) else ""
    if bicim == "mesaj":
        return "" if r.get("thinking") else sohbet(r["messages"])
    if bicim == "soru":
        return sohbet([dict(role="user", content=r["question"]), dict(role="assistant", content=r["answer"])])
    if bicim == "orca":
        return sohbet(
            [dict(role="user", content=r["question-turkish"]), dict(role="assistant", content=r["response-turkish"])]
        )


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--kayit", type=Path, required=True)
    a.add_argument("--derlem", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--tmp", type=Path, required=True)
    a.add_argument("--sil", action="store_true", help="İşlenen ham dosyayı sil")
    a.add_argument("--sadece", nargs="*", help="Yalnızca bu anahtarlar (deneme için)")
    args = a.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.tmp.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("RAYON_NUM_THREADS", "4")

    kayit = torch.load(args.kayit, map_location="cpu", weights_only=True)
    tok = Tokenizer.from_str(kayit["tok"])
    assert tok.get_vocab_size() == 8192 and tok.token_to_id("<|son|>") == 0
    imza = hashlib.sha256((kayit["tok"] + "\n".join(kayit["kaynaklar"])).encode()).hexdigest()
    del kayit
    seen = set()
    with zipfile.ZipFile(args.derlem) as z:
        if z.read("imza.txt").decode().strip() != imza:
            raise ValueError("Kayıt ve derlem sözlüğü uyuşmuyor.")
        for n in z.namelist():
            if n.endswith(".hash"):
                seen.update(z.read(n).decode().split())
    print("Eski derlem hash", len(seen), flush=True)

    meta = []
    for key, tur, repo, sha, dosyalar, bicim, sinir, lisans in KAYNAKLAR:
        if args.sadece and key not in args.sadece:
            continue
        status = args.out / (key + ".json")
        if status.exists():
            m = json.loads(status.read_text())
            if all((args.out / (key + k + ".bin")).stat().st_size == v * 2 for k, v in m["tokens"].items()):
                seen.update((args.out / (key + ".hash")).read_text().split())
                meta.append(m)
                print("Hazır", key, m["tokens"], flush=True)
                continue
        dosyalar = dosyalar or orca_dosyalari(sha)
        say = collections.Counter()
        nums = {"train": 0, "val": 0}
        kullanilan = []
        buf = []
        with (args.out / (key + ".hash")).open("w") as hashes, (args.out / (key + "train.bin")).open(
            "wb"
        ) as fa, (args.out / (key + "val.bin")).open("wb") as fb:

            def yaz():
                vals = {"train": [], "val": []}
                for (k, _), e in zip(buf, tok.encode_batch_fast([s for _, s in buf])):
                    vals[k].extend(e.ids)
                    vals[k].append(0)
                for k, fp in (("train", fa), ("val", fb)):
                    nums[k] += len(vals[k])
                    fp.write(np.asarray(vals[k], dtype="<u2").tobytes())
                buf.clear()

            for f in dosyalar:
                if sinir and nums["train"] >= sinir:
                    break
                p = args.tmp / (repo.replace("/", "_") + "_" + f.replace("/", "_"))
                indir(HF.format(repo=repo, sha=sha, f=f), p)
                kullanilan.append(f)
                for r in satirlar(p):
                    s = metne(bicim, r)
                    if len(s) < (180 if tur == "metin" else 32) or not tr.search(s) or "�" in s or "<|son|>" in s:
                        say["filtre"] += 1
                        continue
                    sayilar = [x for x in uzun_sayi.findall(s) if sum(c.isdigit() for c in x) >= 10]
                    if len(sayilar) > 2 or (sayilar and kimlik.search(s)):
                        say["kisisel"] += 1
                        continue
                    s = pii.sub("[gizlendi]", s)
                    s = uzun_sayi.sub(lambda x: "[gizlendi]" if sum(c.isdigit() for c in x.group()) >= 10 else x.group(), s)
                    dig = hashlib.sha256(" ".join(s.split()).encode()).hexdigest()[:32]
                    if dig in seen:
                        say["tekrar"] += 1
                        continue
                    seen.add(dig)
                    print(dig, file=hashes)
                    k = "val" if int(dig[:8], 16) % 100 == 0 else "train"
                    say[k] += 1
                    buf.append((k, s))
                    if len(buf) >= 512:
                        yaz()
                        if sinir and nums["train"] >= sinir:
                            break
                    if sum(say.values()) % 200000 == 0:
                        print(key, dict(say), nums, flush=True)
                if buf:
                    yaz()
                if args.sil:
                    p.unlink()
        m = dict(key=key, tur=tur, repo=repo, revision=sha, files=kullanilan, lisans=lisans,
                 counts=dict(say), tokens=nums)
        status.write_text(json.dumps(m, ensure_ascii=False))
        meta.append(m)
        print(key, dict(say), nums, flush=True)

    toplam = sum(m["tokens"]["train"] for m in meta)
    (args.out / "meta.json").write_text(
        json.dumps(dict(imza=imza, kaynaklar=meta, egitim_token=toplam), ensure_ascii=False, indent=1)
    )
    print("Ek eğitim token", toplam, flush=True)


if __name__ == "__main__":
    main()
