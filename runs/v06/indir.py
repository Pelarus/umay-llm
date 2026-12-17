from pathlib import Path
import requests, hashlib, concurrent.futures
SOURCES = {
"chat": ("serhatkagans/turkish-chat-sft-v4","52a33d3f8b720630d76294de8001db107b304bdf",["data/train-00000-of-00001.parquet"]),
"alpaca": ("TFLai/Turkish-Alpaca","90f95895618a12d28ba99e9bff0c211920d488ec",["data.json"]),
"gunluk": ("3nesdeniz/turkish-daily-dialogues-5k","ed5f958a1e0d115c74f74e5cdde692ec80e594c0",["data/train.jsonl","data/validation.jsonl"])}
def indir(k):
    repo,rev,files=SOURCES[k]
    root=Path("ham")/k
    root.mkdir(exist_ok=True,parents=True)
    for f in files+["README.md"]:
        p=root/Path(f).name
        if p.exists(): continue
        with requests.get(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{f}",stream=True,timeout=60) as r:
            if r.status_code!=200: raise ValueError(k,f,r.status_code)
            with p.with_suffix(".part").open("wb") as w:
                for b in r.iter_content(1048576): w.write(b)
        p.with_suffix(".part").replace(p)
        print(p,p.stat().st_size,flush=True)
if __name__=="__main__":
    with concurrent.futures.ThreadPoolExecutor(3) as pool: list(pool.map(indir,SOURCES))
