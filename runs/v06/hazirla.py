from pathlib import Path
import os, json, hashlib, re, shutil, collections
os.environ.setdefault("RAYON_NUM_THREADS","4")
import numpy as np
from tokenizers import Tokenizer
from indir import SOURCES
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
OLD=ROOT.parent/"v05"
OUT=ROOT/"veri"
EXPECTED={
"train.jsonl":"4e11cb6e311b355235a8b3174ecc3c6569d48e32f487bb199853035b7389047f",
"validation.jsonl":"3fbab155a66359f9bb32278cd0e638d5bea37a274ed06a1c24a4220c7bba5962",
"data.json":"f1aed098ae68849a66075220c7aae09971e0193371937c0f35433b2afd9d2f64",
"train-00000-of-00001.parquet":"87930b3eb384fff16980d8efabe62b7da6630c917d4d68ba68a134af3b1abdfa"}
def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def digest(s):
    return hashlib.sha256(" ".join(s.split()).encode()).digest()[:16]
def rows():
    for split,name in [("val","validation"),("train","train")]:
        with open(f"ham/gunluk/{name}.jsonl","rb") as f:
            for line in f: yield "gunluk",split,json.loads(line)["messages"]
    for batch in pq.ParquetFile(next(Path("ham/chat").glob("*.parquet"))).iter_batches(512):
        for r in batch.to_pylist():
            if not r.get("thinking"): yield "chat",None,r["messages"]
    for r in json.loads(Path("ham/alpaca/data.json").read_bytes()):
        question=(r["instruction"].strip()+"\n"+(r["input"] or "").strip()).strip()
        yield "alpaca",None,[dict(role="user",content=question),dict(role="assistant",content=r["output"])]
reject=re.compile(r"youtube|youtu\.be|yodas|<\||</?think|https?://|www\.|@|�|\d(?:[ ().+-]*\d){9}|marul ai|yedikule|\x00",re.I)
def clean(messages):
    parts=[]
    for msg in messages:
        if msg["role"]=="system": continue
        s=(msg.get("content") or "").strip()
        if not s or msg.get("tool_calls") or msg["role"]!=("user","assistant")[len(parts)%2] or reject.search(s): return
        parts.append(("Kullanıcı: ","UMAY: ")[len(parts)%2]+s)
    s="\n".join(parts)
    if len(parts)%2==0 and 32<=len(s)<=16000 and re.search("[çğıöşüÇĞİÖŞÜ]",s.replace("Kullanıcı: ","")): return s

def main():
    OUT.mkdir(exist_ok=True)
    shutil.copytree(OLD/"veri/atif",OUT/"atif",ignore=shutil.ignore_patterns("youtube.json","videolar.jsonl"),dirs_exist_ok=True)
    for k in SOURCES:
        shutil.copyfile(Path("ham")/k/"README.md",OUT/"atif"/(k+".md"))
    old=json.loads((OLD/"veri/meta.json").read_bytes())
    for k,(_,_,files) in SOURCES.items():
        for f in files:
            p=Path("ham")/k/Path(f).name
            if sha(p)!=EXPECTED[p.name]: raise ValueError(p)
    seen=set()
    for name in ("bpe","temel","ek","val"):
        b=(OLD/f"metin/{name}.hash").read_bytes()
        seen.update(b[i:i+16] for i in range(0,len(b),16))
    prompts={}
    for p in (OLD/"metin").glob("*val.jsonl"):
        if p.stem.startswith(("chat","ek2","ek3","ek4")):
            with p.open("rb") as f:
                for line in f: prompts[digest(json.loads(line).split("\nUMAY:")[0])]="old"
    for p in (OLD/"metin").glob("*train.jsonl"):
        if p.stem.startswith(("chat","ek2","ek3","ek4")):
            with p.open("rb") as f:
                for line in f:
                    s=json.loads(line)
                    seen.add(digest(s))
                    prompts[digest(s.split("\nUMAY:")[0])]="old"
    docs={"train":[],"val":[]}
    counts={k:collections.Counter() for k in SOURCES}
    for k,split,m in rows():
        c=counts[k]
        s=clean(m)
        if not s: c["filtre"]+=1; continue
        d=digest(s)
        q=digest(s.split("\nUMAY:")[0])
        split=split or ("val" if int.from_bytes(q[:4],"big")%100==0 else "train")
        if d in seen or prompts.get(q,split)!=split:
            c["tekrar_veya_soru_cakismasi"]+=1
            continue
        seen.add(d)
        prompts[q]=split
        docs[split].append((k,s))
        c[split]+=1
    tokfile=OLD/"veri/tokenizer.json"
    if sha(tokfile)!=old["tokenizer"]: raise ValueError("Sözlük")
    shutil.copyfile(tokfile,OUT/tokfile.name)
    tok=Tokenizer.from_file(str(tokfile))
    meta=dict(surum=6,V=29584,T=1024,tokenizer=sha(tokfile),kaynaklar=SOURCES,ham_sha256=EXPECTED,sayim=counts)
    for split,data in docs.items():
        meta[split]={}
        for key,info in old[split].items():
            if key not in {"metin","sohbet","wiki","chat","eski","ek_metin","ek_chat"}: continue
            p=OUT/info["dosya"]
            shutil.copyfile(OLD/"veri"/p.name,p)
            if sha(p)!=info["sha256"]: raise ValueError(p)
            meta[split][key]=info
        p=OUT/f"yeni_sohbet_{split}.bin"
        nums=collections.Counter()
        with p.open("wb") as w:
            for i in range(0,len(data),128):
                group=data[i:i+128]
                for (k,s),enc in zip(group,tok.encode_batch_fast([s for k,s in group])):
                    x=np.asarray(enc.ids+[0],dtype="<u2")
                    if x.max()>=29584 or (x[:-1]==0).any(): raise ValueError(k)
                    w.write(x.tobytes())
                    nums[k]+=len(x)
        meta[split]["yeni_sohbet"]=dict(dosya=p.name,tokens=sum(nums.values()),sha256=sha(p),kaynak=nums)
        total=sum(v["tokens"] for v in meta[split].values())
        meta["egitim" if split=="train" else "dogrulama"]=total
        print(split,total,nums,flush=True)
    print(counts)
    (OUT/"meta.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__": main()

