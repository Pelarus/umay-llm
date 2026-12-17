from pathlib import Path
import os,json,hashlib,re,sys
os.chdir(Path(__file__).resolve().parent)
os.environ["RAYON_NUM_THREADS"]="4"
import numpy as np
from tokenizers import Tokenizer
base=Path("../v06/veri")
old=Path("../v05/metin")
out=Path("veri")
out.mkdir(exist_ok=True)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
assert sha(base/"tokenizer.json")=="a675881b0253ae4ed9af2c6076027a2c278764f02ea220cca4711e736eb82992"
tok=Tokenizer.from_file(str(base/"tokenizer.json"))
def key(s):return hashlib.sha256(" ".join(s.split()).encode()).digest()[:16]
def hashes(p):
    b=p.read_bytes()
    return {b[i:i+16] for i in range(0,len(b),16)}
bad=re.compile(r"youtube|youtu\.be|yodas|<\||�|\x00|[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?<!\d)(?:\+?90|0)?5\d{2}[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}(?!\d)|\b[1-9]\d{10}\b",re.I)
def decoded(p):
    x=np.memmap(p,mode="r",dtype="<u2")
    i=0
    for j in np.flatnonzero(x==0):
        yield tok.decode(x[i:j].tolist())
        i=j+1
def initial():
    seen=hashes(old/"val.hash")
    for sp in ("train","val"):seen.update(key(s) for s in decoded(base/f"yeni_sohbet_{sp}.bin"))
    return seen
def write(name,stream,seen,limit,group):
    meta=out/(name+".json")
    p=out/(name+".bin")
    h=out/(name+".hash")
    if meta.exists():
        info=json.loads(meta.read_bytes())
        assert sha(p)==info["sha256"] and sha(h)==info["hash"]
        ds=hashes(h)
        assert not seen.intersection(ds)
        seen.update(ds)
        return info["tokens"]
    n=count=0
    buf=[]
    with p.with_suffix(".tmp").open("wb") as w,h.open("wb") as f:
        def flush():
            nonlocal n,count
            ids=[]
            for (d,s),e in zip(buf,tok.encode_batch_fast([s for d,s in buf])):
                if n+len(e.ids)+1>limit:continue
                ids.extend(e.ids);ids.append(0)
                n+=len(e.ids)+1;count+=1;f.write(d)
            w.write(np.asarray(ids,dtype="<u2").tobytes())
            buf.clear()
        for s in stream:
            if len(s)<25 or bad.search(s):continue
            d=key(s)
            if d in seen:continue
            seen.add(d);buf.append((d,s))
            if len(buf)>=128:
                flush()
                if n>=limit-64:break
        if buf:flush()
    p.with_suffix(".tmp").replace(p)
    info=dict(group=group,tokens=n,docs=count,sha256=sha(p),hash=sha(h))
    meta.write_text(json.dumps(info))
    print(name,n,count,flush=True)
    return n
def local():
    seen=initial()
    for group,names,limit in [("bilgi",["dergi","eski","wiki0","wiki1"],200000000),("sohbet",["chat"+str(i) for i in range(2,10)]+["ek2","ek3","ek4"],193775130),("web",["ek1"],400000000)]:
        for name in names:
            if limit<100:break
            with (old/(name+"train.jsonl")).open("rb") as f:
                limit-=write(name,(json.loads(line) for line in f),seen,limit,group)
if __name__=="__main__":local()
