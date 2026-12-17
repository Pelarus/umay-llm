from derle import *
from collections import Counter
import shutil
def allmeta():
    return {p.stem:json.loads(p.read_bytes()) for p in sorted(out.glob("*.json")) if p.stem not in ("meta","tokenizer")}
def trim(name,excess):
    if not excess:return
    assert 0<excess<100000
    p=out/(name+".bin")
    hp=p.with_suffix(".hash")
    h=hp.read_bytes()
    x=np.memmap(p,mode="r",dtype="<u2")
    ends=np.flatnonzero(x==0)+1
    sizes=np.diff(ends,prepend=0)
    bysize={}
    used=set()
    for i,size in enumerate(sizes):
        size=int(size)
        if excess-size in bysize:
            used={i,bysize[excess-size]}
            break
        bysize[size]=i
        if size<excess-6000 and i>1000:
            used.add(i)
    if not used or sum(sizes[i] for i in used)!=excess:
        used=set()
        left=excess
        for i in range(len(sizes)-1,5000,-1):
            if left<=6000:break
            if sizes[i]<left-1000:
                used.add(i);left-=int(sizes[i])
        bysize={}
        for i,size in enumerate(sizes[:5000]):
            if left-int(size) in bysize:
                used.update([i,bysize[left-int(size)]])
                break
            bysize[int(size)]=i
    assert sum(sizes[i] for i in used)==excess
    with p.with_suffix(".cut").open("wb") as w,hp.with_suffix(".hcut").open("wb") as f:
        j=0
        for i in sorted(used)+[len(ends)]:
            x[ends[j-1] if j else 0:ends[i-1] if i else 0].tofile(w)
            f.write(h[16*j:16*i])
            j=i+1
    del x
    p.with_suffix(".cut").replace(p)
    hp.with_suffix(".hcut").replace(hp)
    info=allmeta()[name]
    info.update(tokens=info["tokens"]-excess,docs=len(ends)-len(used),sha256=sha(p),hash=sha(hp))
    p.with_suffix(".json").write_text(json.dumps(info))
def package():
    m=json.loads((base/"meta.json").read_bytes())
    n=sum(v["tokens"] for v in allmeta().values())+m["train"]["yeni_sohbet"]["tokens"]
    if n<10**9:raise ValueError(f"Eksik {10**9-n}")
    trim("web_yeni",n-10**9)
    shutil.copyfile(base/"tokenizer.json",out/"tokenizer.json")
    shutil.copytree(base/"atif",out/"atif",dirs_exist_ok=True)
    for p in Path("ham").glob("kart*.md"):shutil.copyfile(p,out/"atif"/p.name)
    for file in ("tiny.json","kitaplar.jsonl"):
        shutil.copyfile(Path("ham")/file,out/"atif"/file)
    shutil.copyfile("kaynak.json",out/"atif/kaynak.json")
    shutil.copyfile(base/"meta.json",out/"atif/v06.json")
    train=allmeta()
    for k,v in train.items():v["dosya"]=k+".bin"
    for v in [*m["val"].values(),m["train"]["yeni_sohbet"]]:
        shutil.copyfile(base/v["dosya"],out/v["dosya"])
    train["yeni_sohbet"]=dict(m["train"]["yeni_sohbet"],group="sohbet")
    groups=Counter()
    for v in train.values():groups[v["group"]]+=v["tokens"]
    meta=dict(egitim=sum(groups.values()),dogrulama=m["dogrulama"],train=train,val=m["val"],gruplar=groups,V=29584,T=1024,tokenizer=m["tokenizer"])
    (out/"meta.json").write_text(json.dumps(meta,indent=2))
    print(groups,flush=True)
def check():
    m=json.loads((out/"meta.json").read_bytes())
    assert sha(out/"tokenizer.json")==m["tokenizer"]==sha(base/"tokenizer.json")
    assert sum(v["tokens"] for v in m["train"].values())==m["egitim"]==10**9
    assert sum(v["tokens"] for v in m["val"].values())==m["dogrulama"]
    seen=initial()
    files=set()
    for split in ["train","val"]:
        for name,v in m[split].items():
            p=out/v["dosya"]
            assert p not in files and "youtube" not in name and sha(p)==v["sha256"],name
            files.add(p)
            x=np.memmap(p,mode="r",dtype="<u2")
            assert len(x)==v["tokens"] and x.max()<29584 and x[-1]==0,name
            if "hash" in v:
                h=p.with_suffix(".hash")
                ds=hashes(h)
                assert sha(h)==v["hash"] and len(ds)==v["docs"]==np.count_nonzero(x==0) and not seen.intersection(ds),name
                seen.update(ds)
    assert files==set(out.glob("*.bin"))
    print("OK",m["egitim"],m["dogrulama"],len(files),flush=True)
if __name__=="__main__":
    if "--check" not in sys.argv:package()
    check()

