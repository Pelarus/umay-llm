from edebiyat import *
import pyarrow.parquet as pq
def readmeta():
    return {p.stem:json.loads(p.read_bytes()) for p in sorted(out.glob("*.json")) if p.stem not in ("meta","tokenizer")}
def web():
    footer=ham/"8_0_4832474196"
    pf=pq.ParquetFile(wait(ham/"8_0"),metadata=pq.read_metadata(footer))
    noise=("bahis|casino|kupon kodu|sepete ekle|kargo bedava|hemen satın al|pornografi|porno|escort|iddaa|bahis siteleri|çerezleri kabul|iddianame|şüpheli|sanık|kimlik no|iletişim bilgileri|<div|<html|<script|üyelik sözleşmesi").split("|")
    tr=re.compile("[ğşçıİöü]")
    for batch in pf.iter_batches(512,row_groups=list(range(900)),columns=["text","url","language_score"],use_threads=False):
        for r in batch.to_pylist():
            s=r["text"].strip()
            if not 450<=len(s)<32000 or r["language_score"]<.85 or not tr.search(s):continue
            if any(x in r["url"].lower() for x in ("youtu","wikipedia.org","wikisource.org","yodas")):continue
            low=s.lower()
            if s.count("http")>1 or any(w in low for w in noise) or s.count("\n")>len(s)/42:continue
            if len(set(s.split()))<len(s.split())*.29 or sum(c.isalpha() or c.isspace() for c in s)<len(s)*.88:continue
            yield s
def orca(j,questions):
    pf=pq.ParquetFile(wait(ham/f"7_{j}"))
    for batch in pf.iter_batches(512,columns=["question-turkish","response-turkish"]):
        for r in batch.to_pylist():
            q=(r["question-turkish"] or "").strip()
            a=(r["response-turkish"] or "").strip()
            if not q or not a:continue
            s="Kullanıcı: "+q+"\nUMAY: "+a
            if not 50<len(s)<18000 or not re.search("[çışüöğ]",q+a) or re.search(r"(?i)https?://|<think|\x60{3}|<html|marul ai|yedikule|as an ai",s):continue
            k=key("Kullanıcı: "+q)
            if k in questions:continue
            questions.add(k)
            yield s
def select_web(seen,target):
    root=Path("aday")
    info=json.loads(wait(root/"web.json").read_bytes())
    p=root/"web.bin"
    hp=p.with_suffix(".hash")
    assert sha(p)==info["sha256"] and sha(hp)==info["hash"]
    x=np.memmap(p,mode="r",dtype="<u2")
    h=hp.read_bytes()
    dest=out/"web_yeni.bin"
    hashes_file=dest.with_suffix(".hash")
    n=docs=start=0
    with dest.open("wb") as w,hashes_file.open("wb") as f:
        for i,end in enumerate(np.flatnonzero(x==0)+1):
            end=int(end)
            dig=h[i*16:i*16+16]
            if dig not in seen:
                w.write(x[start:end].tobytes())
                f.write(dig)
                docs+=1
                n+=end-start
                if n>=target:break
            start=end
    dest.with_suffix(".json").write_text(json.dumps(dict(group="web",tokens=n,docs=docs,sha256=sha(dest),hash=sha(hashes_file))))
    if n<target-50000:
        seen.update(hashes(hashes_file))
        n+=write("web_ek",web(),seen,target-n,"web")
    return n
def extra():
    wait(out/"ek1.json")
    wait(out/"roman.json")
    seen=initial()
    m=readmeta()
    for name,info in m.items():
        if name.startswith(("orca","web_yeni","web_ek")):continue
        ds=hashes(out/(name+".hash"))
        if not seen.isdisjoint(ds):raise ValueError(name)
        seen.update(ds)
    questions=set()
    for name in ["chat","ek_chat","yeni_sohbet"]:
        questions.update(key(s.split("\nUMAY:")[0]) for s in decoded(base/(name+"_val.bin")))
    def total(g=None):return sum(v["tokens"] for k,v in m.items() if (not g or v["group"]==g) and not k.startswith(("orca","web_yeni","web_ek")))
    chat=total("sohbet")+6224870
    start=chat
    for j in (2,3,4):
        if chat>=199999900:break
        chat+=write("orca"+str(j),orca(j,questions),seen,200000000-chat,"sohbet")
    missing=1000000000-total()-6224870-(chat-start)
    print("web hedef",missing,flush=True)
    webn=select_web(seen,missing+50000)
    print("kalan",missing-webn,flush=True)
if __name__=="__main__":extra()


