import derle as d
from derle import *
import csv,time
ham=Path("ham")
d.bad=re.compile(r"youtube|youtu\.be|yodas|<\||�|\x00|@|(?<!\d)(?:\+?90|0)?5\d{2}[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}(?!\d)|\b[1-9]\d{10}\b",re.I)
def wait(p):
    while not p.exists(): time.sleep(5)
    return p
def poetry():
    seen=set()
    for r in json.loads((ham/"0_0").read_bytes()):
        s=r["poem"].strip()
        k=key(s)
        if k in seen or len(s)<45:continue
        seen.add(k)
        yield r["title"].strip()+"\n"+r["poet"].strip()+"\n\n"+s
def tales():
    for r in json.loads((ham/"5_0").read_bytes()):yield r["text"].strip()
    with (ham/"6_0").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            if len(r["story"])>=160:yield r["story"].strip()
def novels():
    with wait(ham/"4_0").open("rb") as f:
        for line in f:
            s=json.loads(line)["text"].strip()
            if len(s)<450 or len(s)>70000 or len(s.split())<90 or s.count("http") or re.search(r"(?i)porno|erotik|cinsel|tecavüz|penis|vajina|orgazm|seks\b|çevirmen notu|patreon|discord",s):continue
            if not re.search("[çğıöşü]",s):continue
            yield s
def tiny():
    import pyarrow.parquet as pq
    for b in pq.ParquetFile(wait(ham/"11_0")).iter_batches(1024):
        for r in b.to_pylist():
            s=r["text"].strip()
            if 300<len(s)<6000 and re.search("[çğıöşü]",s) and "http" not in s and len(set(s.split()))>.35*len(s.split()):yield s
def prep():
    seen=initial()
    n=write("siir",poetry(),seen,30000000,"siir")
    n+=write("masal",tales(),seen,20000000,"masal")
    for group,limit in [("deneme",50000000),("oyku",100000000)]:
        with wait(ham/(group+".jsonl")).open("rb") as f:
            n+=write(group,(json.loads(line) for line in f),seen,limit,group)
    n+=write("kisa_oyku",tiny(),seen,60000000,"oyku")
    n+=write("roman",novels(),seen,200000000-n,"roman")
    print("edebiyat",n,flush=True)
if __name__=="__main__":prep()
