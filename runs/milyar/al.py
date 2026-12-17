from urls import *
from pathlib import Path
import time,hashlib,sys
ham=Path("ham")
ham.mkdir(exist_ok=True)
def file(i,j=0):
    return [f for f in D[i]["files"] if f["size"]>10000][j]
def path(i,j=0):return ham/f"{i}_{j}"
def part(i,j,a,b):
    f=file(i,j)
    p=ham/f"{i}_{j}_{a}"
    if p.exists() and p.stat().st_size==b-a:return p
    for attempt in range(7):
        try:
            r=requests.get(url(i,f["rfilename"]),headers={"Range":f"bytes={a}-{b-1}"},timeout=(15,65))
            if r.status_code==206 and len(r.content)==b-a and r.headers["Content-Range"].startswith(f"bytes {a}-"):
                p.write_bytes(r.content)
                return p
            print("http",i,a,r.status_code,len(r.content),flush=True)
        except requests.RequestException as e: print(i,a,type(e).__name__,flush=True)
        time.sleep(2**attempt)
    raise RuntimeError((i,j,a,b))
def fetch(i,j=0,limit=None):
    f=file(i,j)
    n=min(limit or f["size"],f["size"])
    target=path(i,j)
    if target.exists() and target.stat().st_size==n:return
    step=4*1024**2
    with cf.ThreadPoolExecutor(6) as pool:
        parts=list(pool.map(lambda a:part(i,j,a,min(n,a+step)),range(0,n,step)))
    tmp=target.with_suffix(".tmp")
    with tmp.open("wb") as w:
        for p in parts:w.write(p.read_bytes())
    if n==f["size"]:
        with tmp.open("rb") as h:
            if "lfs" in f:assert hashlib.file_digest(h,"sha256").hexdigest()==f["lfs"]["sha256"]
            else:assert hashlib.sha1(f"blob {n}\0".encode()+h.read()).hexdigest()==f["blobId"]
    tmp.replace(target)
    for p in parts:p.unlink()
    print(i,j,n,flush=True)
if __name__=="__main__":
    for spec in sys.argv[1:]:
        fetch(*map(int,spec.split(",")))
