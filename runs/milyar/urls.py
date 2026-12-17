import json,requests,concurrent.futures as cf
D=json.load(open("kaynak.json"))
def url(i,f):
    return "https://huggingface.co/datasets/"+D[i]["repo"]+"/resolve/"+D[i]["rev"]+"/"+f
def test(i):
    try:
        f=next(p for p in D[i]["files"] if p['size']>10000)
        with requests.get(url(i,f["rfilename"]),headers={"Range":"bytes=0-2047"},stream=True,timeout=18) as r:
            print(i,r.status_code,r.headers.get("Content-Range"),next(r.iter_content(400)).decode(errors="ignore")[:200] if not f["rfilename"].endswith("parquet") else "",flush=True)
    except Exception as e:print(i,type(e))
if __name__=="__main__":
    with cf.ThreadPoolExecutor(8) as pool:list(pool.map(test,[0,1,2,4,5,6,7,8]))
