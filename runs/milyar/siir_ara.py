import requests,concurrent.futures as cf
def search(q):
    r=requests.get("https://huggingface.co/api/datasets",params=dict(search=q,limit=60),timeout=20)
    return [d["id"]+" "+",".join(t[8:] for t in d["tags"] if t.startswith("license:")) for d in r.json()]
with cf.ThreadPoolExecutor(8) as pool:
    for ls in pool.map(search,["turkish-poem","turkish_poetry","turkce-siir","şiir","poems-tr","turkishpoem","siirler","türkçe-şiir","turkishpoetry","turkish_poems"]):
        print(*ls[:18],sep="\n")

