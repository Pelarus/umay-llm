import requests, concurrent.futures as cf,json
repos="""beratcmn/turkish-poems-cleaned aliarda/Turkish-Poems-19K denyser/Turkish_Books veripazari/turkish-book-dataset ezfiez/turkish_novel umutphp/masallar ceyyyh/turkce_masallar_extended malhajar/OpenOrca-tr HuggingFaceFW/fineweb-2 barandinho/turkish-short-stories AbraMuhara/TurkishBookAgeDataset""".split()
def info(repo):
    r=requests.get("https://huggingface.co/api/datasets/"+repo+"?blobs=true",timeout=30).json()
    return dict(repo=repo,rev=r["sha"],lic=r.get("cardData",{}).get("license"),files=[f for f in r["siblings"] if "fineweb" not in repo or "tur_Latn/train/000_00001." in f["rfilename"]])
with cf.ThreadPoolExecutor(6) as pool:
    data=list(pool.map(info,repos))
    open("kaynak.json","w").write(json.dumps(data,indent=2))
    for i,d in enumerate(data):
        print(i,d["repo"],len(d["files"]),[(p["rfilename"],p["size"]) for p in d["files"] if p["size"]>10000][:4])
