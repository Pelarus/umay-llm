from al import *
repo="umarigan/tinystories_tr"
rev="bd47d6da00f0900543f94e44cdee3557eb840c9a"
r=requests.get("https://huggingface.co/api/datasets/"+repo+"/revision/"+rev+"?blobs=true",timeout=45).json()
D.append(dict(repo=repo,rev=rev,files=r["siblings"]))
(ham/"tiny.json").write_text(json.dumps(D[-1],indent=2))
(ham/"kart11.md").write_bytes(requests.get(url(11,"README.md"),timeout=30).content)
fetch(11)
