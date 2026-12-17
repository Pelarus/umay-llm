import json,re,time
from pathlib import Path
p=Path("ham/2_0")
while not p.exists():time.sleep(10)
def books():
    buf=b""
    with p.open("rb") as f:
        while chunk:=f.read(2**20):
            parts=(buf+chunk).split(b"<bos>")
            buf=parts.pop()
            for part in parts:
                if b"<eos>" in part:yield part.split(b"<eos>")[0].decode().strip()
def chunks(s):
    buf=[]
    n=0
    for line in s.splitlines():
        t=line.strip()
        if len(t)<15 or len(t)>10000 or len(t.split())<4 or "http" in t or "www." in t or "@" in t:continue
        if sum(c.isalpha() for c in t)<.69*len(t):continue
        buf.append(t);n+=len(t)
        if n>=4500:
            yield "\n".join(buf)
            buf=[];n=0
    if n>=600:yield "\n".join(buf)
def classify(s):
    h=s[:450].casefold()
    if re.search(r"test|sınav|soru|üniversite|fakülte|tutanak|ders|ansiklopedi|ilkokul|gazete|dergisi|yönetmelik|kılavuz|tez[i ]|sayılı|resmî|makale|araştırma|öğretim|sınıf|lisans",h):return
    if re.search(r"\b(denemeler\w*|deneme|düşünceler\w*|felsefe\w*|aforizmalar|düşünce|söyleşiler|tefekkür|yazıları|söylev\w*|montaigne|nietzsche|cemil meriç|nurullah ataç)\b",h):return "deneme"
    if re.search(r"\b(romanı?|öyküler\w*|hik[âa]yeler\w*|öykü|hik[âa]ye|masallar|dostoyevski|tolstoy|ömer seyfettin|sait faik)\b",h) or (s.count(" dedi")>len(s)/4500 and s.count(" diye ")>len(s)/9000):return "oyku"
# Sabit kitap arşivindeki aday başlıklar tek tek incelendi.
selected={1,3,4,6,8,11,14,15,16,24,26,27,28,29,32,37,38,40,41,42,47,53,54,55,58,59,66,67,72,73,82,85,87,89,93,94,96,99,103,109,117,119,120,138,147,151,154,160,161,166,170,171,180,181,186,188,191,200,201,214,215,224,226}
index=-1
fs={k:Path("ham/"+k+".tmp").open("wb") for k in ("deneme","oyku")}
with open("ham/kitaplar.jsonl","w",encoding="utf8") as log:
    for s in books():
        if not 5000<len(s)<5000000:continue
        g=classify(s)
        if not g:continue
        index+=1
        if index not in selected: continue
        if index==3:g="deneme"
        if index in (8,120):g="oyku"
        print(json.dumps([g,s[:95]],ensure_ascii=False),file=log)
        for t in chunks(s[1000:]):
            if "�" in t or not re.search("[çğışöü]",t) or sum(len(w)==1 for w in t.split())>len(t.split())*.09 or len(set(t.split()))<len(t.split())*.25 or re.search(r"\b(?:sayfa|ISBN|Baskı|içindekiler|İÇİNDEKİLER|Yayınları|©|cinsel|pornografi|erotik)\b",t):continue
            fs[g].write(json.dumps(t,ensure_ascii=False).encode()+b"\n")
for f in fs.values():
    f.close()
    Path(f.name).replace(Path(f.name).with_suffix(".jsonl"))
