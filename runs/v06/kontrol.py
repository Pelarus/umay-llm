from hazirla import OUT,sha,digest,reject,np,json,Tokenizer
m=json.loads((OUT/"meta.json").read_bytes())
assert sha(OUT/"tokenizer.json")==m["tokenizer"]
tok=Tokenizer.from_file(str(OUT/"tokenizer.json"))
assert tok.get_vocab_size()==29584 and tok.token_to_id("<|son|>")==0
assert set(m["train"])=={"metin","sohbet","yeni_sohbet"}
assert set(m["val"])=={"wiki","chat","eski","ek_metin","ek_chat","yeni_sohbet"}
assert {p.name for p in OUT.glob("*.bin")}=={v["dosya"] for split in ("train","val") for v in m[split].values()}
prompts=set()
docs=set()
for split,total in (("train","egitim"),("val","dogrulama")):
    assert m[total]==sum(x["tokens"] for x in m[split].values())
    for name,v in m[split].items():
        p=OUT/v["dosya"]
        assert sha(p)==v["sha256"]
        x=np.memmap(p,mode="r",dtype="<u2")
        assert len(x)==v["tokens"]==sum(v["kaynak"].values()) and x.max()<29584
        if name!="yeni_sohbet": continue
        ends=np.flatnonzero(x==0)
        assert ends[-1]==len(x)-1 and len(ends)==sum(c[split] for c in m["sayim"].values())
        start=0
        for end in ends:
            s=tok.decode(x[start:end].tolist())
            start=end+1
            q=digest(s.split("\nUMAY:")[0])
            assert s.startswith("Kullanıcı: ") and "\nUMAY: " in s and not reject.search(s)
            assert digest(s) not in docs
            docs.add(digest(s))
            if split=="train": prompts.add(q)
            else: assert q not in prompts
        print(split,len(ends),len(x),m[total])
print("OK")
