from al import *
def card(i):
    r=requests.get(url(i,"README.md"),timeout=45)
    if r.ok:(ham/f"kart{i}.md").write_bytes(r.content)
with cf.ThreadPoolExecutor(4) as pool:list(pool.map(card,[0,4,5,6,7,8,2]))
