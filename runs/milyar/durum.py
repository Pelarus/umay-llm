from pathlib import Path
import json
p=Path("veri")
data={f.stem:json.loads(f.read_bytes()) for f in p.glob("*.json") if f.stem not in ("meta","tokenizer")}
partial={f.stem:f.stat().st_size//2 for f in p.glob("*.tmp")}
print("tam",sum(d["tokens"] for d in data.values()),"gecici",partial,"son",sorted(data,key=lambda k:(p/(k+".json")).stat().st_mtime)[-3:])
for f in Path(".").glob("*.log"):
    s=f.read_text(encoding="utf8",errors="ignore")
    if "Traceback" in s:print(f,s[-500:])

