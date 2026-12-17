from ekle import *
import itertools
pf=pq.ParquetFile(ham/"8_0",metadata=pq.read_metadata(ham/"8_0_4832474196"))
sample=list(range(0,900,45))
orig=pq.ParquetFile
class Wrapper:
    def iter_batches(self,*args,**kwargs):
        kwargs["row_groups"]=sample
        return pf.iter_batches(*args,**kwargs)
pq.ParquetFile=lambda *args,**kwargs:Wrapper()
cnt=size=0
for s in web():
    if not d.bad.search(s):
        cnt+=1
        size+=len(s)
print(cnt,size,round(size*45/4.7))
