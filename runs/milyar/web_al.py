from al import *
import pyarrow.parquet as pq
footer=ham/"8_0_4832474196"
m=pq.read_metadata(footer)
k=900
g=m.row_group(k)
c=g.column(0)
end=c.dictionary_page_offset or c.data_page_offset
print(k,end,flush=True)
fetch(8,0,end)
with path(8).open("rb") as h:
    pf=pq.ParquetFile(h,metadata=m)
    print(pf.read_row_group(k-1,columns=["text"]).num_rows)
