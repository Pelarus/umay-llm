from al import *
import pyarrow.parquet as pq,struct
n=file(8)["size"]
end=part(8,0,n-8,n).read_bytes()
a=n-8-struct.unpack("<I",end[:4])[0]
print(a,n-a)
p=part(8,0,a,n)
m=pq.read_metadata(p)
print(m.num_rows,m.num_row_groups,m.schema.names)
for k in (0,1,10):
    g=m.row_group(k)
    print(g.num_rows,[(g.column(j).path_in_schema,g.column(j).total_compressed_size) for j in range(g.num_columns)])
