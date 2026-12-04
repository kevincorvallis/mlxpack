"""Extract explicit GPU memory copies inside NVTX request windows, excluding model load."""
import argparse
import json
from pathlib import Path
import sqlite3

parser=argparse.ArgumentParser()
parser.add_argument("database",type=Path)
parser.add_argument("out",type=Path)
a=parser.parse_args()
db=sqlite3.connect(f"file:{a.database}?mode=ro",uri=True)
tables={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
required={'NVTX_EVENTS','CUPTI_ACTIVITY_KIND_MEMCPY','ENUM_CUDA_MEMCPY_OPER','StringIds'}
if required-tables:
    raise ValueError(f"Missing Nsight tables: {sorted(required-tables)}")
ranges=db.execute("""
 select coalesce(n.text,s.value),n.start,n.end from NVTX_EVENTS n
 left join StringIds s on n.textId=s.id
 where coalesce(n.text,s.value) glob 'streamlx-request-*' and n.end is not null order by n.start
""").fetchall()
if len(ranges)!=3:
    raise ValueError(f"Expected one first and two repeat request ranges, got {len(ranges)}")
def schema(table): return [x[1] for x in db.execute('pragma table_info('+table+')')]
kcols=schema('ENUM_CUDA_MEMCPY_OPER')
key=next(x for x in ('id','value') if x in kcols)
label=next(x for x in ('label','name') if x in kcols)
kinds=dict(db.execute(f'select {key},{label} from ENUM_CUDA_MEMCPY_OPER'))
def union_ns(intervals):
    total=0
    left=right=None
    for lo,hi in sorted(intervals):
        if left is None:
            left,right=lo,hi
        elif lo > right:
            total += right-left
            left,right=lo,hi
        else:
            right=max(right,hi)
    return total + (right-left if left is not None else 0)

kernel_table=next((t for t in ['CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL'] if t in tables),None)
windows=[]
for name,start,end in ranges:
    rows=db.execute("""
     select copyKind,count(*),sum(bytes),sum(end-start) from CUPTI_ACTIVITY_KIND_MEMCPY
     where start >= ? and end <= ? group by copyKind order by copyKind
    """,(start,end)).fetchall()
    partial=db.execute("""
     select count(*) from CUPTI_ACTIVITY_KIND_MEMCPY where start < ? and end > ?
     and (start < ? or end > ?)
    """,(end,start,start,end)).fetchone()[0]
    windows.append({"range_name":name,"duration_ms":(end-start)/1e6,"boundary_crossing_copies":partial,
                    "copy_activity":[{"kind":kinds.get(k,str(k)),"count":n,"bytes":b,"sum_copy_ms":ns/1e6} for k,n,b,ns in rows]})
    if kernel_table:
        kernel_columns=schema(kernel_table)
        name_column=next((c for c in ['shortName','demangledName','mangledName'] if c in kernel_columns),None)
        name_expr=f'(select value from StringIds where id=k.{name_column})' if name_column else "'unknown'"
        kernels=db.execute(f"select max(k.start,?),min(k.end,?),{name_expr} from {kernel_table} k where k.start < ? and k.end > ?",(start,end,end,start)).fetchall()
        copies=db.execute("select max(start,?),min(end,?),copyKind from CUPTI_ACTIVITY_KIND_MEMCPY where start < ? and end > ?",(start,end,end,start)).fetchall()
        graph_table='CUPTI_ACTIVITY_KIND_GRAPH_TRACE'
        gs=(list(db.execute("select max(start,?),min(end,?) from "+graph_table+" where start < ? and end > ?",(start,end,end,start)))
            if graph_table in tables else [])
        memset_table='CUPTI_ACTIVITY_KIND_MEMSET'
        ms=(list(db.execute("select max(start,?),min(end,?) from "+memset_table+" where start < ? and end > ?",(start,end,end,start)))
            if memset_table in tables else [])
        ks=[(l,r) for l,r,_ in kernels]
        alls=[(l,r) for l,r,_ in copies]
        # CUPTI_ACTIVITY_MEMCPY_KIND_HTOD is 1 in the CUDA profiling API.
        htd=[(l,r) for l,r,kind in copies if kind==1]
        k_ns=union_ns(ks); h_ns=union_ns(htd); kh_ns=union_ns(ks+htd); kc_ns=union_ns(ks+alls)
        grouped={}
        for lo,hi,label in kernels:
            name=label or 'unknown';grouped[name]=grouped.get(name,0)+(hi-lo)
        windows[-1]["timeline_ms"]={
          "gpu_kernel_union":k_ns/1e6,"explicit_HtoD_union":h_ns/1e6,"kernel_and_HtoD_overlap":(k_ns+h_ns-kh_ns)/1e6,
          "kernel_or_HtoD_union":kh_ns/1e6,"any_explicit_memcpy_union":union_ns(alls)/1e6,
          "kernel_or_any_explicit_copy_union":kc_ns/1e6,"uncovered_by_kernel_or_memcpy":(end-start-kc_ns)/1e6,
          "captured_kernel_events":len(kernels),"graph_spans":len(gs),"graph_span_union":union_ns(gs)/1e6,
          "kernel_or_graph_span_union":union_ns(ks+gs)/1e6,
          "explicit_HtoD_overlap_kernel_or_graph_span":(union_ns(ks+gs)+h_ns-union_ns(ks+gs+htd))/1e6,
          "traced_gpu_activity_span_union":union_ns(ks+gs+alls+ms)/1e6,
          "uncovered_by_traced_gpu_activity_spans":(end-start-union_ns(ks+gs+alls+ms))/1e6,
          "top_kernels_by_summed_ms":[{"kernel":key,"sum_ms":val/1e6} for key,val in sorted(grouped.items(),key=lambda item:-item[1])[:6]]}
if not any(w["copy_activity"] for w in windows):
    raise ValueError("No explicit GPU memcpy captured within any request")
result={"method":"Separate Nsight Systems profile. Client NVTX spans include prompt processing and decode; exclude model startup. Sum explicit CUDA memcpy events wholly inside each range. GPU direct loads, mapped host memory transactions and untraced traffic are outside this metric. Copy-activity sums can overlap. Timeline fields union clipped intervals on the same trace clock. Default Nsight graph-level tracing aggregates graph execution into spans. Internal kernel/transfer events may be invisible. Graph spans include time between nodes. Neither uncovered intervals nor graph spans are device occupancy. Uncovered time may include host scheduling, socket handling or other uncaptured activity.","schema":1,"requests":windows}
a.out.write_text(json.dumps(result,indent=2)+'\n')
