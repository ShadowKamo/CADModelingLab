"""Conservative recursive axis-aligned collision proxy decomposition of decorative CAD solids.
Exact Boolean partitions plus bounding boxes; not convex mesh decomposition.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import cadquery as cq
from cad_features import precise_volume
def bounds(s):
    b=s.BoundingBox();return np.array([b.xmin,b.ymin,b.zmin]),np.array([b.xmax,b.ymax,b.zmax])
def volume(s):return precise_volume(s)[0]
def boxvol(s):
    lo,hi=bounds(s);return float(np.prod(hi-lo))
def split(s,axis):
    lo,hi=bounds(s);mid=(lo[axis]+hi[axis])/2;out=[]
    for side in (0,1):
        a=lo-1.;b=hi+1.
        if side==0:b[axis]=mid
        else:a[axis]=mid
        dims=b-a;center=(a+b)/2
        cutter=cq.Workplane("XY").box(*dims).translate(tuple(center)).val()
        t=s.intersect(cutter)
        if not t.isValid() or len(t.Solids())<1 or volume(t)<=1e-9:return None
        out.append(t)
    if abs(sum(volume(t) for t in out)-volume(s))>max(1e-5,volume(s)*1e-6):return None
    return out
def decompose(s,budget):
    leaves=[s];original=volume(s);baseline=boxvol(s)
    for _ in range(budget-1):
        best=None
        for i,t in enumerate(leaves):
            for axis in range(3):
                try:
                    children=split(t,axis)
                    if children is None:continue
                    gain=boxvol(t)-sum(boxvol(x) for x in children)
                    if gain>max(baseline*.002,1e-6) and (best is None or gain>best[0]):best=(gain,i,children)
                except Exception:continue
        if best is None:break
        _,i,children=best;leaves[i:i+1]=children
    boxes=[]
    for t in leaves:
        lo,hi=bounds(t);boxes.append(dict(min_mm=lo.tolist(),max_mm=hi.tolist(),partition_volume_mm3=volume(t),box_volume_mm3=boxvol(t)))
    total=sum(b["box_volume_mm3"] for b in boxes);partition=sum(b["partition_volume_mm3"] for b in boxes)
    return dict(source_volume_mm3=original,initial_box_volume_mm3=baseline,proxy_box_volume_mm3=total,box_count=len(boxes),triangles=12*len(boxes),partition_volume_relative_error=abs(partition-original)/original,box_volume_reduction=1-total/baseline,boxes=boxes,pass_=bool(abs(partition-original)<=max(1e-5,original*1e-6) and total<=baseline*(1+1e-6) and all(b["box_volume_mm3"]+1e-6>=b["partition_volume_mm3"] for b in boxes)))
def obj_write(path,rows):
    lines=["# Collision proxy boxes; vertices in meters"];offset=1
    for row in rows:
        for j,b in enumerate(row["boxes"]):
            lo=np.array(b["min_mm"])/1000;hi=np.array(b["max_mm"])/1000
            lines.append("o PROXY_"+row["part"]+"_"+str(j))
            for z in (lo[2],hi[2]):
                for y in (lo[1],hi[1]):
                    for x in (lo[0],hi[0]):lines.append(f"v {x:.9f} {y:.9f} {z:.9f}")
            for f in ((0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)):
                for tri in ((f[0],f[1],f[2]),(f[0],f[2],f[3])):lines.append("f "+" ".join(str(i+offset) for i in tri))
            offset+=8
    path.write_text("\n".join(lines)+"\n")
def main():
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("--out",type=Path,required=True);p.add_argument("--budget",type=int,default=6);p.add_argument("--part",action="append");a=p.parse_args()
    if not 1<=a.budget<=12:raise ValueError("budget 1-12")
    m=json.loads((a.source/"result.json").read_text());assert m["pass"]
    a.out.mkdir(parents=True,exist_ok=False);t=time.perf_counter();rows=[]
    for part in m["parts"]:
        if a.part and part["part"] not in a.part:continue
        s=cq.importers.importStep(str(a.source/part["step"])).val();assert s.isValid() and len(s.Solids())==1
        row=decompose(s,a.budget);row["part"]=part["part"];rows.append(row)
    if not rows:raise ValueError("no parts selected")
    result=dict(contract="peri.cad.box_decomposition.v0.1",parts=rows,elapsed_s=time.perf_counter()-t,pass_=all(r["pass_"] for r in rows),limitations="Conservative boxes enclose Boolean partitions; volume conservation is numerical, not a certified containment proof; may fill recesses; OBJ is not engine collision import.")
    obj_write(a.out/"collision.obj",rows);(a.out/"result.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(passed=result["pass_"],seconds=result["elapsed_s"],parts=[{k:r[k] for k in ("part","box_count","box_volume_reduction","partition_volume_relative_error")} for r in rows])));return 0 if result["pass_"] else 1
if __name__=="__main__":raise SystemExit(main())
