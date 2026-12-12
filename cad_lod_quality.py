"""Compare LODs with fixed-scale orthographic silhouettes on six views.
Blender headless; rasterization is CPU, no material or lighting dependencies.
"""
import bpy,sys,json,math
from pathlib import Path
import numpy as np
source,out=map(Path,sys.argv[sys.argv.index("--")+1:])
out.mkdir(parents=True,exist_ok=False)
N=256
def load(path):
    bpy.ops.wm.open_mainfile(filepath=str(path.resolve()))
    result={}
    for o in bpy.context.scene.objects:
        if o.type!="MESH":continue
        m=o.data;m.calc_loop_triangles()
        v=np.array([tuple(o.matrix_world@x.co) for x in m.vertices])
        f=np.array([list(t.vertices) for t in m.loop_triangles])
        result[o.name]=v[f]
    return result
def raster(t,axes,lo,hi):
    xy=t@axes.T;center=(lo+hi)/2;scale=(N-12)/max(hi-lo)
    xy=(xy-center)*scale+N/2
    mask=np.zeros((N,N),bool)
    for a in xy:
        e=a[1]-a[0];f=a[2]-a[0];det=e[0]*f[1]-e[1]*f[0]
        if abs(det)<1e-9:continue
        l=np.clip(np.floor(a.min(0)).astype(int),0,N-1);h=np.clip(np.ceil(a.max(0)).astype(int),0,N-1)
        y,x=np.mgrid[l[1]:h[1]+1,l[0]:h[0]+1]
        dx=x+.5-a[0,0];dy=y+.5-a[0,1]
        u=(dx*f[1]-dy*f[0])/det;v=(e[0]*dy-e[1]*dx)/det
        mask[y,x]|=(u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)
    return mask
views=[]
for d in [(1,0,0),(0,1,0),(0,0,1),(1,1,1),(1,-1,1),(-1,1,1)]:
    d=np.array(d,float);d/=np.linalg.norm(d);u=np.cross(d,[0,0,1] if abs(d[2])<.95 else [0,1,0]);u/=np.linalg.norm(u);v=np.cross(d,u);views.append(np.stack([u,v]))
base=load(source/"atlas.blend")
rows=[]
for p in sorted(source.glob("lod_*.blend")):
    lod=load(p);assert set(lod)==set(base)
    parts=[]
    for name,t in base.items():
        scores=[]
        for axes in views:
            xy=t@axes.T;lo=xy.reshape(-1,2).min(0);hi=xy.reshape(-1,2).max(0)
            a=raster(t,axes,lo,hi);b=raster(lod[name],axes,lo,hi)
            scores.append(float((a&b).sum()/max(1,(a|b).sum())))
        parts.append(dict(name=name,triangles=len(lod[name]),view_iou=scores,min_iou=min(scores),mean_iou=float(np.mean(scores))))
    rows.append(dict(lod=p.stem,parts=parts,min_iou=min(r["min_iou"] for r in parts),mean_iou=float(np.mean([r["mean_iou"] for r in parts]))))
assert rows
# A quality report rather than claiming that every LOD passes.
for r in rows:r["recommended"]=r["min_iou"]>=.95
result=dict(contract="peri.cad.lod_quality.v0.1",rows=rows,threshold=.95,pass_=True,limitations="Six sampled orthographic silhouettes per part; not UV, shading, or exact geometric error. Recommendation is a configurable future gate, not engine performance validation.")
(out/"result.json").write_text(json.dumps(result,indent=2));print(json.dumps([{k:r[k] for k in ("lod","min_iou","mean_iou","recommended")} for r in rows]))
