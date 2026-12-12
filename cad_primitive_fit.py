"""Conservative axis-aligned mesh-to-CAD primitive suggestions for industrial props.
Only outputs a recipe if mesh topology, shape boundary and volume checks pass.
Not arbitrary reverse engineering; input units must be mm.
"""
import argparse,json
from pathlib import Path
import numpy as np
from cad_surface_audit import load_stl
from cad_toolkit import stl_metrics
def fit(mesh,tol=.2,volume_tolerance=.02):
    tri=load_stl(mesh);v=tri.reshape(-1,3);lo=v.min(0);hi=v.max(0);dims=hi-lo;mid=(hi+lo)/2
    if min(dims)<=0:raise ValueError("degenerate bounds")
    stats=stl_metrics(mesh)
    if any(stats[k] for k in ("degenerate","boundary_edges","nonmanifold_edges")) or stats["signed_volume_mm3"]<=0:raise ValueError("closed positive-volume mesh required")
    vol=stats["signed_volume_mm3"];p=np.unique(v,axis=0);candidates=[]
    # Check vertices AND triangle centroids, excluding caps from the radial check.
    samples=np.concatenate([p,tri.mean(axis=1)])
    box_error=float(np.max(np.min(np.minimum(np.abs(samples-lo),np.abs(samples-hi)),axis=1)))
    candidates.append(dict(kind="box",boundary_error_mm=box_error,relative_volume_error=abs(np.prod(dims)-vol)/vol,steps=[dict(id="blank",op="box",size=dims.tolist()),dict(id="positioned",op="translate",source="blank",offset=mid.tolist())]))
    for axis in range(3):
        ij=[i for i in range(3) if i!=axis];r=float(np.mean(dims[ij])/2);h=float(dims[axis])
        radial=np.linalg.norm(samples[:,ij]-mid[ij],axis=1);axial=np.minimum(np.abs(samples[:,axis]-lo[axis]),np.abs(samples[:,axis]-hi[axis]))
        err=float(np.max(np.minimum(np.abs(radial-r),axial)))
        if abs(dims[ij[0]]-dims[ij[1]])>2*tol:continue
        steps=[dict(id="blank",op="cylinder",radius=r,height=h)];source="blank"
        if axis!=2:
            steps.append(dict(id="rotated",op="rotate",source=source,axis=[0,1,0] if axis==0 else [1,0,0],degrees=90 if axis==0 else -90));source="rotated"
        off=mid.copy();off[axis]=lo[axis];steps.append(dict(id="positioned",op="translate",source=source,offset=off.tolist()))
        candidates.append(dict(kind="cylinder",axis=axis,boundary_error_mm=err,relative_volume_error=abs(np.pi*r*r*h-vol)/vol,steps=steps))
    for c in candidates:c["pass"]=c["boundary_error_mm"]<=tol and c["relative_volume_error"]<=volume_tolerance
    valid=sorted((c for c in candidates if c["pass"]),key=lambda x:(x["boundary_error_mm"],x["relative_volume_error"]))
    return dict(best=valid[0] if valid else None,candidates=candidates,bounds_mm=[lo.tolist(),hi.tolist()],limitations="axis-aligned box/cylinder only; approximation not recovered manufacturing history; validate recipe separately")
def main():
    p=argparse.ArgumentParser();p.add_argument("mesh",type=Path);p.add_argument("--out",type=Path,required=True);p.add_argument("--tolerance-mm",type=float,default=.2);a=p.parse_args()
    if not 0<a.tolerance_mm<=2:raise ValueError("tolerance out of bounds")
    r=fit(a.mesh,a.tolerance_mm);a.out.mkdir(parents=True,exist_ok=False);(a.out/"fit.json").write_text(json.dumps(r,indent=2))
    if r["best"]:(a.out/"recipe.json").write_text(json.dumps(dict(units="mm",steps=r["best"]["steps"],outputs={"fitted_prop":"positioned"}),indent=2))
    print(json.dumps(dict(match=r["best"]["kind"] if r["best"] else None,candidates=[{k:v for k,v in c.items() if k!="steps"} for c in r["candidates"]])));return 0
if __name__=="__main__":raise SystemExit(main())
