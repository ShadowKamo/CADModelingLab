"""Mesh surface transition audit, not analytic CAD G1/G2 certification."""
import argparse,json
from pathlib import Path
import numpy as np
from cad_surface_audit import load_stl
def audit(t):
    v,ids=np.unique(np.round(t.reshape(-1,3),5),axis=0,return_inverse=True)
    f=ids.reshape(-1,3)
    n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);length=np.linalg.norm(n,axis=1)
    n/=np.maximum(length[:,None],1e-20)
    e=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
    owners=np.tile(np.arange(len(f)),3); order=np.lexsort((e[:,1],e[:,0]));e=e[order];owners=owners[order]
    starts=np.r_[0,np.flatnonzero(np.any(e[1:]!=e[:-1],axis=1))+1];counts=np.diff(np.r_[starts,len(e)])
    ix=starts[counts==2];a,b=owners[ix],owners[ix+1]
    angle=np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i",n[a],n[b]),-1,1)))
    loc=(v[e[ix,0]]+v[e[ix,1]])/2
    # report suspicious transitions without treating intentional sharp corners as errors
    rank=np.argsort(-angle)[:30]
    return dict(triangles=len(f),boundary_edges=int((counts==1).sum()),nonmanifold_edges=int((counts>2).sum()),degenerate=int((length<1e-12).sum()),angle_bands={"0_5":int((angle<5).sum()),"5_30":int(((angle>=5)&(angle<30)).sum()),"30_60":int(((angle>=30)&(angle<60)).sum()),"60_plus":int((angle>=60).sum())},largest_transitions=[dict(angle_deg=float(angle[i]),midpoint_mm=loc[i].tolist()) for i in rank])
def main():
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    m=json.loads((a.source/"result.json").read_text());assert m["pass"]
    rows=[dict(part=r["part"],**audit(load_stl(a.source/r["stl"]))) for r in m["parts"]]
    result=dict(parts=rows,pass_=all(r["boundary_edges"]==r["nonmanifold_edges"]==r["degenerate"]==0 for r in rows),limitations="Mesh dihedral angles only; sharp edges may be intentional. No analytic curvature or G1/G2 continuity proof.")
    with a.out.open("x") as f:json.dump(result,f,indent=2)
    print(json.dumps(dict(passed=result["pass_"],parts=len(rows),edges_60_plus=sum(r["angle_bands"]["60_plus"] for r in rows))));return 0 if result["pass_"] else 1
if __name__=="__main__":raise SystemExit(main())
