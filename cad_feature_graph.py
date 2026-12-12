"""Inspect explicit CAD recipe dependencies and map local silhouette mismatch.
Decorative industrial props; only known calibrated orthographic masks.
No claim that image discrepancy uniquely identifies a CAD feature.
"""
import argparse,copy,hashlib,json
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from PIL import Image
from cad_reference_fit import masks,VIEWS
from cad_features import evaluate
from cad_toolkit import TEMPLATES,build
REFS=("source","left","right")
def canonical(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def graph(recipe):
    steps=recipe["steps"];deps={};digests={}
    for s in steps:
        name=s["id"]
        if name in deps:raise ValueError("duplicate feature")
        parents=[s[k] for k in REFS if k in s]
        if any(p not in deps for p in parents):raise ValueError("missing/forward feature dependency")
        deps[name]=parents
        digests[name]=canonical([s,[digests[p] for p in parents]])
    for v in recipe["outputs"].values():
        if v not in deps:raise ValueError("unknown output")
    descendants={n:[] for n in deps}
    for n in deps:
        pending=list(deps[n]);seen=set()
        while pending:
            p=pending.pop()
            if p in seen:continue
            seen.add(p);descendants[p].append(n);pending+=deps[p]
    return dict(dependencies=deps,descendants=descendants,feature_hashes=digests,outputs={k:digests[v] for k,v in recipe["outputs"].items()})
def impact(before,after):
    a,b=graph(before),graph(after);sa={s["id"]:s for s in before["steps"]};sb={s["id"]:s for s in after["steps"]}
    direct=[n for n in sorted(set(sa)|set(sb)) if sa.get(n)!=sb.get(n)]
    affected=[n for n,h in b["feature_hashes"].items() if a["feature_hashes"].get(n)!=h]
    unchanged=[n for n,h in b["feature_hashes"].items() if a["feature_hashes"].get(n)==h]
    outputs=[n for n in sorted(set(a["outputs"])|set(b["outputs"])) if a["outputs"].get(n)!=b["outputs"].get(n)]
    return dict(direct_changes=direct,affected_features=affected,unchanged_features=unchanged,changed_outputs=outputs,unchanged_outputs=[n for n,h in b["outputs"].items() if a["outputs"].get(n)==h],removed_features=sorted(set(sa)-set(sb)))
def regions(mask,view,c,kind):
    labs,n=label(mask,np.ones((3,3),dtype=np.uint8));a,b=VIEWS[view];size=c["size"];ppm=c["pixels_per_mm"];origin=c["origin_mm"];rows=[]
    for i in range(1,n+1):
        y,x=np.where(labs==i)
        if len(x)<4:continue
        rows.append(dict(kind=kind,pixels=len(x),bbox_px=[int(x.min()),int(y.min()),int(x.max()),int(y.max())],projected_axes=[a,b],bbox_mm=[float((x.min()-size/2)/ppm+origin[a]),float((size/2-y.max())/ppm+origin[b]),float((x.max()-size/2)/ppm+origin[a]),float((size/2-y.min())/ppm+origin[b])]))
    return sorted(rows,key=lambda r:-r["pixels"])[:20]
def inspect(config,recipe,target,out):
    out.mkdir(parents=True,exist_ok=False);got=masks(config,recipe);result={}
    for v,b in got.items():
        a=np.asarray(Image.open(target/(v+".png")).convert("L"))>127
        if a.shape!=b.shape or not a.any():raise ValueError("invalid target")
        missing=a&~b;excess=b&~a
        rgb=np.zeros((*b.shape,3),np.uint8);rgb[a&b]=[170,170,170];rgb[missing]=[235,100,75];rgb[excess]=[70,160,245]
        Image.fromarray(rgb).save(out/(v+"_overlay.png"))
        result[v]=dict(iou=float(np.count_nonzero(a&b)/np.count_nonzero(a|b)),missing_pixels=int(missing.sum()),excess_pixels=int(excess.sum()),regions=regions(missing,v,config,"missing")+regions(excess,v,config,"excess"))
    report=dict(contract="peri.cad.discrepancy.v0.1",views=result,graph=graph(recipe),limitations="projected mismatch regions only; occluded geometry and feature causation are not established")
    (out/"result.json").write_text(json.dumps(report,indent=2));return report
def compare(before,after,out,locked):
    r=impact(before,after);violations=sorted(set(locked)&set(r["changed_outputs"]))
    unknown=sorted(set(locked)-set(before["outputs"]))
    r["locked_outputs"]=locked;r["violations"]=violations;r["unknown_locks"]=unknown;r["pass"]=not violations and not unknown
    with out.open("x") as f:json.dump(r,f,indent=2)
    print(json.dumps(r));return 0 if r["pass"] else 1
def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("impact");a.add_argument("before",type=Path);a.add_argument("after",type=Path);a.add_argument("--out",type=Path,required=True);a.add_argument("--lock",action="append",default=[])
    a=sub.add_parser("inspect");a.add_argument("config",type=Path);a.add_argument("--recipe",type=Path);a.add_argument("--target",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a=p.parse_args();read=lambda x:json.loads(x.read_text(encoding="utf-8-sig"))
    if a.mode=="impact":return compare(read(a.before),read(a.after),a.out,a.lock)
    c=read(a.config);r=inspect(c,read(a.recipe) if a.recipe else c["recipe"],a.target,a.out)
    print(json.dumps({v:{"iou":x["iou"],"regions":len(x["regions"])} for v,x in r["views"].items()}));return 0
if __name__=="__main__":raise SystemExit(main())
