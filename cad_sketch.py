"""CAD sketch extensions: mixed lines, circular arcs and interpolated curves.
For decorative industrial props; explicit closed planar outlines, mm units.
"""
import argparse,json
from pathlib import Path
import numpy as np
import cadquery as cq
import cad_features as cf
from cad_toolkit import TEMPLATES,build

def point(p):
    a=np.asarray(p,dtype=float)
    if a.shape!=(2,) or not np.isfinite(a).all() or np.max(np.abs(a))>10000:raise ValueError("invalid planar point")
    return tuple(float(x) for x in a)
def outline(w,profile):
    segs=profile["segments"]
    if not 2<=len(segs)<=256:raise ValueError("2-256 sketch segments")
    w=w.moveTo(*point(profile["start"]))
    for seg in segs:
        kind=seg["kind"]
        if kind=="line":w=w.lineTo(*point(seg["to"]))
        elif kind=="arc":w=w.threePointArc(point(seg["through"]),point(seg["to"]))
        elif kind=="spline":
            pts=[point(p) for p in seg["points"]]
            if not 2<=len(pts)<=128:raise ValueError("invalid spline control count")
            w=w.spline(pts,includeCurrent=True)
        else:raise ValueError("unknown segment "+kind)
    return w.close()
old_profile=cf.profile
def profile(w,s):
    return outline(w,s) if s["kind"]=="path" else old_profile(w,s)
cf.profile=profile
def main():
    p=argparse.ArgumentParser();p.add_argument("recipe",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    recipe=json.loads(a.recipe.read_text(encoding="utf-8-sig"))
    parts=cf.evaluate(recipe);TEMPLATES["curved_sketch"]=lambda _:parts
    result=build("curved_sketch",1,.1,.15,a.out)
    (a.out/"recipe.json").write_text(json.dumps(recipe,indent=2))
    print(json.dumps({"pass":result["pass"],"parts":len(parts),"triangles":sum(r["mesh"]["triangles"] for r in result["parts"]),"seconds":result["elapsed_s"]}));return 0 if result["pass"] else 1
if __name__=="__main__":raise SystemExit(main())
