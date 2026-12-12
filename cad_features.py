"""Advanced decorative industrial CAD features; millimeters, named operations, no eval."""
import argparse,json,re,time
from pathlib import Path
import numpy as np
import cadquery as cq
from cad_toolkit import TEMPLATES,build,box,round_plate,stl_metrics
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps

def precise_volume(s):
    props=GProp_GProps(); error=BRepGProp.VolumeProperties_s(s.wrapped,props,1e-9)
    return props.Mass(),error

def positive(x):
    x=float(x)
    if not np.isfinite(x) or not 0<x<=10000:raise ValueError("positive finite dimension required")
    return x
def points(value,n=2):
    a=np.asarray(value,dtype=float)
    if a.ndim!=2 or a.shape[1]!=n or not 2<=len(a)<=512 or not np.isfinite(a).all():raise ValueError("invalid profile/path")
    return [tuple(x) for x in a]
def polygon(w,p):
    p=points(p)
    if len(p)<3:raise ValueError("polygon needs at least three points")
    return w.polyline(p).close()
def profile(w,s):
    kind=s["kind"]
    if kind=="polygon":return polygon(w,s["points"])
    if kind=="circle":return w.circle(positive(s["radius"]))
    if kind=="ellipse":return w.ellipse(positive(s["rx"]),positive(s["ry"]))
    if kind=="rectangle":
        x,y=s["size"];return w.rect(positive(x),positive(y))
    raise ValueError("unsupported profile")
def feature(s,shapes):
    op=s["op"]
    if op=="extrude_profile":
        return profile(cq.Workplane("XY"),s["profile"]).extrude(positive(s["height"]))
    if op=="revolve_profile":
        # Profile coordinates are radius and height; the axis is local Y on XZ.
        p=points(s["points"])
        if min(x for x,y in p)<0:raise ValueError("negative radius")
        angle=float(s.get("degrees",360))
        if not 0<angle<=360:raise ValueError("revolve angle")
        return polygon(cq.Workplane("XZ"),p).revolve(angle,(0,0),(0,1))
    if op=="loft_profiles":
        sections=s["sections"]
        if not 2<=len(sections)<=20:raise ValueError("2-20 loft sections")
        w=cq.Workplane("XY");last=0
        for i,section in enumerate(sections):
            z=float(section["z"])
            if i and z<=last:raise ValueError("loft Z must increase")
            w=w.workplane(offset=z-last) if i or z else w
            w=profile(w,section["profile"]);last=z
        return w.loft(ruled=bool(s.get("ruled",False)),combine=False)
    if op=="sweep_circle":
        p=points(s["path"],3); v=[cq.Vector(*q) for q in p]
        tangent=v[1]-v[0]
        if tangent.Length<1e-6:raise ValueError("zero tangent")
        path=cq.Wire.assembleEdges([cq.Edge.makeSpline(v)])
        plane=cq.Plane(origin=v[0],normal=tangent)
        return cq.Workplane(plane).circle(positive(s["radius"])).sweep(path,isFrenet=True)
    if op=="shell":
        selector=s.get("opening",">Z")
        if selector not in (">Z","<Z",">X","<X",">Y","<Y"):raise ValueError("unsupported opening")
        return shapes[s["source"]].faces(selector).shell(-positive(s["thickness"]))
    if op=="box":
        x,y,z=map(positive,s["size"]);return box(x,y,z,float(s.get("vertical_fillet",0)))
    if op=="cylinder":return round_plate(positive(s["radius"]),positive(s["height"]))
    if op=="translate":return shapes[s["source"]].translate(tuple(map(float,s["offset"])))
    if op=="rotate":return shapes[s["source"]].rotate((0,0,0),tuple(map(float,s["axis"])),float(s["degrees"]))
    if op in ("union","cut","intersect"):return getattr(shapes[s["left"]],op)(shapes[s["right"]])
    if op in ("fillet","chamfer"):
        selector=s.get("edges","|Z")
        if selector not in ("|X","|Y","|Z",">Z","<Z",">X","<X",">Y","<Y"):raise ValueError("unsupported selector")
        return getattr(shapes[s["source"]].edges(selector),op)(positive(s["radius"]))
    raise ValueError("unsupported operation "+op)
def evaluate(recipe):
    if recipe.get("units")!="mm":raise ValueError("units must be mm")
    if not 1<=len(recipe["steps"])<=80:raise ValueError("1-80 steps")
    shapes={}
    for s in recipe["steps"]:
        name=s["id"]
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,39}",name) or name in shapes:raise ValueError("invalid/duplicate id")
        v=feature(s,shapes);obj=v.val()
        if not obj.isValid() or obj.Volume()<=0:raise ValueError("invalid feature "+name)
        shapes[name]=v
    if not 1<=len(recipe["outputs"])<=16:raise ValueError("1-16 outputs")
    for k in recipe["outputs"]:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,39}",k):raise ValueError("invalid part name")
    return {k:shapes[v] for k,v in recipe["outputs"].items()}
def audit(parts):
    rows=[]
    for i,(na,a) in enumerate(parts.items()):
        for nb,b in list(parts.items())[i+1:]:
            sa,sb=a.val(),b.val(); overlap=sa.intersect(sb).Volume()
            rows.append({"a":na,"b":nb,"overlap_mm3":overlap,"minimum_gap_mm":sa.distance(sb),"interference":bool(overlap>1e-5)})
    return rows
def main():
    p=argparse.ArgumentParser();p.add_argument("recipe",type=Path);p.add_argument("--out",type=Path,required=True);p.add_argument("--tolerance",type=float,default=.1);p.add_argument("--angle",type=float,default=.15);p.add_argument("--require-no-interference",action="store_true");a=p.parse_args()
    recipe=json.loads(a.recipe.read_text(encoding="utf-8-sig"));parts=evaluate(recipe);rows=audit(parts)
    TEMPLATES["advanced_recipe"]=lambda _:parts
    result=build("advanced_recipe",1,a.tolerance,a.angle,a.out)
    for row in result["parts"]:
        original=parts[row["part"]].val(); imported=cq.importers.importStep(str(a.out/row["step"])).val()
        vo,eo=precise_volume(original); vi,ei=precise_volume(imported); vm=row["mesh"]
        row["default_step_relative_volume_error"]=row["step_relative_volume_error"]
        row["adaptive_volume_mm3"]=vo; row["adaptive_imported_volume_mm3"]=vi; row["adaptive_integration_error"]=[eo,ei]
        row["step_relative_volume_error"]=abs(vo-vi)/max(vo,1e-9); row["mesh_relative_volume_error"]=abs(vm["signed_volume_mm3"]-vo)/max(vo,1e-9)
        row["pass"]=bool(original.isValid() and imported.isValid() and len(original.Solids())==len(imported.Solids())==1 and vo>0 and max(abs(eo),abs(ei))<1e-6 and row["step_relative_volume_error"]<1e-6 and row["mesh_relative_volume_error"]<.02 and vm["degenerate"]==vm["boundary_edges"]==vm["nonmanifold_edges"]==0)
    result["pass"]=all(row["pass"] for row in result["parts"])
    result["contract"]="peri.geometry.cad.features.v0.3";result["assembly_pairs"]=rows
    result["interference_checked"]=True
    result["pass"]=result["pass"] and (not a.require_no_interference or not any(x["interference"] for x in rows))
    (a.out/"result.json").write_text(json.dumps(result,indent=2));(a.out/"recipe.json").write_text(json.dumps(recipe,indent=2))
    print(json.dumps({"pass":result["pass"],"parts":len(parts),"triangles":sum(x["mesh"]["triangles"] for x in result["parts"]),"pairs":len(rows),"interferences":sum(x["interference"] for x in rows),"elapsed_s":result["elapsed_s"]}));return 0 if result["pass"] else 1
if __name__=="__main__":raise SystemExit(main())

