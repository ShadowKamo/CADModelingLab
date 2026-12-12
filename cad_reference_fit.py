"""Calibrated orthographic silhouette fitting for decorative industrial CAD assets.
Inputs are binary masks with known mm/pixel and world origin, not raw photographs.
"""
import argparse,copy,json,math,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt
import cad_features as cf
import cad_sketch  # enable mixed line/arc/spline profiles
from cad_toolkit import TEMPLATES,build

VIEWS={"front":(0,2),"side":(1,2),"top":(0,1)}
def raster(parts,view,size,ppm,origin):
    axes=VIEWS[view]
    im=Image.new("L",(size,size));draw=ImageDraw.Draw(im)
    for wp in parts.values():
        v,f=wp.val().tessellate(.08,.12)
        v=np.array([q.toTuple() for q in v]);xy=v[:,axes]
        xy=(xy-np.asarray(origin)[list(axes)])*ppm+size/2
        xy[:,1]=size-xy[:,1]
        if (xy<1).any() or (xy>size-2).any():raise ValueError("geometry outside calibrated frame")
        for face in f:draw.polygon([tuple(q) for q in xy[list(face)]],fill=255)
    return np.asarray(im)>127

def get_at(obj,path):
    for k in path:obj=obj[k]
    return obj
def set_at(obj,path,value):
    get_at(obj,path[:-1])[path[-1]]=value
def check_config(c):
    if not 64<=c["size"]<=1024 or not .1<=c["pixels_per_mm"]<=50:raise ValueError("invalid raster size/scale")
    if len(c["origin_mm"])!=3 or not np.isfinite(c["origin_mm"]).all():raise ValueError("invalid origin")
    if not 1<=len(c["parameters"])<=12 or not 1<=c.get("passes",3)<=8:raise ValueError("parameter budget")
    for p in c["parameters"]:
        if not p["min"]<p["max"] or p["step"]<=0:raise ValueError("invalid bounds")
        if not p["min"]<=get_at(c["recipe"],p["path"])<=p["max"]:raise ValueError("initial value outside bounds")
def masks(c,recipe):
    parts=cf.evaluate(recipe)
    return {v:raster(parts,v,c["size"],c["pixels_per_mm"],c["origin_mm"]) for v in VIEWS}
def make_target(c,recipe,out):
    out.mkdir(parents=True,exist_ok=False)
    for v,m in masks(c,recipe).items():Image.fromarray(np.uint8(m)*255).save(out/(v+".png"))
def fit(c,target,out):
    check_config(c);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    ref={v:np.asarray(Image.open(target/(v+".png")).convert("L"))>127 for v in VIEWS}
    if any(m.shape!=(c["size"],c["size"]) or not m.any() or m.all() for m in ref.values()):raise ValueError("invalid target mask")
    dist={v:distance_transform_edt(~m) for v,m in ref.items()}
    traces=[];cache={}
    def score(values):
        key=tuple(round(float(v),8) for v in values)
        if key in cache:return cache[key]
        recipe=copy.deepcopy(c["recipe"])
        for p,x in zip(c["parameters"],key):set_at(recipe,p["path"],x)
        try:
            got=masks(c,recipe); rows={}
            for v,b in got.items():
                a=ref[v];iou=np.count_nonzero(a&b)/np.count_nonzero(a|b)
                # symmetric mean outside-mask distance, calibrated in mm
                miss=float((dist[v][b].sum()+distance_transform_edt(~b)[a].sum())/(a.sum()+b.sum())/c["pixels_per_mm"])
                rows[v]={"iou":float(iou),"mean_outside_mm":miss}
            loss=float(np.mean([1-r["iou"]+.02*r["mean_outside_mm"] for r in rows.values()]))
            result={"loss":loss,"views":rows,"values":list(key),"valid":True}
        except Exception as e:result={"loss":1e6,"values":list(key),"valid":False,"error":str(e)[:240]}
        traces.append(result);cache[key]=result;return result
    x=[float(get_at(c["recipe"],p["path"])) for p in c["parameters"]]
    initial=score(x);best=initial
    for iteration in range(c.get("passes",3)):
        improved=True
        for sweep in range(8):
            improved=False
            for i,p in enumerate(c["parameters"]):
                for sign in (-1,1):
                    y=x.copy();y[i]=min(p["max"],max(p["min"],x[i]+sign*p["step"]/(2**iteration)))
                    z=score(y)
                    if z["loss"]+1e-10<best["loss"]:
                        x=list(z["values"]);best=z;improved=True
            if not improved:break
    if not best["valid"]:raise RuntimeError("no valid candidate")
    winner=copy.deepcopy(c["recipe"])
    for p,xv in zip(c["parameters"],best["values"]):set_at(winner,p["path"],xv)
    (out/"winner_recipe.json").write_text(json.dumps(winner,indent=2))
    (out/"search_trace.json").write_text(json.dumps(traces,indent=2))
    for label,recipe in [("initial",c["recipe"]),("winner",winner)]:
        for view,m in masks(c,recipe).items():
            Image.fromarray(np.uint8(m)*255).save(out/(label+"_"+view+".png"))
            a=ref[view];rgb=np.zeros((*m.shape,3),np.uint8);rgb[a&m]=[170,170,170];rgb[a&~m]=[235,100,75];rgb[m&~a]=[70,160,245]
            Image.fromarray(rgb).save(out/(label+"_"+view+"_overlay.png"))
    parts=cf.evaluate(winner);TEMPLATES["reference_fit"]=lambda _:parts
    geo=build("reference_fit",1,.1,.15,out/"geometry")
    result={"contract":"peri.cad.reference_fit.v0.1","initial":initial,"winner":best,"evaluations":len(traces),"geometry_pass":geo["pass"],"pass":bool(geo["pass"] and best["loss"]<initial["loss"] and min(v["iou"] for v in best["views"].values())>=c.get("min_iou",.95)),"elapsed_s":time.perf_counter()-start,"limitations":"known orthographic camera and segmented masks; bounded parameter search, not automatic shape reconstruction; synthetic validation"}
    (out/"result.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result));return 0 if result["pass"] else 1
def main():
    p=argparse.ArgumentParser();p.add_argument("config",type=Path);p.add_argument("--target",type=Path,required=True);p.add_argument("--out",type=Path);p.add_argument("--make-target",type=Path);a=p.parse_args();c=json.loads(a.config.read_text(encoding="utf-8-sig"));check_config(c)
    if a.make_target:make_target(c,json.loads(a.make_target.read_text(encoding="utf-8-sig")),a.target);return 0
    if a.out is None:p.error("--out required")
    return fit(c,a.target,a.out)
if __name__=="__main__":raise SystemExit(main())

