"""Perspective silhouette optimizer for decorative industrial housings.
Known landmark camera calibration, supplied masks and explicitly bounded parameters.
"""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import cad_sketch
from cad_features import evaluate
from cad_camera_calibration import evaluate as calibrate,project
from cad_reference_fit import get_at,set_at
from cad_toolkit import TEMPLATES,build

def raster(parts,P,size):
    im=Image.new("L",tuple(size));d=ImageDraw.Draw(im)
    for wp in parts.values():
        verts,faces=wp.val().tessellate(.1,.15)
        X=np.array([v.toTuple() for v in verts]);depth=np.c_[X,np.ones(len(X))]@P[2]
        if min(depth)<=0:raise ValueError("geometry behind camera")
        xy=project(P,X)
        if (xy<1).any() or (xy[:,0]>=size[0]-1).any() or (xy[:,1]>=size[1]-1).any():raise ValueError("clipped projection")
        for f in faces:d.polygon([tuple(p) for p in xy[list(f)]],fill=255)
    return np.asarray(im)>127
def fixture():
    base={"units":"mm","steps":[{"id":"housing","op":"box","size":[94,90,18],"vertical_fillet":3}],"outputs":{"decorative_housing":"housing"}}
    target=copy.deepcopy(base);target["steps"][0].update(size=[112,76,24],vertical_fillet=8)
    X=np.array([[x,y,z] for x in (-56,56) for y in (-38,38) for z in (-12,12)]+[[0,0,20],[36,19,13],[-20,10,-4],[15,-22,6]],float)
    views={}
    for name,theta in [("oblique_a",.55),("oblique_b",-1.05),("validation",2.1)]:
        a=np.array([np.cos(theta),-np.sin(theta),0.]);b=np.array([.38*np.sin(theta),.38*np.cos(theta),-.925]);c=np.cross(a,b);R=np.stack([a,b,c]);K=np.array([[650,0,320],[0,650,240],[0,0,1.]])
        P=K@np.c_[R,[0.,0.,280.]]
        points=project(P,X)
        views[name]={"size":[640,480],"camera":{"world_points_mm":X.tolist(),"image_points_px":points.tolist(),"train_indices":list(range(9)),"holdout_indices":[9,10,11],"max_holdout_px":.5}}
    cfg={"recipe":base,"views":views,"training_views":["oblique_a","oblique_b"],"parameters":[{"path":["steps",0,"size",0],"min":86,"max":124,"step":8},{"path":["steps",0,"size",1],"min":64,"max":98,"step":8},{"path":["steps",0,"size",2],"min":16,"max":32,"step":4},{"path":["steps",0,"vertical_fillet"],"min":2,"max":12,"step":4}]}
    return cfg,target
def run(c,refs,out):
    out.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    cameras={k:calibrate(v["camera"]) for k,v in c["views"].items()}
    if not all(r["pass_"] for r in cameras.values()):raise ValueError("camera validation failed")
    matrices={k:np.array(r["projection_matrix"]) for k,r in cameras.items()}
    targets={k:np.asarray(Image.open(refs/(k+".png")).convert("L"))>127 for k in matrices}
    train=c["training_views"];holdout=[v for v in matrices if v not in train]
    if not train or not holdout:raise ValueError("independent view required")
    params=c["parameters"];base=c["recipe"];trace=[];cache={}
    def make(vals):
        r=copy.deepcopy(base)
        for p,v in zip(params,vals):set_at(r,p["path"],v)
        return r
    def render(r,views):
        parts=evaluate(r)
        return {k:raster(parts,matrices[k],c["views"][k]["size"]) for k in views}
    def scores(got):
        return {k:float(np.count_nonzero(a&targets[k])/np.count_nonzero(a|targets[k])) for k,a in got.items()}
    def objective(vals):
        key=tuple(vals)
        if key not in cache:
            try:
                sc=scores(render(make(vals),train));val=float(np.mean(list(sc.values())))
            except Exception:sc={};val=-1.
            cache[key]=val;trace.append({"values":vals,"training_iou":val,"views":sc})
        return cache[key]
    vals=[float(get_at(base,p["path"])) for p in params];before=vals.copy();best=objective(vals)
    for level in range(4):
        for sweep in range(8):
            improved=False
            for i,p in enumerate(params):
                for sign in (-1,1):
                    v=vals.copy();v[i]=min(p["max"],max(p["min"],vals[i]+sign*p["step"]/2**level));sc=objective(v)
                    if sc>best+1e-10:vals=v;best=sc;improved=True
            if not improved:break
    winner=make(vals);initial=scores(render(base,matrices));final=scores(render(winner,matrices))
    for label,r in [("before",base),("after",winner)]:
        for k,a in render(r,matrices).items():
            b=targets[k];rgb=np.zeros((*a.shape,3),np.uint8);rgb[a&b]=[170]*3;rgb[b&~a]=[235,100,75];rgb[a&~b]=[70,160,245];Image.fromarray(rgb).save(out/(label+"_"+k+".png"))
    TEMPLATES["perspective_fit"]=lambda _:evaluate(winner);geo=build("perspective_fit",1,.1,.15,out/"geometry")
    report={"contract":"peri.cad.perspective_fit.v0.1","initial":initial,"final":final,"parameters_before":before,"parameters_after":vals,"holdout_views":holdout,"evaluations":len(trace),"geometry_pass":geo["pass"],"camera_validation":cameras,"elapsed_s":time.perf_counter()-start,"pass":bool(geo["pass"] and min(final.values())>=.98 and best>np.mean([initial[k] for k in train])),"limitations":"synthetic reference, manually supplied known 3D/2D correspondences; pinhole model, no lens distortion, no automatic feature reconstruction"}
    for name,obj in [("result",report),("winner_recipe",winner),("trace",trace)]:(out/(name+".json")).write_text(json.dumps(obj,indent=2))
    print(json.dumps({k:report[k] for k in ["initial","final","parameters_after","evaluations","elapsed_s","pass"]}));return 0 if report["pass"] else 1
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--config",type=Path);p.add_argument("--refs",type=Path);a=p.parse_args()
    if a.config:
        if not a.refs:p.error("--refs required")
        return run(json.loads(a.config.read_text(encoding="utf-8-sig")),a.refs,a.out)
    c,target=fixture();ref=a.out.parent/(a.out.name+"_references");ref.mkdir(parents=True,exist_ok=False)
    (ref/"config.json").write_text(json.dumps(c,indent=2));(ref/"truth.json").write_text(json.dumps(target,indent=2))
    parts=evaluate(target)
    for k,v in c["views"].items():
        P=np.array(calibrate(v["camera"])["projection_matrix"]);Image.fromarray(np.uint8(raster(parts,P,v["size"]))*255).save(ref/(k+".png"))
    return run(c,ref,a.out)
if __name__=="__main__":raise SystemExit(main())
