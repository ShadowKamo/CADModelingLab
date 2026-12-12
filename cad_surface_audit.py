"""Sampled CAD-to-STL surface audit and orthographic silhouette comparison.
Distances are sampled, not a certified maximum Hausdorff bound.
"""
import argparse,json,struct
from pathlib import Path
import numpy as np
import cadquery as cq
from PIL import Image,ImageDraw
from cad_features import precise_volume
def load_stl(path):
    raw=path.read_bytes();n=struct.unpack_from("<I",raw,80)[0]
    if len(raw)!=84+50*n:raise ValueError("binary STL required")
    dt=np.dtype([("normal","<f4",(3,)),("verts","<f4",(3,3)),("attr","<u2")])
    a=np.frombuffer(raw,dtype=dt,offset=84,count=n)["verts"].astype(float)
    if not n or not np.isfinite(a).all():raise ValueError("invalid mesh")
    return a
def surface_audit(step,mesh,n=192):
    s=cq.importers.importStep(str(step)).val()
    surface=cq.Compound.makeCompound(s.Faces())
    t=load_stl(mesh)
    centers=t.mean(axis=1)
    # Deterministic mix of area weighted samples and widest triangles.
    area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2
    rng=np.random.default_rng(56);count=min(len(t),n)
    top=np.argsort(area)[-max(1,count//4):]
    idx=np.unique(np.r_[top,rng.choice(len(t),size=max(1,count-len(top)),replace=False,p=area/area.sum())])
    samples=np.concatenate([centers[idx],(t[idx,0]+t[idx,1])/2,(t[idx,1]+t[idx,2])/2,(t[idx,2]+t[idx,0])/2])
    errors=np.array([cq.Vertex.makeVertex(*p).distance(surface) for p in samples])
    return dict(samples=len(errors),max_sample_mm=float(errors.max()),p95_sample_mm=float(np.percentile(errors,95)),mean_sample_mm=float(errors.mean()),method="mesh triangle centroids and edge midpoints to exact CAD faces; one direction")
def raster(tri,axis,size=512):
    axes={"front":(0,2),"side":(1,2),"top":(0,1)}[axis]
    p=tri[:,:,axes];lo=p.reshape(-1,2).min(0);hi=p.reshape(-1,2).max(0);span=hi-lo
    if min(span)<=0:raise ValueError("degenerate projection")
    scale=(size-16)/max(span);xy=(p-(lo+hi)/2)*scale+size/2;xy[:,:,1]=size-xy[:,:,1]
    im=Image.new("L",(size,size));d=ImageDraw.Draw(im)
    for t in xy:d.polygon([tuple(v) for v in t],fill=255)
    return im
def compare(ref,candidate,size=512):
    # Independent fit into a common square: translation and uniform scale normalized, no perspective correction.
    def norm(path):
        im=Image.open(path).convert("L").point(lambda x:255 if x>=128 else 0)
        bbox=im.getbbox()
        if not bbox:raise ValueError("empty foreground mask")
        im=im.crop(bbox);im.thumbnail((size-16,size-16),Image.Resampling.NEAREST)
        scale=(size-16)/max(im.size)
        im=im.resize((max(1,round(im.width*scale)),max(1,round(im.height*scale))),Image.Resampling.NEAREST)
        canvas=Image.new("L",(size,size));canvas.paste(im,((size-im.width)//2,(size-im.height)//2));return np.asarray(canvas)>127
    a,b=norm(ref),norm(candidate);intersection=np.count_nonzero(a&b);union=np.count_nonzero(a|b)
    overlay=np.zeros((size,size,3),dtype=np.uint8);overlay[a&b]=[160,160,160];overlay[a&~b]=[230,100,75];overlay[b&~a]=[70,160,240]
    return dict(iou=float(intersection/union),reference_only=int(np.count_nonzero(a&~b)),candidate_only=int(np.count_nonzero(b&~a)),method="centered uniform-scale normalized binary masks; no camera or perspective recovery"),Image.fromarray(overlay)
def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="op",required=True)
    a=sub.add_parser("audit");a.add_argument("source",type=Path);a.add_argument("--out",type=Path,required=True);a.add_argument("--samples",type=int,default=96);a.add_argument("--max-error-mm",type=float,default=.5)
    a=sub.add_parser("mask");a.add_argument("stl",type=Path);a.add_argument("--view",choices=["front","side","top"],default="front");a.add_argument("--out",type=Path,required=True)
    a=sub.add_parser("compare");a.add_argument("reference",type=Path);a.add_argument("candidate",type=Path);a.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.op=="audit":
        if not 4<=args.samples<=1024 or args.max_error_mm<=0:raise ValueError("invalid audit budget")
        m=json.loads((args.source/"result.json").read_text());assert m["pass"]
        rows=[]
        for part in m["parts"]:
            r=surface_audit(args.source/part["step"],args.source/part["stl"],args.samples);r["part"]=part["part"];r["pass"]=r["max_sample_mm"]<=args.max_error_mm;rows.append(r)
        result=dict(parts=rows,pass_=all(r["pass"] for r in rows),max_error_mm=args.max_error_mm,limitations="sampled one-way distance; does not certify Hausdorff distance or reference fidelity")
        with args.out.open("x") as f:json.dump(result,f,indent=2)
        print(json.dumps(result));return 0 if result["pass_"] else 1
    if args.op=="mask":
        if args.out.exists():raise FileExistsError(args.out)
        raster(load_stl(args.stl),args.view).save(args.out);return 0
    result,im=compare(args.reference,args.candidate)
    args.out.mkdir(parents=True,exist_ok=False);im.save(args.out/"overlay.png");(args.out/"result.json").write_text(json.dumps(result,indent=2));print(json.dumps(result));return 0
if __name__=="__main__":raise SystemExit(main())
