"""Reference material color estimation from explicitly selected, calibrated patches.
Color only: single photographs cannot identify metallic/roughness parameters reliably.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
def estimate(config,source):
    rows={}
    for tag,patch in config["patches"].items():
        im=np.asarray(Image.open(source/patch["file"]).convert("RGB"),float)/255
        x0,y0,x1,y1=map(int,patch["bounds_px"])
        if not 0<=x0<x1<=im.shape[1] or not 0<=y0<y1<=im.shape[0] or (x1-x0)*(y1-y0)<64:raise ValueError("invalid patch")
        p=im[y0:y1,x0:x1].reshape(-1,3);valid=(p.max(1)<.98)&(p.min(1)>.02)
        if valid.mean()<.8:raise ValueError("patch clipped or too dark")
        p=p[valid];median=np.median(p,axis=0);spread=np.percentile(p,90,axis=0)-np.percentile(p,10,axis=0)
        if max(spread)>.15:raise ValueError("nonuniform patch: "+tag)
        linear=np.where(median<=.04045,median/12.92,((median+.055)/1.055)**2.4)
        rows[tag]=dict(srgb=median.tolist(),linear_rgb=linear.tolist(),spread_p10_p90=spread.tolist(),accepted_pixels=len(p))
    return dict(contract="peri.cad.reference_color.v0.1",patches=rows,base_color_overrides={k:r["linear_rgb"] for k,r in rows.items()},pass_=bool(rows),limitations="Explicit selected patches, assumes color-calibrated diffuse illumination; measures apparent color, not intrinsic albedo or roughness/metalness.")
def main():
    p=argparse.ArgumentParser();p.add_argument("config",type=Path);p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    r=estimate(json.loads(a.config.read_text(encoding="utf-8-sig")),a.source)
    with a.out.open("x") as f:json.dump(r,f,indent=2)
    print(json.dumps(r));return 0 if r["pass_"] else 1
if __name__=="__main__":raise SystemExit(main())
