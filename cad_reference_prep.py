"""Prepare silhouettes from controlled-background orthographic reference images.
The user supplies calibration and background color. No camera or hidden geometry inference.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label, binary_fill_holes
from cad_reference_fit import VIEWS

def segment(rgb,background,threshold,min_component,fill_holes=False):
    rgb=np.asarray(rgb,dtype=np.float32);bg=np.asarray(background,dtype=np.float32)
    if rgb.ndim!=3 or rgb.shape[2]!=3 or bg.shape!=(3,) or not 0<threshold<=441 or min_component<1:raise ValueError("invalid segmentation settings")
    distance=np.linalg.norm(rgb-bg,axis=2)
    raw=distance>=threshold
    labs,n=label(raw,np.ones((3,3),dtype=np.uint8))
    sizes=np.bincount(labs.ravel());sizes[0]=0
    mask=(sizes>=min_component)[labs]
    if fill_holes:mask=binary_fill_holes(mask)
    if not mask.any() or mask.all():raise ValueError("empty or full foreground")
    if mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any():raise ValueError("foreground touches frame edge; calibration or background may be wrong")
    yy,xx=np.nonzero(mask)
    return mask,dict(components_detected=int(n),components_retained=int(np.count_nonzero(sizes>=min_component)),foreground_pixels=int(mask.sum()),removed_pixels=int(np.count_nonzero(raw&~mask)),bounds_px=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())])
def prep(config,source,out):
    size=config["size"]
    if not 64<=size<=1024 or not .1<=config["pixels_per_mm"]<=50:raise ValueError("invalid calibrated frame")
    if len(config["origin_mm"])!=3 or not np.isfinite(config["origin_mm"]).all():raise ValueError("invalid origin")
    out.mkdir(parents=True,exist_ok=False);rows={}
    for v in VIEWS:
        spec=config["views"][v]
        im=Image.open(source/spec["file"]).convert("RGB")
        if "crop" in spec:im=im.crop(tuple(spec["crop"]))
        # No arbitrary stretching or per-view normalization: input crop must already match calibrated raster.
        if im.size!=(size,size):raise ValueError("crop must match calibrated size")
        rgb=np.asarray(im);mask,info=segment(rgb,spec["background_rgb"],spec.get("threshold",35),spec.get("min_component_px",8),spec.get("fill_holes",False))
        Image.fromarray(np.uint8(mask)*255).save(out/(v+".png"))
        preview=rgb.copy();preview[~mask]=(preview[~mask].astype(float)*.35).astype(np.uint8)
        Image.fromarray(preview).save(out/(v+"_preview.png"));rows[v]=info
    result=dict(contract="peri.cad.reference_prep.v0.1",pass_=True,size=size,pixels_per_mm=config["pixels_per_mm"],origin_mm=config["origin_mm"],views=rows,limitations="controlled background thresholding; manual calibration/crop; no perspective correction or automatic segmentation of cluttered photographs")
    (out/"preparation.json").write_text(json.dumps(result,indent=2));return result
def main():
    p=argparse.ArgumentParser();p.add_argument("config",type=Path);p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    r=prep(json.loads(a.config.read_text(encoding="utf-8-sig")),a.source,a.out);print(json.dumps(r));return 0
if __name__=="__main__":raise SystemExit(main())
