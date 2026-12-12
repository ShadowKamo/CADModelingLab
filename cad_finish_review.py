"""Owner basecolor atlas finish review, separate immutable source fixtures."""
import argparse,json,hashlib,uuid,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def run(amount):
    if not math.isfinite(amount) or not 0<=amount<=1:raise ValueError("finish blend must be 0..1")
    base=ROOT/"runs/reference_bake_01";fin=ROOT/"runs/material_finish_verified_20261126"
    b=read(base/"result.json");f=read(fin/"result.json")
    if not b.get("pass_") or not f.get("pass_"):raise ValueError("fixture receipt failed")
    if hashlib.sha256((base/"basecolor.png").read_bytes()).hexdigest()!=f["source_base_sha256"]:raise ValueError("source mismatch")
    def image(p):return np.asarray(Image.open(p).convert("RGB"),dtype=np.float32)/255
    a=image(base/"basecolor.png");z=image(fin/"basecolor.png")
    if a.shape!=z.shape:raise ValueError("atlas dimensions differ")
    def linear(v):return np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
    v=linear(a)*(1-amount)+linear(z)*amount
    rgb=np.where(v<=.0031308,12.92*v,1.055*v**(1/2.4)-.055)
    out=ROOT/"runs"/("owner_finish_"+uuid.uuid4().hex);out.mkdir()
    im=Image.fromarray(np.uint8(np.clip(np.rint(rgb*255),0,255)));im.save(out/"basecolor_review.png")
    sheet=Image.new("RGB",(1024,550),(24,29,34));d=ImageDraw.Draw(sheet)
    for x,label,img in [(0,"ORIGINAL ATLAS",Image.open(base/"basecolor.png")),(512,"FINISH BLEND "+str(round(amount*100))+"%",im)]:
        sheet.paste(img.convert("RGB").resize((512,512),Image.Resampling.LANCZOS),(x,38));d.text((x+12,12),label,fill=(220,224,230))
    sheet.save(out/"comparison.png")
    r=dict(contract="peri.lab.finish_review.v1",blend=amount,pass_=True,scope="Basecolor atlas review only; blends all finish changes, not physical wear simulation. No roughness, normal, geometry, or production changes.")
    (out/"result.json").write_text(json.dumps(r,indent=2))
    return dict(output=str(out),preview=str(out/"comparison.png"),comparison_image=str(out/"basecolor_review.png"),receipt=r,scope=r["scope"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("amount",type=float);a=p.parse_args();print(json.dumps(run(a.amount)))
