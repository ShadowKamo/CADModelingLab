"""Evidence-based CAD asset quality report. Does not conflate geometric tests with visual approval."""
import argparse,json,hashlib
from pathlib import Path
def read(p):return json.loads((p/"result.json").read_text(encoding="utf-8-sig"))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def report(paths,out):
    geo=read(paths["geometry"]);finish=read(paths["finish"]);lod=read(paths["lod"]);prep=read(paths["prepare"])
    checks=[
      dict(name="UV sampled overlap",value=geo["overlap_samples"],threshold=0,pass_=geo["overlap_samples"]==0),
      dict(name="AO coverage",value=geo["ao_pixels"],threshold=">0",pass_=geo["ao_pixels"]>0),
      dict(name="Wear coverage",value=finish["wear_coverage"],threshold="0.001..0.20",pass_=.001<finish["wear_coverage"]<.20),
      dict(name="LOD worst-view silhouette",value=min(p["min_iou"] for p in lod["parts"]),threshold=.95,pass_=min(p["min_iou"] for p in lod["parts"])>=.95),
      dict(name="Preparation stages",value=sum(s["pass_"] for s in prep["stages"]),threshold=len(prep["stages"]),pass_=all(s["pass_"] for s in prep["stages"])),
    ]
    r=dict(contract="peri.cad.asset_quality.v0.1",checks=checks,passed_checks=sum(c["pass_"] for c in checks),total_checks=len(checks),visual_review="NOT PERFORMED",engine_import="NOT PERFORMED",manufacturing_truth="NOT CERTIFIED",pass_=all(c["pass_"] for c in checks),limitations="Measured checks are limited to supplied synthetic industrial fixture; wear plausibility, texture appearance, LOD shading, collision behavior and engine import need human review.")
    r["evidence"]={k:sha(v/"result.json") for k,v in paths.items()}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x") as f:json.dump(r,f,indent=2)
    print(json.dumps(r));return 0 if r["pass_"] else 1
def main():
    p=argparse.ArgumentParser();p.add_argument("--geometry",type=Path,required=True);p.add_argument("--finish",type=Path,required=True);p.add_argument("--lod",type=Path,required=True);p.add_argument("--prepare",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    return report(dict(geometry=a.geometry,finish=a.finish,lod=a.lod,prepare=a.prepare),a.out)
if __name__=="__main__":raise SystemExit(main())
