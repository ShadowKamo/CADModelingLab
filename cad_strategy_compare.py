"""Compare scoped CAD strategy receipts only when calibrated target hashes match.
No global ranking across dissimilar tasks; failed runs remain visible.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def compare(c):
    rows=[];target=Path(c["target"]);ref={v:np.asarray(Image.open(target/(v+".png")).convert("L"))>127 for v in ("front","side","top")}
    hashes={v:digest(target/(v+".png")) for v in ref}
    for spec in c["runs"]:
        d=Path(spec["path"]);r=json.loads((d/"pipeline_result.json").read_text())
        recorded={Path(k).name:v for k,v in r["inputs"].items()}
        if any(recorded.get(v+".png")!=h for v,h in hashes.items()):raise ValueError("reference hash mismatch: "+spec["name"])
        row=dict(name=spec["name"],passed=r["pass_"],elapsed_s=r["elapsed_s"],stages_passed=sum(s["pass_"] for s in r["stages"]))
        if r["pass_"]:
            a=json.loads((d/"after/result.json").read_text());u=json.loads((d/"uv/uv_result.json").read_text());s=json.loads((d/"surface.json").read_text())
            row.update(mean_iou=float(np.mean([v["iou"] for v in a["views"].values()])),triangles=sum(p["triangles"] for p in u["parts"]),max_sample_surface_mm=max(p["max_sample_mm"] for p in s["parts"]))
        rows.append(row)
    # Keep a Pareto front rather than arbitrary scalar score.
    valid=[r for r in rows if r["passed"]]
    keys=("elapsed_s","triangles","max_sample_surface_mm")
    def dominates(a,b):
        return a["mean_iou"]>=b["mean_iou"] and all(a[k]<=b[k] for k in keys) and (a["mean_iou"]>b["mean_iou"] or any(a[k]<b[k] for k in keys))
    return dict(contract="peri.cad.strategy_compare.v0.1",target_sha256=hashes,rows=rows,pareto=[a["name"] for a in valid if not any(dominates(b,a) for b in valid if a is not b)],limitations="same reference hashes required; receipt comparison only, no independent visual review or statistically repeated timing")
def main():
    p=argparse.ArgumentParser();p.add_argument("config",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();r=compare(json.loads(a.config.read_text(encoding="utf-8-sig")))
    with a.out.open("x") as f:json.dump(r,f,indent=2)
    print(json.dumps(r));return 0
if __name__=="__main__":raise SystemExit(main())
