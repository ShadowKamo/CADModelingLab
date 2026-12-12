"""Select cheapest per-part OCCT tessellation that passes topology and volume gates."""
import argparse,json,shutil,time,hashlib
from pathlib import Path
import cadquery as cq
from cad_features import precise_volume
from cad_toolkit import stl_metrics
LEVELS=[(.5,.35),(.2,.22),(.1,.15),(.03,.07)]
def main():
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("--out",type=Path,required=True);p.add_argument("--max-volume-error",type=float,default=.01);a=p.parse_args()
    if not 0<a.max_volume_error<=.02:raise ValueError("max-volume-error must be in (0,.02]")
    source=json.loads((a.source/"result.json").read_text());assert source["pass"],"source not validated"
    a.out.mkdir(parents=True,exist_ok=False);t=time.perf_counter();rows=[]
    for row in source["parts"]:
        name=row["part"];step=a.source/row["step"];shutil.copyfile(step,a.out/row["step"]);trials=[];chosen=None
        for i,(tol,angle) in enumerate(LEVELS):
            solid=cq.importers.importStep(str(step)).val();vol,error=precise_volume(solid)
            assert solid.isValid() and len(solid.Solids())==1 and vol>0 and abs(error)<1e-6
            path=a.out/f"{name}_trial_{i}.stl";solid.exportStl(str(path),tolerance=tol,angularTolerance=angle,ascii=False,relative=False)
            m=stl_metrics(path);err=abs(m["signed_volume_mm3"]-vol)/vol
            ok=m["degenerate"]==m["boundary_edges"]==m["nonmanifold_edges"]==0 and err<=a.max_volume_error
            trials.append(dict(level=i,tolerance_mm=tol,angle_rad=angle,volume_error=err,mesh=m,passed=ok))
            if ok and (chosen is None or m["triangles"]<chosen["mesh"]["triangles"]):chosen=trials[-1]
        if chosen:
            path=a.out/f"{name}_trial_{chosen['level']}.stl";shutil.copyfile(path,a.out/row["stl"])
        rows.append(dict(part=name,step=row["step"],stl=row["stl"],chosen=chosen,trials=trials,pass_=chosen is not None))
    m=dict(contract="peri.cad.tessellation.v0.1",parts=rows,pass_=all(r["pass_"] for r in rows),elapsed_s=time.perf_counter()-t,max_volume_error=a.max_volume_error,limitations="volume/topology gate, no independent surface deviation or silhouette gate; per-part selection, not local custom remeshing")
    m["pass"]=m.pop("pass_")
    for r in rows:r["pass"]=r.pop("pass_")
    (a.out/"result.json").write_text(json.dumps(m,indent=2));print(json.dumps(dict(passed=m["pass"],triangles=sum(r["chosen"]["mesh"]["triangles"] for r in rows if r["chosen"]),seconds=m["elapsed_s"],levels=[r["chosen"]["level"] if r["chosen"] else None for r in rows])));return 0 if m["pass"] else 1
if __name__=="__main__":raise SystemExit(main())
