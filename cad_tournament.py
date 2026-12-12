"""One-shot scoped CAD refinement pipeline for decorative industrial game assets.
No deployment, watcher, or asset overwrite. Every stage must pass its existing gate.
"""
import argparse,hashlib,json,subprocess,sys,time,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def run(config,target,out,blender):
    config,target,out=config.resolve(),target.resolve(),out.resolve()
    c=read(config);out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();rows=[]
    inputs=[config]+[target/(v+".png") for v in ("front","side","top")]
    report=dict(contract="peri.cad.tournament.v0.1",pass_=False,stages=rows,inputs={str(p):sha(p) for p in inputs},limitations="scoped supplied candidate edits, calibrated masks, synthetic validation; no production promotion, photogrammetry, texture authoring, exact UV overlap or collision certification")
    def save():
        report["elapsed_s"]=time.perf_counter()-start
        (out/"pipeline_result.json").write_text(json.dumps(report,indent=2))
    def stage(name,command,receipt=None,field="pass"):
        t=time.perf_counter()
        row=dict(name=name,command=list(map(str,command)),pass_=False)
        rows.append(row)
        log=out/(name+".log")
        try:
            with log.open("x",encoding="utf-8") as f:
                process=subprocess.run(list(map(str,command)),cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=240)
            row["exit_code"]=process.returncode
            if process.returncode:raise RuntimeError("nonzero exit")
            if receipt is not None:
                value=read(receipt)
                row["receipt"]=str(receipt.relative_to(out))
                row["receipt_sha256"]=sha(receipt)
                if value.get(field) is not True:raise RuntimeError("receipt failed")
            row["pass_"]=True
        except Exception as e:
            row["error"]=str(e)
            raise
        finally:
            row["elapsed_s"]=time.perf_counter()-t;save()
    py=sys.executable
    def python(script,*args):return [py,ROOT/script,*args]
    def bscript(script,*args):return [blender,"-b","--factory-startup","--python-exit-code","1","--python",ROOT/script,"--",*args]
    try:
        stage("01_discrepancy",python("cad_feature_graph.py","inspect",config,"--target",target,"--out",out/"before"))
        stage("02_revision",python("cad_scoped_revision.py",config,"--target",target,"--out",out/"revision"),out/"revision/result.json")
        stage("03_refined_discrepancy",python("cad_feature_graph.py","inspect",config,"--recipe",out/"revision/winner_recipe.json","--target",target,"--out",out/"after"))
        stage("04_tessellation",python("cad_tessellation.py",out/"revision/geometry","--out",out/"optimized"),out/"optimized/result.json")
        stage("05_surface_gate",python("cad_surface_audit.py","audit",out/"optimized","--out",out/"surface.json","--samples","96","--max-error-mm","0.5"),out/"surface.json","pass_")
        stage("06_blender",bscript("cad_blender_bridge.py",out/"optimized",out/"blender"),out/"blender/bridge_result.json","pass_")
        stage("07_uv",bscript("cad_uv_prepare.py",out/"blender/asset.blend",out/"uv"),out/"uv/uv_result.json","pass_")
        if any(sha(p)!=report["inputs"][str(p)] for p in inputs):raise RuntimeError("input changed during run")
        report["outputs"]={str(p.relative_to(out)):sha(p) for p in [out/"revision/winner_recipe.json",out/"optimized/result.json",out/"uv/asset_uv.blend",out/"uv/asset_uv.glb"]}
        report["pass_"]=True
    except Exception as e:report["error"]=str(e)
    finally:save()
    print(json.dumps(dict(passed=report["pass_"],stages=len(rows),passed_stages=sum(x["pass_"] for x in rows),elapsed_s=report["elapsed_s"],error=report.get("error"))))
    return 0 if report["pass_"] else 1
def main():
    p=argparse.ArgumentParser();p.add_argument("config",type=Path);p.add_argument("--target",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--blender",default=shutil.which("blender"));a=p.parse_args()
    if not a.blender:p.error("Blender not found")
    return run(a.config,a.target,a.out,a.blender)
if __name__=="__main__":raise SystemExit(main())
