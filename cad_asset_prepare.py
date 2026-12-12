"""One-shot post-CAD asset preparation with measured LOD selection.
Uses existing tools and validated inputs; no production writes or engine import.
"""
import argparse,json,hashlib,subprocess,time,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()
def run(uv,cad,config,out,blender):
    uv,cad,config,out=map(lambda p:p.resolve(),(uv,cad,config,out))
    m=read(cad/"result.json")
    if not m["pass"]:raise ValueError("CAD receipt failed")
    inputs=[uv,cad/"result.json",config]+[cad/p["step"] for p in m["parts"]]
    hashes={str(p):sha(p) for p in inputs}
    out.mkdir(parents=True,exist_ok=False);start=time.perf_counter();rows=[]
    report=dict(contract="peri.cad.asset_prepare.v0.1",inputs=hashes,stages=rows,pass_=False,limitations="Synthetic tested workflow; material bake on full atlas, selected LOD retains UVs but its texture distortion is not validated; collision boxes are candidates only; no engine import.")
    def save():
        report["elapsed_s"]=time.perf_counter()-start;(out/"result.json").write_text(json.dumps(report,indent=2))
    def stage(name,cmd,receipt):
        t=time.perf_counter();row=dict(name=name,pass_=False);rows.append(row)
        try:
            with (out/(name+".log")).open("x",encoding="utf-8") as f:
                proc=subprocess.run(list(map(str,cmd)),cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=300)
            row["exit_code"]=proc.returncode
            if proc.returncode:raise RuntimeError("stage exit failure")
            r=read(receipt)
            if r.get("pass_") is not True:raise RuntimeError("receipt failed")
            row["receipt"]=str(receipt.relative_to(out));row["receipt_sha256"]=sha(receipt);row["pass_"]=True
        except Exception as e:row["error"]=str(e);raise
        finally:row["elapsed_s"]=time.perf_counter()-t;save()
    def b(script,*args):return [blender,"-b","--factory-startup","--python-exit-code","1","--python",ROOT/script,"--",*args]
    try:
        stage("01_gameprep",b("cad_gameprep.py",uv,out/"gameprep",config),out/"gameprep/result.json")
        stage("02_lod_quality",b("cad_lod_quality.py",out/"gameprep",out/"lod_quality"),out/"lod_quality/result.json")
        stage("03_lod_select",b("cad_lod_select.py",out/"gameprep",out/"lod_quality",out/"lod_selected"),out/"lod_selected/result.json")
        stage("04_bake",b("cad_material_bake.py",out/"gameprep/atlas.blend",out/"bake"),out/"bake/result.json")
        stage("05_collision",[sys.executable,ROOT/"cad_box_decomposition.py",cad,"--budget","4","--out",out/"collision"],out/"collision/result.json")
        if any(sha(p)!=hashes[str(p)] for p in inputs):raise RuntimeError("input changed")
        products=[out/"bake/asset_baked.glb",out/"lod_selected/asset_lod.glb",out/"collision/collision.obj",out/"bake/asset_baked.blend"]
        report["outputs"]={str(p.relative_to(out)):sha(p) for p in products};report["pass_"]=True
    except Exception as e:report["error"]=str(e)
    finally:save()
    print(json.dumps(dict(passed=report["pass_"],stages=len(rows),passed_stages=sum(x["pass_"] for x in rows),elapsed_s=report["elapsed_s"],error=report.get("error"))))
    return 0 if report["pass_"] else 1
def main():
    p=argparse.ArgumentParser();p.add_argument("--uv",type=Path,required=True);p.add_argument("--cad",type=Path,required=True);p.add_argument("--config",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--blender",default=shutil.which("blender"));a=p.parse_args()
    if not a.blender:p.error("Blender required")
    return run(a.uv,a.cad,a.config,a.out,a.blender)
if __name__=="__main__":raise SystemExit(main())
