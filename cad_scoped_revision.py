"""Evaluate scoped feature revisions for decorative industrial assets.
Locks protect recipe dependencies, not an external asset or file.
"""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
from cad_feature_graph import impact
from cad_hypothesis import load_targets,score
from cad_reference_fit import masks,set_at
from cad_features import evaluate
from cad_toolkit import TEMPLATES,build

def run(c,target,out):
    base=c["recipe"];locked=set(c.get("locked_outputs",[]));editable=set(c["editable_features"])
    ids={s["id"] for s in base["steps"]}
    if not editable or not editable<=ids or not locked<=set(base["outputs"]):raise ValueError("unknown edit scope or lock")
    if not 1<=len(c["candidates"])<=64:raise ValueError("candidate budget")
    train=c.get("training_views",["front","top"]);ref=load_targets(c,target)
    if not train or len(set(train))!=len(train) or not set(train)<=set(ref):raise ValueError("training views")
    start=time.perf_counter();out.mkdir(parents=True,exist_ok=False)
    baseline=score(ref,masks(c,base));mean=lambda scores:float(np.mean([scores[v]["iou"] for v in train]))
    results=[];eligible=[]
    for i,proposal in enumerate(c["candidates"]):
        row={"id":i,"name":proposal["name"],"accepted":False};recipe=copy.deepcopy(base)
        try:
            for edit in proposal["edits"]:
                path=edit["path"]
                if len(path)<3 or path[0]!="steps" or not isinstance(path[1],int) or path[1]<0 or path[1]>=len(base["steps"]) or path[2] in ("id","op","source","left","right"):raise ValueError("only existing feature parameter edits allowed")
                set_at(recipe,path,copy.deepcopy(edit["value"]))
            change=impact(base,recipe);row["impact"]=change
            violation=sorted(locked&set(change["changed_outputs"]))
            if violation:raise ValueError("locked output changed: "+",".join(violation))
            if not set(change["direct_changes"])<=editable:raise ValueError("outside allowed feature scope")
            if not change["direct_changes"]:raise ValueError("no effective change")
            views=score(ref,masks(c,recipe));row["views"]=views
            row["training_gain"]=mean(views)-mean(baseline)
            if row["training_gain"]<=float(c.get("min_gain",.0001)):raise ValueError("no meaningful training improvement")
            if any(views[v]["iou"]+1e-9<baseline[v]["iou"] for v in ref):raise ValueError("regression in reference view")
            row["accepted"]=True
            eligible.append((row,recipe))
        except Exception as e:row["reason"]=str(e)[:250]
        results.append(row)
    (out/"candidate_scores.json").write_text(json.dumps(results,indent=2))
    final={"contract":"peri.cad.scoped_revision.v0.1","baseline":baseline,"training_views":train,"locked_outputs":sorted(locked),"evaluations":len(results),"accepted":len(eligible),"pass":False,"limitations":"locks certify unchanged explicit recipe dependencies, not geometric identity across software versions; calibrated silhouette agreement is not full 3D correctness"}
    if eligible:
        winner,recipe=max(eligible,key=lambda pair:pair[0]["training_gain"])
        (out/"winner_recipe.json").write_text(json.dumps(recipe,indent=2))
        parts=evaluate(recipe);TEMPLATES["scoped_revision"]=lambda _:parts
        geo=build("scoped_revision",1,.1,.15,out/"geometry")
        final.update(winner=winner,geometry_pass=geo["pass"],pass_=geo["pass"])
        final["pass"]=final.pop("pass_")
    final["elapsed_s"]=time.perf_counter()-start
    (out/"result.json").write_text(json.dumps(final,indent=2));print(json.dumps({k:final[k] for k in ("evaluations","accepted","pass","elapsed_s")}));return 0 if final["pass"] else 1
def main():
    p=argparse.ArgumentParser();p.add_argument("config",type=Path);p.add_argument("--target",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    return run(json.loads(a.config.read_text(encoding="utf-8-sig")),a.target,a.out)
if __name__=="__main__":raise SystemExit(main())
