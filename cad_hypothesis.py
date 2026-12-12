"""Rank explicit alternative CAD feature constructions against calibrated masks.
Does not infer hidden features, manufacturing history or camera pose.
For decorative industrial asset experiments only.
"""
import argparse,copy,itertools,json,time
from pathlib import Path
import numpy as np
from PIL import Image
from cad_reference_fit import masks, VIEWS, set_at
from cad_features import evaluate
from cad_toolkit import TEMPLATES,build

def variants(config):
    groups=config["groups"]
    if not 1<=len(groups)<=6:raise ValueError("1-6 hypothesis groups")
    names=[g["name"] for g in groups]
    if len(set(names))!=len(names):raise ValueError("duplicate group")
    for g in groups:
        opts=g["options"]
        if not 2<=len(opts)<=8 or len({o["name"] for o in opts})!=len(opts):raise ValueError("2-8 uniquely named options per group")
    total=int(np.prod([len(g["options"]) for g in groups]))
    if total>min(128,int(config.get("max_candidates",64))):raise ValueError("candidate budget exceeded")
    for combo in itertools.product(*(g["options"] for g in groups)):
        recipe=copy.deepcopy(config["recipe"])
        chosen={g["name"]:o["name"] for g,o in zip(groups,combo)}
        for o in combo:
            for edit in o.get("edits",[]):set_at(recipe,edit["path"],copy.deepcopy(edit["value"]))
            recipe["steps"].extend(copy.deepcopy(o.get("append_steps",[])))
            recipe["outputs"].update(o.get("outputs",{}))
        yield chosen,recipe

def load_targets(config,target):
    size=config["size"]
    if not 64<=size<=1024 or not .1<=config["pixels_per_mm"]<=50:raise ValueError("invalid calibration")
    rows={v:np.asarray(Image.open(target/(v+".png")).convert("L"))>127 for v in VIEWS}
    if any(a.shape!=(size,size) or not a.any() or a.all() for a in rows.values()):raise ValueError("invalid mask")
    return rows

def score(ref,got):
    return {v:dict(iou=float(np.count_nonzero(a&got[v])/np.count_nonzero(a|got[v])),
        missing=int(np.count_nonzero(a&~got[v])),excess=int(np.count_nonzero(got[v]&~a))) for v,a in ref.items()}

def run(config,target,out):
    ref=load_targets(config,target);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    rows=[];recipes={};all_masks={}
    train=config.get("training_views",list(VIEWS))
    if not train or len(set(train))!=len(train) or any(v not in VIEWS for v in train):raise ValueError("invalid training views")
    holdout=[v for v in VIEWS if v not in train]
    for i,(chosen,recipe) in enumerate(variants(config)):
        try:
            got=masks(config,recipe);view=score(ref,got)
            row=dict(id=i,choices=chosen,views=view,train_iou=float(np.mean([view[v]["iou"] for v in train])),holdout_iou=float(np.mean([view[v]["iou"] for v in holdout])) if holdout else None,all_iou=float(np.mean([r["iou"] for r in view.values()])),valid=True)
            recipes[i]=recipe;all_masks[i]=got
        except Exception as e:row=dict(id=i,choices=chosen,valid=False,error=str(e)[:250])
        rows.append(row)
    valid=sorted([r for r in rows if r["valid"]],key=lambda r:(-r["train_iou"],r["id"]))
    if not valid:raise RuntimeError("no valid hypotheses")
    best=valid[0];epsilon=float(config.get("ambiguity_iou",.002))
    if not 0<=epsilon<=.05:raise ValueError("invalid ambiguity threshold")
    ties=[r for r in valid if best["train_iou"]-r["train_iou"]<=epsilon]
    group_evidence={}
    for g in config["groups"]:
        group=g["name"];option_rows={}
        for o in g["options"]:
            matching=[r for r in valid if r["choices"][group]==o["name"]]
            option_rows[o["name"]]=max((r["train_iou"] for r in matching),default=None)
        group_evidence[group]=dict(best_scores=option_rows,indistinguishable_options=sorted({r["choices"][group] for r in ties}))
    # The held-out views are reported, never used to select the winner.
    winner=recipes[best["id"]]
    (out/"winner_recipe.json").write_text(json.dumps(winner,indent=2))
    (out/"candidate_scores.json").write_text(json.dumps(rows,indent=2))
    for r in ties:
        (out/f"near_tie_{r['id']:03d}_recipe.json").write_text(json.dumps(recipes[r["id"]],indent=2))
    for v,b in all_masks[best["id"]].items():
        a=ref[v];rgb=np.zeros((*b.shape,3),np.uint8);rgb[a&b]=[170,170,170];rgb[a&~b]=[235,100,75];rgb[b&~a]=[70,160,245]
        Image.fromarray(rgb).save(out/(v+"_overlay.png"))
    parts=evaluate(winner);TEMPLATES["hypothesis"]=lambda _:parts
    geo=build("hypothesis",1,.1,.15,out/"geometry")
    result=dict(contract="peri.cad.hypothesis.v0.1",evaluations=len(rows),valid_candidates=len(valid),training_views=train,holdout_views=holdout,winner=best,near_ties=[r["choices"] for r in ties],feature_evidence=group_evidence,geometry_pass=geo["pass"],pass_=bool(geo["pass"] and best["all_iou"]>=config.get("min_iou",.95)),elapsed_s=time.perf_counter()-start,limitations="explicit bounded hypotheses, no invented features; silhouettes cannot establish hidden construction; winner is tentative when alternatives tie")
    result["pass"]=result.pop("pass_")
    (out/"result.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result));return 0 if result["pass"] else 1
def main():
    p=argparse.ArgumentParser();p.add_argument("config",type=Path);p.add_argument("--target",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    return run(json.loads(a.config.read_text(encoding="utf-8-sig")),a.target,a.out)
if __name__=="__main__":raise SystemExit(main())
