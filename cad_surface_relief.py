"""Raised rounded decorative relief patterns on an explicitly selected planar CAD region.
Only additive decorative industrial details. Does not infer a safe or suitable face.
"""
import argparse,copy,json,time
from pathlib import Path
import cad_sketch
from cad_features import evaluate,precise_volume
from cad_feature_graph import impact
from cad_toolkit import TEMPLATES,build
def volume(s):return precise_volume(s)[0]
def run(recipe,c,out):
    target=c["output"];base=evaluate(recipe);assert target in base
    count=int(c["count"]);length,width,raised,embed,pitch,radius=map(float,[c[k] for k in ("length_mm","width_mm","height_mm","embed_mm","pitch_mm","corner_radius_mm")])
    cx,cy,z=map(float,c["center_surface_mm"])
    if not 1<=count<=32 or not (0<radius<min(length,width)/2 and 0<embed<=raised and pitch>width and min(length,width,raised)>0):raise ValueError("invalid relief parameters")
    r=copy.deepcopy(recipe);parent=r["outputs"][target];original=base[target].val();rows=[]
    import cadquery as cq
    for i in range(count):
        y=cy+(i-(count-1)/2)*pitch;name="relief_"+str(i)
        ids={s["id"] for s in r["steps"]}
        if any(name+s in ids for s in ("_blank","_pos","_join")):raise ValueError("feature name conflict")
        blank={"id":name+"_blank","op":"box","size":[length,width,raised+embed],"vertical_fillet":radius}
        pos={"id":name+"_pos","op":"translate","source":blank["id"],"offset":[cx,y,z+(raised-embed)/2]}
        # Require the intended shallow embedded portion to be within the original solid.
        temp={"units":"mm","steps":[blank,pos],"outputs":{"detail":pos["id"]}}
        shape=evaluate(temp)["detail"].val()
        intersection=volume(original.intersect(shape));expected=volume(shape)*embed/(raised+embed)
        if abs(intersection-expected)>max(1e-5,expected*.001):raise ValueError("relief not supported by selected planar region")
        join={"id":name+"_join","op":"union","left":parent,"right":pos["id"]}
        r["steps"].extend([blank,pos,join]);parent=join["id"]
        rows.append(dict(feature=name,intersection_mm3=intersection,expected_embed_mm3=expected,added_mm3=volume(shape)-intersection))
    r["outputs"][target]=parent
    parts=evaluate(r);new=parts[target].val();expected=sum(x["added_mm3"] for x in rows);actual=volume(new)-volume(original)
    changes=impact(recipe,r);protected=set(recipe["outputs"])-{target}
    passed=bool(set(changes["unchanged_outputs"])>=protected and len(new.Solids())==1 and abs(actual-expected)<max(1e-4,expected*1e-6))
    out.mkdir(parents=True,exist_ok=False);TEMPLATES["surface_relief"]=lambda _:parts
    geo=build("surface_relief",1,.1,.15,out/"geometry")
    result=dict(contract="peri.cad.decorative_relief.v0.1",details=rows,expected_added_volume_mm3=expected,actual_added_volume_mm3=actual,unchanged_outputs=changes["unchanged_outputs"],geometry_pass=geo["pass"],pass_=passed and geo["pass"],limitations="Explicit planar top region, decorative rounded ribs only; no automatic face detection, manufacturing or functional simulation; recipe-level protection.")
    (out/"recipe.json").write_text(json.dumps(r,indent=2));(out/"result.json").write_text(json.dumps(result,indent=2));print(json.dumps({k:result[k] for k in ("expected_added_volume_mm3","actual_added_volume_mm3","unchanged_outputs","geometry_pass","pass_")}));return 0 if result["pass_"] else 1
def main():
    p=argparse.ArgumentParser();p.add_argument("recipe",type=Path);p.add_argument("config",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    read=lambda x:json.loads(x.read_text(encoding="utf-8-sig"));return run(read(a.recipe),read(a.config),a.out)
if __name__=="__main__":raise SystemExit(main())
