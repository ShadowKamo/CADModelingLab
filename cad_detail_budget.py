"""Advisory screen-space detail budget. No automatic deletion or promotion."""
import argparse,json,math
from pathlib import Path
def recommend(c):
    fov=float(c["vertical_fov_deg"]);height=int(c["viewport_height_px"]);distance=float(c["nearest_review_distance_m"])
    if not 1<fov<179 or height<64 or distance<=0:raise ValueError("invalid viewing budget")
    focal=height/(2*math.tan(math.radians(fov)/2));rows=[]
    for feature in c["features"]:
        width=float(feature["width_mm"]);relief=float(feature["relief_mm"])
        if width<=0 or relief<0:raise ValueError("invalid feature dimensions")
        w=focal*width/1000/distance;h=focal*relief/1000/distance
        required=feature.get("silhouette_or_contact_critical")
        if required is not False:decision="retain_geometry"
        elif h>=2:decision="retain_geometry"
        elif w>=1:decision="candidate_for_normal_height"
        else:decision="candidate_for_material_detail"
        rows.append(dict(name=feature["name"],projected_width_px=w,projected_relief_px=h,recommendation=decision))
    return dict(contract="peri.cad.detail_budget.v0.1",features=rows,pass_=True,limitations="Approximate screen-space sizing at supplied distance; orientation, parallax, shadows, contact and visual review can override; no automatic geometry removal.")
def main():
    p=argparse.ArgumentParser();p.add_argument("config",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    r=recommend(json.loads(a.config.read_text(encoding="utf-8-sig")))
    with a.out.open("x") as f:json.dump(r,f,indent=2)
    print(json.dumps(r));return 0
if __name__=="__main__":raise SystemExit(main())
