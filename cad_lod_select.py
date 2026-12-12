"""Choose per-component LODs from fixed-view quality evidence, preserving rejected parts."""
import bpy,sys,json
from pathlib import Path
source,quality,out=map(Path,sys.argv[sys.argv.index("--")+1:])
out.mkdir(parents=True,exist_ok=False)
r=json.loads((quality/"result.json").read_text());assert r["pass_"]
bpy.ops.wm.open_mainfile(filepath=str((source/"atlas.blend").resolve()))
base={o.name:o for o in bpy.context.scene.objects if o.type=="MESH"}
def tris(o):return sum(len(p.vertices)-2 for p in o.data.polygons)
baseline=sum(tris(o) for o in base.values());rows=[]
for name,o in base.items():
    options=[(p["triangles"],level["lod"],p["min_iou"]) for level in r["rows"] for p in level["parts"] if p["name"]==name and p["min_iou"]>=r["threshold"]]
    chosen=min(options,default=(tris(o),"atlas",1.))
    if chosen[0]>=tris(o):chosen=(tris(o),"atlas",1.)
    if chosen[1]!="atlas":
        with bpy.data.libraries.load(str((source/(chosen[1]+".blend")).resolve()),link=False) as (src,dst):
            assert name in src.objects;dst.objects=[name]
        obj=dst.objects[0];assert obj.type=="MESH" and tris(obj)==chosen[0]
        o.data=obj.data;o.matrix_world=obj.matrix_world.copy()
        bpy.data.objects.remove(obj,do_unlink=True)
    rows.append(dict(name=name,source=chosen[1],triangles=tris(o),min_iou=chosen[2]))
assert set(base)=={o.name for o in bpy.context.scene.objects if o.type=="MESH"}
bpy.ops.wm.save_as_mainfile(filepath=str((out/"asset_lod.blend").resolve()))
bpy.ops.export_scene.gltf(filepath=str((out/"asset_lod.glb").resolve()),export_format="GLB")
total=sum(p["triangles"] for p in rows)
report=dict(contract="peri.cad.lod_select.v0.1",baseline_triangles=baseline,selected_triangles=total,parts=rows,pass_=all(p["min_iou"]>=r["threshold"] for p in rows) and total<=baseline,limitations="Selection uses previously sampled silhouette scores, not UV distortion or shading quality; source atlas preserved.")
(out/"result.json").write_text(json.dumps(report,indent=2));print(json.dumps(report));assert report["pass_"]
