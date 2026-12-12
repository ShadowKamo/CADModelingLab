"""Prepare per-part UV islands in Blender, preserving source geometry.
Run with Blender --background --python-exit-code 1 --python cad_uv_prepare.py -- SOURCE_BLEND OUT.
"""
import bpy,sys,json,math,hashlib
from pathlib import Path
from mathutils import Vector
from collections import Counter
import numpy as np

source,out=map(Path,sys.argv[sys.argv.index("--")+1:])
out.mkdir(parents=True,exist_ok=False)
bpy.ops.wm.open_mainfile(filepath=str(source.resolve()))
def geometry_signature(o):
    data=o.data
    payload=[[[float(x) for x in v.co] for v in data.vertices],[list(p.vertices) for p in data.polygons], [list(r) for r in o.matrix_world]]
    return hashlib.sha256(json.dumps(payload,separators=(",",":")).encode()).hexdigest()
def uv_self_overlap(o,size=2048):
    m=o.data; m.calc_loop_triangles(); uv=m.uv_layers.active.data
    occ=np.zeros((size,size),np.uint16)
    for t in m.loop_triangles:
        a=np.array([tuple(uv[i].uv) for i in t.loops])
        if not np.isfinite(a).all(): return 999999
        e1=a[1]-a[0]; e2=a[2]-a[0]; det=e1[0]*e2[1]-e1[1]*e2[0]
        if abs(det)<1e-12: continue
        lo=np.clip(np.floor(a.min(0)*size).astype(int),0,size-1); hi=np.clip(np.ceil(a.max(0)*size).astype(int),0,size-1)
        y,x=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        dx=(x+.5)/size-a[0,0]; dy=(y+.5)/size-a[0,1]
        u=(dx*e2[1]-dy*e2[0])/det; v=(e1[0]*dy-e1[1]*dx)/det
        mask=(u>1e-6)&(v>1e-6)&(u+v<1-1e-6)
        occ[y[mask],x[mask]]+=1
    return int((occ>1).sum())
def uv_report(o):
    m=o.data; m.calc_loop_triangles(); uv=m.uv_layers.active.data
    coords=[tuple(x.uv) for x in uv]; zero=0;area=0.
    for t in m.loop_triangles:
        a,b,c=[uv[i].uv for i in t.loops]
        z=abs((b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x))*.5
        zero+=z<1e-12;area+=z
    bounds=[min(x[0] for x in coords),min(x[1] for x in coords),max(x[0] for x in coords),max(x[1] for x in coords)]
    return dict(uv_loops=len(coords),triangles=len(m.loop_triangles),degenerate_uv_triangles=zero,uv_bounds=bounds,uv_area_sum=area,pass_=bool(zero==0 and all(math.isfinite(x) for p in coords for x in p) and min(bounds)>=-1e-5 and max(bounds)<=1.00001))
rows=[]
for o in sorted((o for o in bpy.context.scene.objects if o.type=="MESH"),key=lambda o:o.name):
    before=geometry_signature(o)
    bpy.ops.object.select_all(action="DESELECT");o.select_set(True);bpy.context.view_layer.objects.active=o
    if not o.data.uv_layers:o.data.uv_layers.new(name="UVMap")
    r=None; method="smart_66"
    for ang_deg in (66, 42, 24, 12):
        bpy.ops.object.mode_set(mode="EDIT");bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(ang_deg),island_margin=.004)
        bpy.ops.object.mode_set(mode="OBJECT")
        r=uv_report(o); ov=uv_self_overlap(o)
        method=f"smart_{ang_deg}"
        if r["pass_"] and ov==0:
            break
    else:
        # Final overlap-free fallback for high-curvature surfaces (e.g. helical springs)
        bpy.ops.object.mode_set(mode="EDIT");bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.lightmap_pack(PREF_CONTEXT='ALL_FACES',PREF_PACK_IN_ONE=True,PREF_NEW_UVLAYER=False,PREF_BOX_DIV=48,PREF_MARGIN_DIV=0.14)
        bpy.ops.object.mode_set(mode="OBJECT")
        r=uv_report(o); ov=uv_self_overlap(o)
        method="lightmap_pack"
    r["uv_method"]=method;r["self_overlap_sample_pixels"]=ov;r["name"]=o.name;r["geometry_unchanged"]=before==geometry_signature(o);r["pass"]=r.pop("pass_") and r["geometry_unchanged"];rows.append(r)
if not rows:raise RuntimeError("no mesh objects")
bpy.ops.wm.save_as_mainfile(filepath=str((out/"asset_uv.blend").resolve()))
bpy.ops.export_scene.gltf(filepath=str((out/"asset_uv.glb").resolve()),export_format="GLB",export_texcoords=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str((out/"asset_uv.glb").resolve()))
reimport={o.name:o for o in bpy.context.scene.objects if o.type=="MESH"}
for r in rows:
    o=reimport.get(r["name"])
    r["glb_uv_present"]=bool(o and o.data.uv_layers.active)
    r["glb_triangle_count"]=sum(len(p.vertices)-2 for p in o.data.polygons) if o else None
    r["pass"]=r["pass"] and r["glb_uv_present"] and r["glb_triangle_count"]==r["triangles"]
passed=len(reimport)==len(rows) and all(r["pass"] for r in rows)
(out/"uv_result.json").write_text(json.dumps(dict(contract="peri.cad.uv.v0.1",parts=rows,pass_=passed,limitations="Per-part UVs; no shared atlas, exact overlap certification, texel-density target, seam quality, or material assignment. Geometry signature covers source mesh and transform, not export topology."),indent=2))
print("UV PASS",passed,"parts",len(rows));assert passed
