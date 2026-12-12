"""Headless Blender import of named CAD parts, mm->m, native blend and GLB."""
import bpy,sys,json
from pathlib import Path
from mathutils import Vector
args=sys.argv[sys.argv.index("--")+1:]
source,out=map(Path,args)
m=json.loads((source/"result.json").read_text());assert m["pass"],"source failed validation"
out.mkdir(parents=True,exist_ok=False)
bpy.ops.wm.read_factory_settings(use_empty=True)
rows=[]
for part in m["parts"]:
    path=source/part["stl"];before=set(bpy.data.objects)
    bpy.ops.wm.stl_import(filepath=str(path))
    created=[x for x in bpy.data.objects if x not in before and x.type=="MESH"];assert len(created)==1
    obj=created[0];obj.name=part["part"];obj.data.name=obj.name+"_mesh"
    obj.scale=(.001,.001,.001)
    bpy.context.view_layer.objects.active=obj;bpy.ops.object.select_all(action="DESELECT");obj.select_set(True)
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    bpy.context.view_layer.update()
    rows.append(dict(name=obj.name,dimensions_m=list(obj.dimensions),vertices=len(obj.data.vertices),triangles=sum(len(p.vertices)-2 for p in obj.data.polygons)))
scene=bpy.context.scene;scene.unit_settings.system="METRIC";scene.unit_settings.scale_length=1
bpy.ops.wm.save_as_mainfile(filepath=str(out/"asset.blend"))
bpy.ops.export_scene.gltf(filepath=str(out/"asset.glb"),export_format="GLB")
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(out/"asset.glb"))
reimport={o.name:o for o in bpy.data.objects if o.type=="MESH"}
for r in rows:
    obj=reimport.get(r["name"]);assert obj is not None
    r["reimport_triangles"]=sum(len(p.vertices)-2 for p in obj.data.polygons)
    r["reimport_dimension_error_m"]=max(abs(a-b) for a,b in zip(r["dimensions_m"],obj.dimensions))
passed=len(reimport)==len(rows) and all(r["triangles"]==r["reimport_triangles"] and r["reimport_dimension_error_m"]<1e-5 for r in rows)
(out/"bridge_result.json").write_text(json.dumps(dict(contract="peri.cad.blender.v0.1",parts=rows,pass_=passed,units="m",limitations="no UVs, collision, materials or Unreal import"),indent=2))
print("BRIDGE PASS",passed,"parts",len(rows));assert passed
