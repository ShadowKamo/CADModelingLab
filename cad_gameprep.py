"""Blender game-prep pilot: shared UV atlas, explicit material tags, LODs and convex proxies.
Source is never overwritten. No Unreal import or production promotion.
"""
import bpy,bmesh,sys,json,math,hashlib
from pathlib import Path
import numpy as np
from mathutils import Vector
source,out,config=map(Path,sys.argv[sys.argv.index("--")+1:])
cfg=json.loads(config.read_text(encoding="utf-8-sig"));out.mkdir(parents=True,exist_ok=False)
bpy.ops.wm.open_mainfile(filepath=str(source.resolve()))
def meshes():return sorted([o for o in bpy.context.scene.objects if o.type=="MESH"],key=lambda o:o.name)
def sig(o):
    return hashlib.sha256(json.dumps([[[float(x) for x in v.co] for v in o.data.vertices],[list(p.vertices) for p in o.data.polygons],[list(r) for r in o.matrix_world]],separators=(",",":")).encode()).hexdigest()
def tris(o):return sum(len(p.vertices)-2 for p in o.data.polygons)
def coords(o):return np.array([tuple(o.matrix_world@v.co) for v in o.data.vertices])
def bounds(o):
    a=coords(o);return np.r_[a.min(0),a.max(0)]
def export(name):
    bpy.ops.export_scene.gltf(filepath=str((out/(name+".glb")).resolve()),export_format="GLB")
def save(name):
    bpy.ops.wm.save_as_mainfile(filepath=str((out/(name+".blend")).resolve()))
original=meshes();assert original
signatures={o.name:sig(o) for o in original}
# Existing UVs are required; pack all selected meshes as one atlas.
bpy.ops.object.select_all(action="DESELECT")
for o in original:
    assert o.data.uv_layers.active
    o.select_set(True)
bpy.context.view_layer.objects.active=original[0]
bpy.ops.object.mode_set(mode="EDIT");bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.select_all(action="SELECT")
bpy.ops.uv.average_islands_scale()
bpy.ops.uv.pack_islands(rotate=True,margin=.0045)
bpy.ops.object.mode_set(mode="OBJECT")
# Sample strict triangle interiors; boundary pixels excluded, not exact overlap proof.
size=512;occ=np.zeros((size,size),np.uint16);zero=0;uv_bounds=True
for o in original:
    m=o.data;m.calc_loop_triangles();uv=m.uv_layers.active.data
    for t in m.loop_triangles:
        a=np.array([tuple(uv[i].uv) for i in t.loops])
        uv_bounds=uv_bounds and bool(np.isfinite(a).all() and a.min()>=-1e-5 and a.max()<=1.00001)
        e1=a[1]-a[0];e2=a[2]-a[0];det=e1[0]*e2[1]-e1[1]*e2[0]
        if abs(det)<1e-12:zero+=1;continue
        lo=np.clip(np.floor(a.min(0)*size).astype(int),0,size-1);hi=np.clip(np.ceil(a.max(0)*size).astype(int),0,size-1)
        y,x=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        dx=(x+.5)/size-a[0,0];dy=(y+.5)/size-a[0,1]
        u=(dx*e2[1]-dy*e2[0])/det;v=(e1[0]*dy-e1[1]*dx)/det
        mask=(u>1e-5)&(v>1e-5)&(u+v<1-1e-5)
        occ[y[mask],x[mask]]+=1
atlas=dict(resolution=size,occupied_pixels=int((occ>0).sum()),overlap_sample_pixels=int((occ>1).sum()),degenerate_uv_triangles=zero,uv_bounds=uv_bounds,geometry_unchanged=all(sig(o)==signatures[o.name] for o in original))
atlas["pass"]=atlas["overlap_sample_pixels"]==zero==0 and uv_bounds and atlas["geometry_unchanged"]
# Explicit authored material categories, no inference.
styles={"cast_metal":((.32,.35,.37,1),.8,.65),"painted_metal":((.16,.26,.31,1),.35,.46),"machined_metal":((.55,.57,.60,1),.85,.30),"polymer":((.18,.18,.18,1),0,.62),"phenolic_composite":((.24,.105,.045,1),0,.52)}
tags=cfg["materials"];assert set(tags)==set(signatures) and all(x in styles for x in tags.values())
for o in original:
    tag=tags[o.name];mat=bpy.data.materials.get("TAG_"+tag) or bpy.data.materials.new("TAG_"+tag);mat.use_nodes=True
    color,metal,rough=styles[tag];node=mat.node_tree.nodes.get("Principled BSDF");node.inputs["Base Color"].default_value=color;node.inputs["Metallic"].default_value=metal;node.inputs["Roughness"].default_value=rough
    o.data.materials.clear();o.data.materials.append(mat);o["material_class"]=tag
save("atlas");export("atlas")
# Generate distinct LOD files from source atlas, not chained decimation.
lods=[]
for ratio in cfg["lod_ratios"]:
    assert 0<ratio<1
    bpy.ops.wm.open_mainfile(filepath=str((out/"atlas.blend").resolve()))
    rows=[]
    for o in meshes():
        before=tris(o);bb=bounds(o);bpy.context.view_layer.objects.active=o
        modifier=o.modifiers.new("LOD_decimate","DECIMATE");modifier.ratio=ratio
        bpy.ops.object.modifier_apply(modifier=modifier.name)
        after=tris(o);error=float(np.max(np.abs(bounds(o)-bb)));limit=float(cfg["lod_max_bounds_error_m"])
        rows.append(dict(name=o.name,original_triangles=before,triangles=after,bounds_error_m=error,pass_=bool(0<after<=before and error<=limit)))
    label="lod_"+str(round(ratio*100));save(label);export(label)
    lods.append(dict(ratio=ratio,parts=rows,pass_=all(r["pass_"] for r in rows)))
# One convex hull per original component, validates containment of original vertices.
bpy.ops.wm.open_mainfile(filepath=str((out/"atlas.blend").resolve()))
collision=[]
for o in meshes():
    pts=coords(o)*1000.;old=o.data
    bm=bmesh.new()
    for p in pts:bm.verts.new(p)
    res=bmesh.ops.convex_hull(bm,input=list(bm.verts),use_existing_faces=False)
    discard=list(set(res["geom_unused"]+res["geom_interior"]))
    if discard:bmesh.ops.delete(bm,geom=discard,context="VERTS")
    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    center=np.mean([tuple(v.co) for v in bm.verts],axis=0)
    maxoutside=0.
    for f in bm.faces:
        normal=np.array(f.normal);p=np.array(f.verts[0].co)
        if np.dot(normal,center-p)>0:normal=-normal
        maxoutside=max(maxoutside,float(np.max((pts-p)@normal)))
    closed=all(e.is_manifold for e in bm.edges);hullvol=abs(bm.calc_volume())
    attempted_outside=maxoutside/1000.; attempted_tris=sum(len(f.verts)-2 for f in bm.faces); kind="convex_hull"
    if not closed or hullvol<=0 or attempted_outside>1e-6 or attempted_tris>128:
        bm.free();bm=bmesh.new();lo=pts.min(0);hi=pts.max(0)
        verts=[bm.verts.new((x,y,z)) for z in (lo[2],hi[2]) for y in (lo[1],hi[1]) for x in (lo[0],hi[0])]
        for f in ((0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)):bm.faces.new([verts[i] for i in f])
        bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));closed=all(e.is_manifold for e in bm.edges);hullvol=abs(bm.calc_volume())
        maxoutside=max(0.,float(np.max(lo-pts)),float(np.max(pts-hi)));kind="bounding_box_fallback"
    for v in bm.verts:v.co /= 1000.
    maxoutside/=1000.;hullvol/=1e9
    mesh=bpy.data.meshes.new("proxy_"+o.name);bm.to_mesh(mesh);bm.free()
    name=o.name;o.data=mesh;o.matrix_world.identity();o.name="PROXY_"+name
    collision.append(dict(name=name,kind=kind,attempted_hull_triangles=attempted_tris,attempted_hull_outside_m=attempted_outside,triangles=tris(o),max_outside_m=maxoutside,closed=closed,volume_m3=hullvol,pass_=closed and hullvol>0 and maxoutside<=1e-6))
save("collision");export("collision")
passed=atlas["pass"] and all(r["pass_"] for r in lods) and all(r["pass_"] for r in collision)
result=dict(contract="peri.cad.gameprep.v0.1",atlas=atlas,materials=tags,lods=lods,collision=collision,pass_=passed,limitations="Sampled atlas overlap only; LOD bounds gate not silhouette validation; convex proxies may fill recesses; tags are authored, not inferred; no Unreal import.")
(out/"result.json").write_text(json.dumps(result,indent=2));print("GAME PREP PASS",passed);assert passed


