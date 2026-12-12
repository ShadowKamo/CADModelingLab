"""Three-view controlled material comparison with identical neutral studio lighting."""
import bpy,sys,json,hashlib
from pathlib import Path
import numpy as np
from mathutils import Vector
args=sys.argv[sys.argv.index("--")+1:];source,finish,out=map(Path,args)
out.mkdir(parents=True,exist_ok=False);bpy.ops.wm.open_mainfile(filepath=str(source.resolve()))
objects=sorted([o for o in bpy.context.scene.objects if o.type=="MESH"],key=lambda o:o.name);assert objects
def geomhash():
    h=hashlib.sha256()
    for o in objects:
        h.update(o.name.encode())
        for v in o.data.vertices:h.update(np.asarray(v.co,dtype="<f8").tobytes())
        for p in o.data.polygons:h.update(np.asarray(p.vertices,dtype="<i8").tobytes())
        h.update(np.asarray(o.matrix_world,dtype="<f8").tobytes())
    return h.hexdigest()
before_hash=geomhash();scene=bpy.context.scene
scene.render.engine="BLENDER_EEVEE";scene.eevee.taa_render_samples=64
scene.render.resolution_x=1280;scene.render.resolution_y=960;scene.render.resolution_percentage=100
scene.render.image_settings.file_format="PNG";scene.render.image_settings.color_mode="RGB";scene.render.film_transparent=False
scene.view_settings.view_transform="AgX";scene.view_settings.exposure=-.4
if scene.world is None:scene.world=bpy.data.worlds.new("QC_World")
scene.world.use_nodes=True;scene.world.node_tree.nodes["Background"].inputs[0].default_value=(.12,.13,.15,1);scene.world.node_tree.nodes["Background"].inputs[1].default_value=.12
lo=np.min([[min((o.matrix_world@v.co)[i] for v in o.data.vertices) for i in range(3)] for o in objects],axis=0);hi=np.max([[max((o.matrix_world@v.co)[i] for v in o.data.vertices) for i in range(3)] for o in objects],axis=0)
center=(lo+hi)/2;dim=max(hi-lo);assert dim>0
def aim(o,pt):o.rotation_euler=(Vector(pt)-o.location).to_track_quat("-Z","Y").to_euler()
camdata=bpy.data.cameras.new("QC_Camera");cam=bpy.data.objects.new("QC_Camera",camdata);scene.collection.objects.link(cam);camdata.type="ORTHO";camdata.ortho_scale=dim*1.35;scene.camera=cam
def area(name,offset,power,size,color):
    d=bpy.data.lights.new(name,"AREA");d.energy=power*dim;d.shape="DISK";d.size=size*dim;d.color=color;o=bpy.data.objects.new(name,d);scene.collection.objects.link(o);o.location=Vector(center)+Vector(offset)*dim;aim(o,center)
area("QC_Key",(1.2,-1.8,2.4),32,.9,(1.,.91,.82));area("QC_Fill",(-2.,-.4,1.),14,1.4,(.72,.83,1.));area("QC_Rim",(.4,2.,1.8),28,.75,(1.,1.,1.))
bpy.ops.mesh.primitive_plane_add(size=dim*8,location=(center[0],center[1],lo[2]-dim*.025));floor=bpy.context.object;floor.name="QC_Ground"
fm=bpy.data.materials.new("QC_Ground_Matte");fm.use_nodes=True;fb=fm.node_tree.nodes.get("Principled BSDF");fb.inputs["Base Color"].default_value=(.095,.105,.12,1);fb.inputs["Roughness"].default_value=.9;floor.data.materials.append(fm)
views={"oblique":Vector((1.3,-1.8,1.05)),"front":Vector((0,-1,.22)),"side":Vector((1,0,.22))}
def render_state(prefix):
    for name,d in views.items():
        d.normalize();cam.location=Vector(center)+d*dim*3.5;aim(cam,center);scene.render.filepath=str((out/(prefix+"_"+name+".png")).resolve());bpy.ops.render.render(write_still=True)
    # retain compatibility names for report scripts
    import shutil;shutil.copyfile(out/(prefix+"_oblique.png"),out/(prefix+".png"))
render_state("before")
for o in objects:
    m=bpy.data.materials.new("QC_Finished_"+o.name);m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;n.clear()
    output=n.new("ShaderNodeOutputMaterial");bs=n.new("ShaderNodeBsdfPrincipled");l.new(bs.outputs["BSDF"],output.inputs["Surface"])
    def tex(name,space,label):
        im=bpy.data.images.load(str((finish/name).resolve()));im.colorspace_settings.name=space;node=n.new("ShaderNodeTexImage");node.image=im;node.label=label;return node
    bc=tex("basecolor.png","sRGB","Finished base color");orm=tex("orm.png","Non-Color","AO roughness metallic");nn=tex("normal.png","Non-Color","Normal");hh=tex("height.png","Non-Color","Height")
    sep=n.new("ShaderNodeSeparateColor");l.new(orm.outputs["Color"],sep.inputs[0])
    # AO composited at 25% for diagnostic preview only; engine consumes ORM red separately.
    mul=n.new("ShaderNodeMixRGB");mul.blend_type="MULTIPLY";mul.inputs[0].default_value=.25;l.new(bc.outputs["Color"],mul.inputs[1]);l.new(sep.outputs["Red"],mul.inputs[2]);l.new(mul.outputs["Color"],bs.inputs["Base Color"])
    l.new(sep.outputs["Green"],bs.inputs["Roughness"]);l.new(sep.outputs["Blue"],bs.inputs["Metallic"])
    nm=n.new("ShaderNodeNormalMap");l.new(nn.outputs["Color"],nm.inputs["Color"])
    bump=n.new("ShaderNodeBump");bump.inputs["Strength"].default_value=.08;bump.inputs["Distance"].default_value=.00025;l.new(hh.outputs["Color"],bump.inputs["Height"]);l.new(nm.outputs["Normal"],bump.inputs["Normal"]);l.new(bump.outputs["Normal"],bs.inputs["Normal"])
    o.data.materials.clear();o.data.materials.append(m)
render_state("after");after_hash=geomhash();assert before_hash==after_hash
receipt=dict(contract="peri.cad.render_compare.v0.2",views=list(views),resolution=[1280,960],geometry_sha256=before_hash,geometry_unchanged=before_hash==after_hash,lighting="fixed neutral studio, reduced exposure and calibrated light power",pass_=before_hash==after_hash,limitations="Three controlled orthographic views; AO composited into base color at 25% for diagnostic preview only; no perceptual or engine PBR approval.")
(out/"render_receipt.json").write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt));assert receipt["pass_"]
