import bpy,json
from pathlib import Path
from mathutils import Vector
out=Path(__file__).parent/'evidence'
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.stl_import(filepath=str(out/'enclosure.stl'))
obj=bpy.context.object; obj.scale=(.001,)*3
bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
scene=bpy.context.scene; scene.render.engine='BLENDER_WORKBENCH'
scene.display.shading.light='STUDIO'; scene.display.shading.color_type='SINGLE'; scene.display.shading.single_color=(.65,.65,.65); scene.display.shading.show_cavity=True
scene.render.resolution_x=512; scene.render.resolution_y=512; scene.render.resolution_percentage=100
bpy.ops.object.camera_add(); cam=bpy.context.object; scene.camera=cam; cam.data.type='ORTHO'; cam.data.ortho_scale=.18
for name,pos in [('front',(0,-.3,0)),('top',(0,0,.3)),('threequarter',(.22,-.25,.18))]:
    cam.location=pos; cam.rotation_euler=(-cam.location).to_track_quat('-Z','Y').to_euler(); scene.render.filepath=str(out/(name+'.png')); bpy.ops.render.render(write_still=True)
info={'vertices':len(obj.data.vertices),'faces':len(obj.data.polygons),'dimensions_m':list(obj.dimensions),'blender':bpy.app.version_string}
(out/'blender_result.json').write_text(json.dumps(info,indent=2)); print('LAB_RESULT',json.dumps(info)); bpy.ops.wm.save_as_mainfile(filepath=str(out/'enclosure.blend'))
