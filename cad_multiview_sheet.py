"""Headless Blender 5.2 multi-view studio inspection renderer (zero Pillow dependency).
Renders neutral-gray clay, wireframe, textured, exploded, and macro close-up sheets
with deterministic axis-locked orthographic and perspective cameras.
"""
import bpy
import sys
import json
import math
import hashlib
import struct
import zlib
from pathlib import Path
import numpy as np
from mathutils import Vector, Matrix

raw_args = sys.argv[sys.argv.index("--") + 1:]
pos = []
opts = {
    "modes": "clay,wireframe,textured",
    "textures": None,
    "pack_textures": None,
    "spec": None,
    "engine": "BLENDER_EEVEE",
}
i = 0
while i < len(raw_args):
    a = raw_args[i]
    if a in ("--modes", "--textures", "--pack-textures", "--spec", "--engine") and i + 1 < len(raw_args):
        opts[a[2:].replace("-", "_")] = raw_args[i + 1]
        i += 2
    else:
        pos.append(a)
        i += 1

source = Path(pos[0]).resolve()
out = Path(pos[1]).resolve()
out.mkdir(parents=True, exist_ok=True)
modes = [m.strip() for m in opts["modes"].split(",") if m.strip()]
spec = json.loads(Path(opts["spec"]).read_text(encoding="utf-8-sig")) if opts["spec"] else {}
pack_map = json.loads(Path(opts["pack_textures"]).read_text(encoding="utf-8-sig")) if opts["pack_textures"] else None

FONT_5X7 = {
    "A": ["01110","10001","10001","11111","10001","10001","10001"],
    "B": ["11110","10001","10001","11110","10001","10001","11110"],
    "C": ["01110","10001","10000","10000","10000","10001","01110"],
    "D": ["11100","10010","10001","10001","10001","10010","11100"],
    "E": ["11111","10000","10000","11110","10000","10000","11111"],
    "F": ["11111","10000","10000","11110","10000","10000","10000"],
    "G": ["01110","10001","10000","10111","10001","10001","01110"],
    "H": ["10001","10001","10001","11111","10001","10001","10001"],
    "I": ["01110","00100","00100","00100","00100","00100","01110"],
    "J": ["00111","00010","00010","00010","10010","10010","01100"],
    "K": ["10001","10010","10100","11000","10100","10010","10001"],
    "L": ["10000","10000","10000","10000","10000","10000","11111"],
    "M": ["10001","11011","10101","10101","10001","10001","10001"],
    "N": ["10001","11001","10101","10011","10001","10001","10001"],
    "O": ["01110","10001","10001","10001","10001","10001","01110"],
    "P": ["11110","10001","10001","11110","10000","10000","10000"],
    "Q": ["01110","10001","10001","10001","10101","10010","01101"],
    "R": ["11110","10001","10001","11110","10100","10010","10001"],
    "S": ["01111","10000","10000","01110","00001","00001","11110"],
    "T": ["11111","00100","00100","00100","00100","00100","00100"],
    "U": ["10001","10001","10001","10001","10001","10001","01110"],
    "V": ["10001","10001","10001","10001","10001","01010","00100"],
    "W": ["10001","10001","10001","10101","10101","11011","10001"],
    "X": ["10001","10001","01010","00100","01010","10001","10001"],
    "Y": ["10001","10001","01010","00100","00100","00100","00100"],
    "Z": ["11111","00001","00010","00100","01000","10000","11111"],
    "0": ["01110","10011","10101","10101","11001","10001","01110"],
    "1": ["00100","01100","00100","00100","00100","00100","01110"],
    "2": ["01110","10001","00001","00110","01000","10000","11111"],
    "3": ["11110","00001","00001","01110","00001","00001","11110"],
    "4": ["00010","00110","01010","10010","11111","00010","00010"],
    "5": ["11111","10000","11110","00001","00001","10001","01110"],
    "6": ["01110","10000","11110","10001","10001","10001","01110"],
    "7": ["11111","00001","00010","00100","01000","01000","01000"],
    "8": ["01110","10001","10001","01110","10001","10001","01110"],
    "9": ["01110","10001","10001","01111","00001","00010","01100"],
    "-": ["00000","00000","00000","11111","00000","00000","00000"],
    "+": ["00000","00100","00100","11111","00100","00100","00000"],
    "/": ["00001","00010","00010","00100","01000","01000","10000"],
    "(": ["00010","00100","01000","01000","01000","00100","00010"],
    ")": ["01000","00100","00010","00010","00010","00100","01000"],
    ":": ["00000","00100","00100","00000","00100","00100","00000"],
    ".": ["00000","00000","00000","00000","00000","01100","01100"],
    " ": ["00000","00000","00000","00000","00000","00000","00000"],
}


def draw_text(img, x0, y0, text, color=(235, 240, 245), scale=2):
    H, W, _ = img.shape
    x = x0
    for ch in text.upper():
        rows = FONT_5X7.get(ch, FONT_5X7[" "])
        for ry, row in enumerate(rows):
            for rx, bit in enumerate(row):
                if bit == "1":
                    y1 = y0 + ry * scale
                    x1 = x + rx * scale
                    if 0 <= y1 and y1 + scale <= H and 0 <= x1 and x1 + scale <= W:
                        img[y1:y1 + scale, x1:x1 + scale] = color
        x += 6 * scale


def write_png_rgb(path, arr):
    h, w, _ = arr.shape
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + row.tobytes() for row in arr)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


def load_png_rgb(path):
    im = bpy.data.images.load(str(path.resolve()))
    w, h = im.size
    px = np.asarray(im.pixels[:], dtype=np.float32).reshape(h, w, 4)
    bpy.data.images.remove(im)
    return np.flip(np.uint8(np.clip(np.rint(px[:, :, :3] * 255.0), 0, 255)), axis=0).copy()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def resolve_engine(req):
    if req == "CYCLES":
        try:
            bpy.ops.preferences.addon_enable(module="cycles")
        except Exception:
            pass
    avail = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    return req if req in avail else ("BLENDER_EEVEE" if "BLENDER_EEVEE" in avail else avail[0])


def compute_bounds(objs):
    bpy.context.view_layer.update()
    corners = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo = Vector([min(v[k] for v in corners) for k in range(3)])
    hi = Vector([max(v[k] for v in corners) for k in range(3)])
    return lo, hi, (lo + hi) * 0.5, hi - lo


def setup_studio(objs, engine_name, res_x, res_y):
    sc = bpy.context.scene
    sc.render.engine = engine_name
    if engine_name == "CYCLES":
        sc.cycles.device = "CPU"
        sc.cycles.samples = 24
        sc.cycles.use_denoising = True
    sc.render.resolution_x = res_x
    sc.render.resolution_y = res_y
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.film_transparent = False
    if sc.world is None:
        sc.world = bpy.data.worlds.new("Studio")
    sc.world.use_nodes = True
    wn = sc.world.node_tree.nodes
    wl = sc.world.node_tree.links
    wn.clear()
    # Deterministic procedural Studio Softbox Reflection Dome:
    # Camera sees clean neutral charcoal backdrop; glossy lacquer & steel reflect crisp studio softbox strips!
    w_out = wn.new("ShaderNodeOutputWorld")
    bg_cam = wn.new("ShaderNodeBackground")
    bg_cam.inputs[0].default_value = (0.095, 0.10, 0.11, 1.0)
    bg_cam.inputs[1].default_value = 0.28
    bg_env = wn.new("ShaderNodeBackground")
    bg_env.inputs[1].default_value = 1.0

    tex_coord = wn.new("ShaderNodeTexCoord")
    sep_xyz = wn.new("ShaderNodeSeparateXYZ")
    wl.new(tex_coord.outputs["Generated"], sep_xyz.inputs["Vector"])

    # Overhead softbox strip (high Z) + dark negative-fill horizon band (mid Z) + soft studio bounce floor
    ramp_z = wn.new("ShaderNodeValToRGB")
    cr = ramp_z.color_ramp
    cr.elements[0].position = 0.0
    cr.elements[0].color = (0.045, 0.048, 0.055, 1.0)
    cr.elements[1].position = 0.44
    cr.elements[1].color = (0.025, 0.027, 0.032, 1.0)
    e2 = cr.elements.new(0.56)
    e2.color = (0.14, 0.155, 0.18, 1.0)
    e3 = cr.elements.new(0.76)
    e3.color = (0.85, 0.87, 0.90, 1.0)
    e4 = cr.elements.new(0.92)
    e4.color = (1.65, 1.60, 1.54, 1.0)
    wl.new(sep_xyz.outputs["Z"], ramp_z.inputs["Fac"])

    # Side studio softbox modulation along Y so curved cylindrical barrels & glossy stocks catch crisp ribbon speculars
    wave_y = wn.new("ShaderNodeTexWave")
    wave_y.wave_type = "BANDS"
    wave_y.bands_direction = "Y"
    wave_y.inputs["Scale"].default_value = 2.4
    wl.new(tex_coord.outputs["Generated"], wave_y.inputs["Vector"])

    env_mix = wn.new("ShaderNodeMix")
    env_mix.data_type = "RGBA"
    env_mix.blend_type = "MULTIPLY"
    env_mix.inputs["Factor"].default_value = 0.45
    wl.new(ramp_z.outputs["Color"], env_mix.inputs[6])
    wl.new(wave_y.outputs["Color"], env_mix.inputs[7])
    wl.new(env_mix.outputs[2], bg_env.inputs[0])

    lp = wn.new("ShaderNodeLightPath")
    mix_sh = wn.new("ShaderNodeMixShader")
    wl.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
    wl.new(bg_env.outputs["Background"], mix_sh.inputs[1])
    wl.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
    wl.new(mix_sh.outputs["Shader"], w_out.inputs["Surface"])

    try:
        sc.view_settings.view_transform = "AgX"
    except Exception:
        sc.view_settings.view_transform = "Standard"

    for ob in list(sc.objects):
        if ob.type in ("LIGHT", "CAMERA"):
            bpy.data.objects.remove(ob, do_unlink=True)

    _, _, center, dims = compute_bounds(objs)
    extent = max(dims.x, dims.y, dims.z, 0.04)
    pwr = extent * extent
    for name, off, energy, smul, col in [
        ("Key", Vector((-0.75, -1.45, 1.35)), 86.0, 1.3, (1.0, 0.96, 0.92)),
        ("Fill", Vector((1.40, -0.80, 0.55)), 46.0, 1.5, (0.85, 0.91, 1.0)),
        ("BackKey", Vector((0.40, 1.55, 1.20)), 72.0, 1.3, (0.98, 0.96, 1.0)),
        ("UnderFill", Vector((0.0, 0.0, -1.50)), 32.0, 1.7, (0.88, 0.90, 0.95)),
    ]:
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy = energy * pwr
        ld.shape = "DISK"
        ld.size = extent * smul
        ld.color = col
        ob = bpy.data.objects.new(name, ld)
        sc.collection.objects.link(ob)
        ob.location = center + off * extent
        ob.rotation_euler = (center - ob.location).to_track_quat("-Z", "Y").to_euler()

    camd = bpy.data.cameras.new("StudioCam")
    camd.clip_start = max(0.0005, extent * 0.005)
    camd.clip_end = max(50.0, extent * 60.0)
    cam = bpy.data.objects.new("StudioCam", camd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    return cam


def aim_camera_exact(cam, center, view_dir, up_hint, dist, ortho_scale=None, lens=55.0):
    back = Vector(view_dir).normalized()
    up = Vector(up_hint).normalized()
    if abs(back.dot(up)) > 0.99:
        up = Vector((1, 0, 0)) if abs(back.x) < 0.9 else Vector((0, 1, 0))
    right = up.cross(back).normalized()
    true_up = back.cross(right).normalized()
    rot = Matrix((
        (right.x, true_up.x, back.x, 0.0),
        (right.y, true_up.y, back.y, 0.0),
        (right.z, true_up.z, back.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    cam.matrix_world = Matrix.Translation(center + back * dist) @ rot
    if ortho_scale is not None:
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = ortho_scale
    else:
        cam.data.type = "PERSP"
        cam.data.lens = lens


def make_pbr_material(name, tex_dir):
    tex_dir = Path(tex_dir).resolve()
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n = m.node_tree.nodes
    l = m.node_tree.links
    bs = n.get("Principled BSDF")

    def tex(fn, space):
        im = bpy.data.images.load(str((tex_dir / fn).resolve()))
        im.colorspace_settings.name = space
        node = n.new("ShaderNodeTexImage")
        node.image = im
        return node

    c = tex("basecolor.png", "sRGB")
    orm = tex("orm.png", "Non-Color")
    normal = tex("normal.png", "Non-Color")
    sep = n.new("ShaderNodeSeparateColor")
    l.new(orm.outputs["Color"], sep.inputs[0])
    l.new(sep.outputs["Green"], bs.inputs["Roughness"])
    l.new(sep.outputs["Blue"], bs.inputs["Metallic"])

    ao_mix = n.new("ShaderNodeMix")
    ao_mix.data_type = "RGBA"
    ao_mix.blend_type = "MULTIPLY"
    ao_mix.inputs["Factor"].default_value = 0.72
    l.new(c.outputs["Color"], ao_mix.inputs[6])
    l.new(sep.outputs["Red"], ao_mix.inputs[7])
    l.new(ao_mix.outputs[2], bs.inputs["Base Color"])

    nm = n.new("ShaderNodeNormalMap")
    l.new(normal.outputs["Color"], nm.inputs["Color"])
    l.new(nm.outputs["Normal"], bs.inputs["Normal"])
    return m


def apply_materials_for_mode(objs, mode):
    if mode == "clay":
        m = bpy.data.materials.new("NeutralClay")
        m.use_nodes = True
        bs = m.node_tree.nodes.get("Principled BSDF")
        bs.inputs["Base Color"].default_value = (0.48, 0.49, 0.51, 1.0)
        bs.inputs["Metallic"].default_value = 0.0
        bs.inputs["Roughness"].default_value = 0.58
        for o in objs:
            o.data.materials.clear()
            o.data.materials.append(m)
    elif mode == "wireframe":
        base_m = bpy.data.materials.new("WireClay")
        base_m.use_nodes = True
        bs = base_m.node_tree.nodes.get("Principled BSDF")
        bs.inputs["Base Color"].default_value = (0.58, 0.60, 0.63, 1.0)
        bs.inputs["Roughness"].default_value = 0.65
        wire_m = bpy.data.materials.new("WireInk")
        wire_m.use_nodes = True
        wbs = wire_m.node_tree.nodes.get("Principled BSDF")
        wbs.inputs["Base Color"].default_value = (0.04, 0.06, 0.08, 1.0)
        wbs.inputs["Roughness"].default_value = 0.9
        _, _, _, dims = compute_bounds(objs)
        extent = max(dims.x, dims.y, dims.z, 0.04)
        for o in objs:
            o.data.materials.clear()
            o.data.materials.append(base_m)
            o.data.materials.append(wire_m)
            wf = o.modifiers.new("WireOverlay", "WIREFRAME")
            wf.thickness = max(0.00018, extent * 0.00048)
            wf.use_replace = False
            wf.use_even_offset = False
            wf.use_relative_offset = False
            wf.material_offset = 1
    elif mode in ("textured", "exploded", "macro"):
        if pack_map:
            cache = {}
            for o in objs:
                tdir = pack_map.get(o.name)
                if tdir:
                    if tdir not in cache:
                        cache[tdir] = make_pbr_material("Pack_" + Path(tdir).parent.name + "_" + Path(tdir).name, tdir)
                    o.data.materials.clear()
                    o.data.materials.append(cache[tdir])
        elif opts["textures"]:
            m = make_pbr_material("BakedFinish", opts["textures"])
            for o in objs:
                o.data.materials.clear()
                o.data.materials.append(m)


def compose_grid(tiles, cols, tile_w, tile_h, label_h=30):
    rows = math.ceil(len(tiles) / cols)
    W = cols * tile_w
    H = rows * (tile_h + label_h)
    sheet = np.full((H, W, 3), (28, 30, 34), dtype=np.uint8)
    for idx, (label, img) in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        y0 = r * (tile_h + label_h)
        x0 = c * tile_w
        sheet[y0:y0 + label_h, x0:x0 + tile_w] = (34, 38, 44)
        sheet[y0 + label_h - 1:y0 + label_h, x0:x0 + tile_w] = (68, 74, 84)
        draw_text(sheet, x0 + 12, y0 + 8, label, scale=2)
        sheet[y0 + label_h:y0 + label_h + tile_h, x0:x0 + tile_w] = img
        if c > 0:
            sheet[y0:y0 + label_h + tile_h, x0:x0 + 2] = (54, 60, 70)
    return sheet


def ortho_scale_for_view(dims, view_dir, aspect):
    vd = Vector(view_dir).normalized()
    # Project bounding dimensions onto view plane axes
    if abs(vd.y) > 0.9:
        w, h = dims.x, dims.z
    elif abs(vd.z) > 0.9:
        w, h = dims.x, dims.y
    else:
        w, h = dims.y, dims.z
    return max(w * 1.15, h * aspect * 1.25, 0.04)


def run_six_plus_two(mode, engine_name):
    bpy.ops.wm.open_mainfile(filepath=str(source))
    objs = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]
    assert objs, "no visible meshes"
    tw, th = 720, 460
    aspect = tw / th
    # Compute camera & light bounds BEFORE adding Wireframe modifiers so framing matches clay/textured identically!
    _, _, center, dims = compute_bounds(objs)
    extent = max(dims.x, dims.y, dims.z, 0.05)
    cam = setup_studio(objs, engine_name, tw, th)
    apply_materials_for_mode(objs, mode)

    view_defs = [
        ("RIGHT (-Y)", (0, -1, 0), (0, 0, 1), ortho_scale_for_view(dims, (0, -1, 0), aspect)),
        ("LEFT (+Y)", (0, 1, 0), (0, 0, 1), ortho_scale_for_view(dims, (0, 1, 0), aspect)),
        ("TOP (+Z)", (0, 0, 1), (0, 1, 0), ortho_scale_for_view(dims, (0, 0, 1), aspect)),
        ("BOTTOM (-Z)", (0, 0, -1), (0, -1, 0), ortho_scale_for_view(dims, (0, 0, -1), aspect)),
        ("FRONT (+X)", (1, 0, 0), (0, 0, 1), ortho_scale_for_view(dims, (1, 0, 0), aspect)),
        ("REAR (-X)", (-1, 0, 0), (0, 0, 1), ortho_scale_for_view(dims, (-1, 0, 0), aspect)),
        ("HERO 3/4 RIGHT", (0.72, -1.55, 0.52), (0, 0, 1), None),
        ("HERO 3/4 LEFT", (-0.65, 1.55, 0.55), (0, 0, 1), None),
    ]
    tiles = []
    tmp = out / f"_tmp_{mode}.png"
    for label, vdir, up_h, osc in view_defs:
        dist = extent * (2.6 if osc is not None else 1.85)
        aim_camera_exact(cam, center, vdir, up_h, dist, ortho_scale=osc, lens=58.0)
        bpy.context.scene.render.filepath = str(tmp)
        bpy.ops.render.render(write_still=True)
        tiles.append((label, load_png_rgb(tmp)))
    if tmp.exists():
        tmp.unlink()
    sheet = compose_grid(tiles, cols=4, tile_w=tw, tile_h=th)
    dest = out / f"{mode}_sheet.png"
    write_png_rgb(dest, sheet)
    return dict(file=str(dest), sha256=sha(dest), size=[int(sheet.shape[1]), int(sheet.shape[0])], std=round(float(sheet.astype(np.float32).std()), 3))


def run_exploded(engine_name):
    bpy.ops.wm.open_mainfile(filepath=str(source))
    objs = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]
    assert objs, "no visible meshes"
    offsets = spec.get("explode_offsets_m", {})
    for idx_o, o in enumerate(objs):
        off = offsets.get(o.name)
        if off:
            o.location = Vector(o.location) + Vector(off)
        elif not offsets:
            o.location = Vector(o.location) + Vector((0.0, 0.0, idx_o * 0.02))
    apply_materials_for_mode(objs, "exploded")
    tw, th = 1200, 760
    cam = setup_studio(objs, engine_name, tw, th)
    _, _, center, dims = compute_bounds(objs)
    extent = max(dims.x, dims.y, dims.z, 0.05)

    views = [
        ("EXPLODED 3/4 RIGHT (CONTROLS/SPRING)", (0.65, -1.65, 0.62), (0, 0, 1)),
        ("EXPLODED 3/4 LEFT (FURNITURE/TROUGH)", (-0.62, 1.65, 0.65), (0, 0, 1)),
    ]
    tiles = []
    tmp = out / "_tmp_exploded.png"
    for label, vdir, up_h in views:
        aim_camera_exact(cam, center, vdir, up_h, extent * 1.95, ortho_scale=None, lens=52.0)
        bpy.context.scene.render.filepath = str(tmp)
        bpy.ops.render.render(write_still=True)
        tiles.append((label, load_png_rgb(tmp)))
    if tmp.exists():
        tmp.unlink()
    sheet = compose_grid(tiles, cols=2, tile_w=tw, tile_h=th)
    dest = out / "exploded_sheet.png"
    write_png_rgb(dest, sheet)
    return dict(file=str(dest), sha256=sha(dest), size=[int(sheet.shape[1]), int(sheet.shape[0])], std=round(float(sheet.astype(np.float32).std()), 3))


def run_macro(engine_name):
    targets = spec.get("macro_targets", [])
    if not targets:
        return None
    tw, th = 900, 620
    tiles = []
    saved = []
    for t in targets:
        bpy.ops.wm.open_mainfile(filepath=str(source))
        all_meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        hide_set = set(t.get("hide_objects", []))
        focus_set = set(t.get("objects", []))
        off_map = t.get("offset_objects", {})
        for o in all_meshes:
            o.hide_render = o.name in hide_set
            if o.name in off_map:
                o.location = Vector(o.location) + Vector(off_map[o.name])
        visible = [o for o in all_meshes if not o.hide_render]
        focus = [o for o in visible if o.name in focus_set] or visible
        apply_materials_for_mode(visible, "macro")
        cam = setup_studio(visible, engine_name, tw, th)
        _, _, center, dims = compute_bounds(focus)
        extent = max(dims.x, dims.y, dims.z, 0.025)
        vdir = t.get("view_dir", [0.6, -1.2, 0.5])
        aim_camera_exact(cam, center, vdir, (0, 0, 1), extent * float(t.get("dist_mul", 2.25)), ortho_scale=None, lens=65.0)
        indiv = out / f"macro_{t['id']}.png"
        bpy.context.scene.render.filepath = str(indiv)
        bpy.ops.render.render(write_still=True)
        img = load_png_rgb(indiv)
        tiles.append((t.get("label", t["id"]), img))
        saved.append(dict(id=t["id"], file=str(indiv), sha256=sha(indiv)))
    cols = 2 if len(tiles) <= 4 else 3
    sheet = compose_grid(tiles, cols=cols, tile_w=tw, tile_h=th)
    dest = out / "macro_sheet.png"
    write_png_rgb(dest, sheet)
    return dict(file=str(dest), sha256=sha(dest), size=[int(sheet.shape[1]), int(sheet.shape[0])], std=round(float(sheet.astype(np.float32).std()), 3), items=saved)


engine = resolve_engine(opts["engine"])
outputs = {}
for m in modes:
    if m in ("clay", "wireframe", "textured"):
        outputs[m] = run_six_plus_two(m, engine)
    elif m == "exploded":
        outputs[m] = run_exploded(engine)
    elif m == "macro":
        res = run_macro(engine)
        if res:
            outputs[m] = res

passed = bool(outputs) and all(v["std"] > 1.0 for v in outputs.values())
report = dict(
    contract="peri.cad.multiview_sheet.v0.1",
    source=str(source),
    engine_used=engine,
    modes=list(outputs.keys()),
    outputs=outputs,
    pass_=passed,
    limitations="Deterministic studio inspection renders; visual inspection required for artistic approval.",
)
(out / "multiview_result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report))
assert passed, "multiview sheet render failed"
