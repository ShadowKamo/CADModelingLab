"""Deterministic Blender Eevee/Cycles material A/B render for authored finish review.
Creates comparable studio renders without Pillow; not an automated perceptual approval.
"""
import bpy, sys, json, hashlib, struct, zlib
from pathlib import Path
import numpy as np
from mathutils import Vector

raw_args = sys.argv[sys.argv.index("--") + 1:]
engine_req = "BLENDER_EEVEE"
pos_args = []
idx = 0
while idx < len(raw_args):
    if raw_args[idx] == "--engine" and idx + 1 < len(raw_args):
        engine_req = raw_args[idx + 1]
        idx += 2
    else:
        pos_args.append(raw_args[idx])
        idx += 1

blend, base, finished, out = map(Path, pos_args[:4])
out.mkdir(parents=True, exist_ok=False)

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
    "L": ["10000","10000","10000","10000","10000","10000","11111"],
    "M": ["10001","11011","10101","10101","10001","10001","10001"],
    "N": ["10001","11001","10101","10011","10001","10001","10001"],
    "O": ["01110","10001","10001","10001","10001","10001","01110"],
    "R": ["11110","10001","10001","11110","10100","10010","10001"],
    "S": ["01111","10000","10000","01110","00001","00001","11110"],
    "T": ["11111","00100","00100","00100","00100","00100","00100"],
    "U": ["10001","10001","10001","10001","10001","10001","01110"],
    " ": ["00000","00000","00000","00000","00000","00000","00000"],
}


def draw_text(img, x0, y0, text, color=(235, 240, 245), scale=2):
    x = x0
    for ch in text.upper():
        rows = FONT_5X7.get(ch, FONT_5X7[" "])
        for ry, row in enumerate(rows):
            for rx, bit in enumerate(row):
                if bit == "1":
                    y1 = y0 + ry * scale
                    x1 = x + rx * scale
                    img[y1:y1 + scale, x1:x1 + scale] = color
        x += 6 * scale


def write_png_rgb(path, arr):
    h, w, _ = arr.shape
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + row.tobytes() for row in arr)
    payload = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(payload)


def load_png_rgb(path):
    im = bpy.data.images.load(str(path.resolve()))
    w, h = im.size
    px = np.asarray(im.pixels[:], dtype=np.float32).reshape(h, w, 4)
    bpy.data.images.remove(im)
    return np.flip(np.uint8(np.clip(np.rint(px[:, :, :3] * 255.0), 0, 255)), axis=0).copy()


def resolve_engine(req):
    if req == "CYCLES":
        try:
            bpy.ops.preferences.addon_enable(module="cycles")
        except Exception:
            pass
    available = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    if req in available:
        return req
    if "BLENDER_EEVEE" in available:
        return "BLENDER_EEVEE"
    return available[0]


def setup(engine_name):
    sc = bpy.context.scene
    sc.render.engine = engine_name
    if engine_name == "CYCLES":
        sc.cycles.device = "CPU"
        sc.cycles.samples = 24
        sc.cycles.use_denoising = True
    sc.render.resolution_x = 1200
    sc.render.resolution_y = 900
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.film_transparent = False

    if sc.world is None:
        sc.world = bpy.data.worlds.new("Studio")
    sc.world.use_nodes = True
    wn = sc.world.node_tree.nodes
    wl = sc.world.node_tree.links
    wn.clear()
    w_out = wn.new("ShaderNodeOutputWorld")
    bg_cam = wn.new("ShaderNodeBackground")
    bg_cam.inputs[0].default_value = (0.095, 0.10, 0.11, 1.0)
    bg_cam.inputs[1].default_value = 0.28
    bg_env = wn.new("ShaderNodeBackground")
    bg_env.inputs[1].default_value = 1.0

    tex_coord = wn.new("ShaderNodeTexCoord")
    sep_xyz = wn.new("ShaderNodeSeparateXYZ")
    wl.new(tex_coord.outputs["Generated"], sep_xyz.inputs["Vector"])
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
    wl.new(ramp_z.outputs["Color"], bg_env.inputs[0])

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

    objs = [o for o in sc.objects if o.type == "MESH"]
    assert objs, "no mesh objects in scene"
    corners = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo = [min(v[i] for v in corners) for i in range(3)]
    hi = [max(v[i] for v in corners) for i in range(3)]
    center = Vector([(a + b) * 0.5 for a, b in zip(lo, hi)])
    extent = max(max(hi[i] - lo[i] for i in range(3)), 0.05)

    # Remove prior lights/cameras so A and B share identical deterministic lighting
    for ob in list(sc.objects):
        if ob.type in ("LIGHT", "CAMERA"):
            bpy.data.objects.remove(ob, do_unlink=True)

    # Neutral studio key/fill/rim scaled and aimed at bounding-box center (calibrated for AgX)
    power_scale = extent * extent
    for name, offset, energy, size_mul, color in [
        ("Key", Vector((-0.85, -1.35, 1.45)), 88.0, 1.2, (1.0, 0.95, 0.90)),
        ("Fill", Vector((1.45, -0.75, 0.65)), 42.0, 1.5, (0.84, 0.91, 1.0)),
        ("Rim", Vector((0.35, 1.55, 1.15)), 72.0, 1.1, (1.0, 1.0, 1.0)),
    ]:
        data = bpy.data.lights.new(name, "AREA")
        data.energy = energy * power_scale
        data.shape = "DISK"
        data.size = extent * size_mul
        data.color = color
        ob = bpy.data.objects.new(name, data)
        sc.collection.objects.link(ob)
        ob.location = center + offset * extent
        ob.rotation_euler = (center - ob.location).to_track_quat("-Z", "Y").to_euler()

    camd = bpy.data.cameras.new("ReviewCamera")
    camd.lens = 50
    camd.clip_start = max(0.001, extent * 0.01)
    camd.clip_end = max(100.0, extent * 50.0)
    cam = bpy.data.objects.new("ReviewCamera", camd)
    sc.collection.objects.link(cam)
    cam.location = center + Vector((0.95, -1.85, 0.78)).normalized() * (extent * 1.95)
    cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam


def apply_material(path):
    m = bpy.data.materials.new("ReviewMaterial")
    m.use_nodes = True
    n = m.node_tree.nodes
    l = m.node_tree.links
    bs = n.get("Principled BSDF")

    def tex(file, space):
        im = bpy.data.images.load(str((path / file).resolve()))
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

    # Multiply ORM.R (AO) subtly into basecolor so geometry-baked AO is visible in review
    ao_mix = n.new("ShaderNodeMix")
    ao_mix.data_type = "RGBA"
    ao_mix.blend_type = "MULTIPLY"
    ao_mix.inputs["Factor"].default_value = 0.75
    l.new(c.outputs["Color"], ao_mix.inputs[6])
    l.new(sep.outputs["Red"], ao_mix.inputs[7])
    l.new(ao_mix.outputs[2], bs.inputs["Base Color"])

    nm = n.new("ShaderNodeNormalMap")
    l.new(normal.outputs["Color"], nm.inputs["Color"])
    l.new(nm.outputs["Normal"], bs.inputs["Normal"])
    for o in bpy.context.scene.objects:
        if o.type == "MESH":
            o.data.materials.clear()
            o.data.materials.append(m)


def render_variant(src, label, tex_dir, engine_name):
    bpy.ops.wm.open_mainfile(filepath=str(src.resolve()))
    actual_engine = resolve_engine(engine_name)
    setup(actual_engine)
    apply_material(tex_dir)
    target = (out / (label + ".png")).resolve()
    bpy.context.scene.render.filepath = str(target)
    try:
        bpy.ops.render.render(write_still=True)
        return actual_engine
    except Exception:
        if actual_engine != "CYCLES":
            fallback = resolve_engine("CYCLES")
            setup(fallback)
            apply_material(tex_dir)
            bpy.context.scene.render.filepath = str(target)
            bpy.ops.render.render(write_still=True)
            return fallback
        raise


used_finished = render_variant(blend, "finished", finished, engine_req)
used_baseline = render_variant(blend, "baseline", base, used_finished)

a = load_png_rgb(out / "baseline.png")
b = load_png_rgb(out / "finished.png")
h, w, _ = a.shape
header_h = 44
sheet = np.full((h + header_h, w * 2, 3), (32, 34, 38), dtype=np.uint8)
sheet[header_h:, :w] = a
sheet[header_h:, w:] = b
sheet[header_h - 1:header_h, :] = (70, 76, 86)
sheet[header_h:, w - 1:w + 1] = (70, 76, 86)
draw_text(sheet, 20, 15, "BASE MATERIAL", scale=2)
draw_text(sheet, w + 20, 15, "MANUFACTURING FINISH", scale=2)
write_png_rgb(out / "comparison.png", sheet)

std_a = float(a.astype(np.float32).std())
std_b = float(b.astype(np.float32).std())
diff_mean = float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())
nonblank = std_a > 1.0 and std_b > 1.0


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


r = dict(
    contract="peri.cad.material_ab.v0.2",
    engine_used=used_baseline,
    resolution=[w, h],
    baseline=str(out / "baseline.png"),
    finished=str(out / "finished.png"),
    comparison=str(out / "comparison.png"),
    baseline_sha256=sha(out / "baseline.png"),
    finished_sha256=sha(out / "finished.png"),
    comparison_sha256=sha(out / "comparison.png"),
    baseline_std=round(std_a, 3),
    finished_std=round(std_b, 3),
    mean_abs_diff=round(diff_mean, 3),
    pass_=bool(nonblank and all((out / (x + ".png")).exists() for x in ("baseline", "finished", "comparison"))),
    limitations="Fixed studio lighting and shared camera; rendered visual comparison only, no automatic perceptual scoring or artist approval.",
)
(out / "result.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
print(json.dumps(r))
assert r["pass_"], "A/B render validation failed"


