"""Reference Manifest, Coverage Matrix & Standardized Multi-Environment Visual Comparison.

Implements RUN-001 Sections 3 & 7.4 as a reusable Asset Studio capability:
  1. `build_reference_manifest(config, out_json)` indexes local references with SHA-256 digests,
     separates orthographic vs perspective views, and builds an explicit coverage matrix marking
     each view/feature as `OBSERVED`, `PARTIAL`, `MISSING`, or `INFERRED` (preventing inferred
     geometry from being misrepresented as observed fact).
  2. `render_standardized_views(blend_path, out_dir)` renders identical locked-camera views
     (Hero 3/4, Front, Side, Top) across selectable presentation modes:
       - `clay`      (neutral matte clay on neutral grey backdrop — exposes silhouette & shading defects!)
       - `wireframe` (clean topology overlay on clay)
       - `daylight`  (calibrated neutral daylight studio)
       - `overcast`  (soft diffused overcast illumination)
       - `grazing`   (low-angle raking rim light exposing surface transitions & relief!)
  3. `stitch_comparison_sheet(...)` stitches multi-view / multi-environment or Before-vs-After
     visual inspection boards with pixel/luma delta metrics (always preserving lighting parity!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
CONTRACT_REF = "peri.cad.reference_manifest.v1"
CONTRACT_CMP = "peri.cad.visual_compare.v1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_reference_manifest(cfg: Dict[str, Any], out_json: Path) -> Dict[str, Any]:
    """Index references with SHA-256 and enforce explicit OBSERVED/PARTIAL/MISSING/INFERRED coverage."""
    entries = []
    for ref in cfg.get("references") or []:
        p = Path(ref["path"]) if ref.get("path") else None
        exists = bool(p and p.is_file())
        entries.append({
            "ref_id": ref["ref_id"],
            "source": ref.get("source", "local"),
            "license": ref.get("license", "unspecified"),
            "projection": ref.get("projection", "perspective"),  # orthographic | perspective
            "view": ref.get("view", "three_quarter"),
            "path": str(p.resolve()) if exists else ref.get("path"),
            "exists": exists,
            "sha256": sha256_file(p) if exists else None,
            "visible_features": ref.get("visible_features", []),
            "color_calibrated": bool(ref.get("color_calibrated", False)),
            "confidence": ref.get("confidence", "medium"),
        })

    allowed_status = {"OBSERVED", "PARTIAL", "MISSING", "INFERRED"}
    matrix = []
    for row in cfg.get("coverage_matrix") or []:
        st = str(row.get("status", "MISSING")).upper()
        if st not in allowed_status:
            raise ValueError(f"Invalid coverage status '{st}', expected one of {sorted(allowed_status)}")
        matrix.append({
            "view_or_feature": row["view_or_feature"],
            "reference_ids": list(row.get("reference_ids", [])),
            "status": st,
            "notes": row.get("notes", ""),
        })

    manifest = {
        "contract": CONTRACT_REF,
        "asset_id": cfg.get("asset_id", "unnamed_asset"),
        "reference_count": len(entries),
        "references": entries,
        "coverage_matrix": matrix,
        "has_unobserved_inferred": any(r["status"] in ("MISSING", "INFERRED") for r in matrix),
        "policy": "Do not represent INFERRED or MISSING surfaces as observed facts.",
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


BLENDER_COMPARE_SCRIPT = r"""
import bpy, json, math, sys
from pathlib import Path
from mathutils import Vector

blend_path = Path(sys.argv[sys.argv.index("--") + 1])
out_dir = Path(sys.argv[sys.argv.index("--") + 2])
modes_csv = sys.argv[sys.argv.index("--") + 3]
res_x = int(sys.argv[sys.argv.index("--") + 4])
res_y = int(sys.argv[sys.argv.index("--") + 5])
samples = int(sys.argv[sys.argv.index("--") + 6])
modes = [m.strip() for m in modes_csv.split(",") if m.strip()]

bpy.ops.wm.open_mainfile(filepath=str(blend_path.resolve()))
sc = bpy.context.scene

# Hide UCX collision proxies from visual presentation renders
mesh_objs = []
for o in sc.objects:
    if o.type == "MESH" and o.name.startswith("UCX_"):
        o.hide_render = True
        o.hide_viewport = True
    elif o.type == "MESH":
        mesh_objs.append(o)

assert mesh_objs, "No renderable meshes in blend"

# Compute exact world bounding box across all visible asset parts
deps = bpy.context.evaluated_depsgraph_get()
all_pts = []
for o in mesh_objs:
    eo = o.evaluated_get(deps)
    em = eo.to_mesh()
    for v in em.vertices:
        all_pts.append(o.matrix_world @ v.co)
    eo.to_mesh_clear()

mn = Vector((min(p.x for p in all_pts), min(p.y for p in all_pts), min(p.z for p in all_pts)))
mx = Vector((max(p.x for p in all_pts), max(p.y for p in all_pts), max(p.z for p in all_pts)))
center = (mn + mx) * 0.5
extent = mx - mn
radius = max(extent.length * 0.5, 0.05)

# Setup Cycles OPTIX/GPU with fallback to CPU
sc.render.engine = "CYCLES"
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    gpu_ok = False
    for d in prefs.devices:
        if d.type in {"OPTIX", "CUDA"}:
            d.use = True
            gpu_ok = True
        else:
            d.use = False
    sc.cycles.device = "GPU" if gpu_ok else "CPU"
except Exception:
    sc.cycles.device = "CPU"

sc.cycles.samples = samples
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 6
sc.render.resolution_x = res_x
sc.render.resolution_y = res_y
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "PNG"
sc.view_settings.view_transform = "AgX"
try:
    sc.view_settings.look = "AgX - Base Contrast"
except Exception:
    sc.view_settings.look = "None"
sc.view_settings.exposure = 0.0

# Neutral floor sitting cleanly at mn.z
bpy.ops.mesh.primitive_plane_add(size=max(6.0, radius * 18.0), location=(center.x, center.y, mn.z - 0.0005))
fl = bpy.context.active_object
fl.name = "_CompareFloor"
fm = bpy.data.materials.new("_CompareFloorMat")
fm.use_nodes = True
fm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.16, 0.16, 0.17, 1.0)
fm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.88
fl.data.materials.append(fm)

# Neutral grey background world (camera-visible neutral studio grey; lighting driven by calibrated lights!)
world = bpy.data.worlds.new("_CompareWorld")
sc.world = world
world.use_nodes = True
wnt = world.node_tree
wnt.nodes.clear()
w_out = wnt.nodes.new("ShaderNodeOutputWorld")
w_bg = wnt.nodes.new("ShaderNodeBackground")
w_bg.inputs["Color"].default_value = (0.20, 0.21, 0.23, 1.0)
w_bg.inputs["Strength"].default_value = 0.65
wnt.links.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

def add_area(name, loc, target, energy, color, size):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy = energy
    ld.color = color
    ld.size = size
    lo = bpy.data.objects.new(name, ld)
    sc.collection.objects.link(lo)
    lo.location = Vector(loc)
    lo.rotation_euler = (Vector(target) - lo.location).to_track_quat("-Z", "Y").to_euler()
    return lo

dist = radius * 3.1
l_key = add_area("_Key", center + Vector((dist * 0.9, -dist * 1.1, dist * 0.95)), center, 85.0 * (radius / 0.25) ** 2, (1.0, 0.985, 0.96), radius * 2.0)
l_fill = add_area("_Fill", center + Vector((-dist * 1.1, -dist * 0.7, dist * 0.55)), center, 34.0 * (radius / 0.25) ** 2, (0.86, 0.92, 1.0), radius * 3.0)
l_rim = add_area("_Rim", center + Vector((dist * 0.3, dist * 1.2, dist * 0.65)), center, 48.0 * (radius / 0.25) ** 2, (1.0, 0.96, 0.90), radius * 1.6)

# Locked camera
cd = bpy.data.cameras.new("_CompareCam")
cd.lens = 58.0
cd.clip_start = 0.005
cd.clip_end = max(200.0, dist * 12.0)
cam = bpy.data.objects.new("_CompareCam", cd)
sc.collection.objects.link(cam)
sc.camera = cam

def set_cam(offset_vec, ortho=False):
    cd.type = "ORTHO" if ortho else "PERSP"
    if ortho:
        cd.ortho_scale = radius * 2.55
    cam.location = center + offset_vec
    cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()

# Preserve original material assignments so clay/wireframe modes never lose materials
orig_mats = {o.name: list(o.data.materials) for o in mesh_objs}
clay_mat = bpy.data.materials.new("_ClayMat")
clay_mat.use_nodes = True
cb = clay_mat.node_tree.nodes["Principled BSDF"]
cb.inputs["Base Color"].default_value = (0.56, 0.56, 0.57, 1.0)
cb.inputs["Roughness"].default_value = 0.52

wire_mat = bpy.data.materials.new("_WireMat")
wire_mat.use_nodes = True
wnt2 = wire_mat.node_tree
wb = wnt2.nodes["Principled BSDF"]
wf = wnt2.nodes.new("ShaderNodeWireframe")
wf.use_pixel_size = True
wf.inputs["Size"].default_value = 1.15
mix = wnt2.nodes.new("ShaderNodeMix")
mix.data_type = "RGBA"
mix.inputs[6].default_value = (0.62, 0.63, 0.65, 1.0)
mix.inputs[7].default_value = (0.04, 0.05, 0.07, 1.0)
wnt2.links.new(wf.outputs["Fac"], mix.inputs[0])
wnt2.links.new(mix.outputs[2], wb.inputs["Base Color"])
wb.inputs["Roughness"].default_value = 0.60

def apply_mats(override_mat=None):
    for o in mesh_objs:
        o.data.materials.clear()
        if override_mat is not None:
            o.data.materials.append(override_mat)
        else:
            for m in orig_mats[o.name]:
                o.data.materials.append(m)

def set_lighting(env_mode):
    base_e = (radius / 0.25) ** 2
    if env_mode == "overcast":
        w_bg.inputs["Color"].default_value = (0.34, 0.36, 0.39, 1.0)
        w_bg.inputs["Strength"].default_value = 1.15
        l_key.data.energy = 32.0 * base_e
        l_fill.data.energy = 42.0 * base_e
        l_rim.data.energy = 18.0 * base_e
    elif env_mode == "grazing":
        w_bg.inputs["Color"].default_value = (0.09, 0.10, 0.12, 1.0)
        w_bg.inputs["Strength"].default_value = 0.35
        l_key.location = center + Vector((dist * 1.35, -dist * 0.25, dist * 0.22))
        l_key.rotation_euler = (center - l_key.location).to_track_quat("-Z", "Y").to_euler()
        l_key.data.energy = 145.0 * base_e
        l_fill.data.energy = 16.0 * base_e
        l_rim.data.energy = 75.0 * base_e
    else:  # daylight / clay / wireframe
        w_bg.inputs["Color"].default_value = (0.20, 0.21, 0.23, 1.0)
        w_bg.inputs["Strength"].default_value = 0.65
        l_key.location = center + Vector((dist * 0.9, -dist * 1.1, dist * 0.95))
        l_key.rotation_euler = (center - l_key.location).to_track_quat("-Z", "Y").to_euler()
        l_key.data.energy = 85.0 * base_e
        l_fill.data.energy = 34.0 * base_e
        l_rim.data.energy = 48.0 * base_e

rendered = {}
out_dir.mkdir(parents=True, exist_ok=True)
for mode in modes:
    if mode == "clay":
        apply_mats(clay_mat)
        set_lighting("daylight")
        set_cam(Vector((dist * 0.82, -dist * 0.95, dist * 0.45)), ortho=False)
    elif mode == "wireframe":
        apply_mats(wire_mat)
        set_lighting("daylight")
        set_cam(Vector((dist * 0.82, -dist * 0.95, dist * 0.45)), ortho=False)
    elif mode == "front_ortho":
        apply_mats(clay_mat)
        set_lighting("daylight")
        set_cam(Vector((0.0, -dist * 1.2, 0.0)), ortho=True)
    elif mode == "side_ortho":
        apply_mats(clay_mat)
        set_lighting("daylight")
        set_cam(Vector((dist * 1.2, 0.0, 0.0)), ortho=True)
    elif mode in ("daylight", "overcast", "grazing"):
        apply_mats(None)
        set_lighting(mode)
        set_cam(Vector((dist * 0.82, -dist * 0.95, dist * 0.45)), ortho=False)
    else:
        continue
    out_p = out_dir / f"view_{mode}.png"
    sc.render.filepath = str(out_p)
    bpy.ops.render.render(write_still=True)
    rendered[mode] = str(out_p)

(out_dir / "render_views.json").write_text(json.dumps({"rendered": rendered, "bounds_min_m": list(mn), "bounds_max_m": list(mx)}, indent=2), encoding="utf-8")
"""


def render_standardized_views(
    blend_path: Path,
    out_dir: Path,
    *,
    modes: List[str] = ("clay", "wireframe", "daylight", "overcast", "grazing"),
    res_x: int = 560,
    res_y: int = 420,
    samples: int = 28,
    blender_exe: str = DEFAULT_BLENDER,
) -> Dict[str, Any]:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    script_p = out_dir / "_render_compare.py"
    script_p.write_text(BLENDER_COMPARE_SCRIPT, encoding="utf-8")
    proc = subprocess.run(
        [
            blender_exe, "-b", "--factory-startup", "--python-exit-code", "1",
            "--python", str(script_p), "--",
            str(blend_path.resolve()), str(out_dir), ",".join(modes), str(res_x), str(res_y), str(samples),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Visual compare render failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    return json.loads((out_dir / "render_views.json").read_text(encoding="utf-8"))


def _font(sz: int):
    for p in ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(p).is_file():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def stitch_grid_sheet(
    title: str,
    subtitle: str,
    rows: List[List[Tuple[str, Path]]],
    out_png: Path,
    cell_w: int = 480,
    cell_h: int = 360,
) -> Path:
    f_t, f_s, f_c = _font(24), _font(15), _font(14)
    pad, hdr, cap_h = 14, 68, 28
    n_rows = len(rows)
    n_cols = max(len(r) for r in rows)
    W = pad + n_cols * (cell_w + pad)
    H = hdr + n_rows * (cell_h + cap_h + pad) + pad
    canvas = Image.new("RGB", (W, H), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 12), title, fill=(242, 245, 250), font=f_t)
    draw.text((pad, 42), subtitle, fill=(165, 178, 196), font=f_s)
    for ri, row in enumerate(rows):
        for ci, (label, path) in enumerate(row):
            x = pad + ci * (cell_w + pad)
            y = hdr + ri * (cell_h + cap_h + pad)
            if path and Path(path).is_file():
                with Image.open(path) as im:
                    canvas.paste(im.convert("RGB").resize((cell_w, cell_h), Image.Resampling.LANCZOS), (x, y))
            draw.rectangle([x, y + cell_h, x + cell_w, y + cell_h + cap_h], fill=(28, 32, 39))
            draw.text((x + 8, y + cell_h + 6), label, fill=(228, 234, 242), font=f_c)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return out_png


def make_before_after_diff(before_png: Path, after_png: Path, out_png: Path, title: str) -> Dict[str, Any]:
    """Produce a 3-panel Before | After | 4x Amplified Visual Diff board under identical locked cameras."""
    with Image.open(before_png) as b_im, Image.open(after_png) as a_im:
        b_arr = np.asarray(b_im.convert("RGB"), dtype=np.float32)
        a_arr = np.asarray(a_im.convert("RGB").resize(b_im.size, Image.Resampling.LANCZOS), dtype=np.float32)
    diff = np.abs(a_arr - b_arr)
    mean_abs_diff = float(diff.mean())
    pct_changed = float((diff.mean(axis=-1) > 4.0).mean() * 100.0)
    diff_vis = np.clip(diff * 4.0, 0, 255).astype(np.uint8)
    diff_p = out_png.parent / f"{out_png.stem}_rawdiff.png"
    Image.fromarray(diff_vis, "RGB").save(diff_p)
    stitch_grid_sheet(
        title,
        f"Identical locked camera & lighting | Mean RGB delta: {mean_abs_diff:.2f}/255 | Pixels changed (>4): {pct_changed:.2f}%",
        [[("Before Revision", before_png), ("After Revision", after_png), ("4x Amplified Pixel Diff", diff_p)]],
        out_png,
        cell_w=460,
        cell_h=345,
    )
    return {"sheet": str(out_png), "mean_abs_rgb_diff": round(mean_abs_diff, 3), "pct_pixels_changed": round(pct_changed, 2)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Reference Manifest & Multi-Environment Visual Comparison")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ref = sub.add_parser("manifest")
    p_ref.add_argument("config", type=Path)
    p_ref.add_argument("--out", type=Path, required=True)

    p_ren = sub.add_parser("render")
    p_ren.add_argument("blend", type=Path)
    p_ren.add_argument("--out", type=Path, required=True)
    p_ren.add_argument("--modes", default="clay,wireframe,daylight,overcast,grazing")
    p_ren.add_argument("--samples", type=int, default=24)

    args = ap.parse_args()
    if args.cmd == "manifest":
        m = build_reference_manifest(json.loads(args.config.read_text(encoding="utf-8-sig")), args.out)
        print(json.dumps({"contract": m["contract"], "references": m["reference_count"]}, indent=2))
    else:
        r = render_standardized_views(args.blend, args.out, modes=[x.strip() for x in args.modes.split(",")], samples=args.samples)
        print(json.dumps(r, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
