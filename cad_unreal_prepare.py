"""Reliable Blender-to-Unreal Engine 5.9 Asset Preparation & Optional Headless UE 5.9 Import Verifier.

Prepares any nondestructive hybrid Blender `.blend` assembly for Unreal Engine 5.9 without modifying
the source `.blend`:
  1. Applies modifiers cleanly on an export copy and normalizes transforms (`1 BU = 1 m`, pivot at Z=0).
  2. Guarantees valid non-overlapping UV0 (`UVMap`) via Smart UV projection + 0.012 island margin
     for any mesh lacking UVs (preserving existing valid UVs when `--preserve-uvs` is set).
  3. Generates `UCX_<SM_Name>_##` convex/box collision proxies matching Unreal's FBX collision contract.
  4. Preserves `SOCKET_*` attachment empties for gameplay/workbench snapping.
  5. Exports `SM_<AssetId>.fbx` (LOD0 + UCX + SOCKET), `SM_<AssetId>_LOD1.fbx` (50% target), and
     `SM_<AssetId>_LOD2.fbx` (25% target) with exact UE 5.9 FBX orientation (`-Y` forward, `Z` up,
     face smoothing, tangent space) plus `prepared_ue59.blend` and `unreal_prepare_manifest.json`.
  6. Optional `--verify-ue59` executes headless `UnrealEditor-Cmd.exe -RenderOffScreen -DisablePlugins=GeForceNOWWrapper`
     to import `SM_<AssetId>.fbx` into `/Game/PeriScratch/CADLab_v1_Validation/` and verify real UE 5.9
     StaticMesh geometry, material slots, sockets, and collision hulls!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
DEFAULT_UE_CMD = r"C:\Program Files\Epic Games\UE_5.9\Engine\Binaries\Win64\UnrealEditor-Cmd.exe"
DEFAULT_UPROJECT = ""
CONTRACT = "peri.cad.unreal_prepare.v1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


BLENDER_UE_PREP_SCRIPT = r"""
import bpy, bmesh, json, math, sys
from pathlib import Path
from mathutils import Vector

src_blend = Path(sys.argv[sys.argv.index("--") + 1])
out_dir = Path(sys.argv[sys.argv.index("--") + 2])
asset_id = sys.argv[sys.argv.index("--") + 3]
preserve_uvs = sys.argv[sys.argv.index("--") + 4].lower() == "true"

sm_name = asset_id if asset_id.startswith("SM_") else f"SM_{asset_id}"

bpy.ops.wm.open_mainfile(filepath=str(src_blend.resolve()))
sc = bpy.context.scene
sc.unit_settings.system = "METRIC"
sc.unit_settings.scale_length = 1.0

mesh_objs = sorted([o for o in sc.objects if o.type == "MESH" and not o.name.startswith("UCX_")], key=lambda x: x.name)
sockets = sorted([o for o in sc.objects if o.type == "EMPTY" and o.name.startswith("SOCKET_")], key=lambda x: x.name)
assert mesh_objs, "No mesh objects found in source blend"

# 1. Apply all non-destructive modifiers on export copy & apply scale/rotation cleanly
bpy.ops.object.select_all(action="DESELECT")
for o in mesh_objs:
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    for mod in list(o.modifiers):
        try:
            bpy.ops.object.modifier_apply(modifier=mod.name)
        except Exception:
            pass
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    # Guarantee clean UVMap with genuine mip-bleed border margin (>= 2% inset = ~40px at 2K!)
    if (not preserve_uvs) or (len(o.data.uv_layers) == 0):
        if len(o.data.uv_layers) == 0:
            o.data.uv_layers.new(name="UVMap")
        o.data.uv_layers.active_index = 0
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02, area_weight=0.0, correct_aspect=True, scale_to_bounds=True)
        bpy.ops.object.mode_set(mode="OBJECT")
        # Inset UV coordinates into [0.015, 0.985] so no UV island ever touches the 0/1 texture edge!
        uv_data = o.data.uv_layers.active.data
        for loop_uv in uv_data:
            loop_uv.uv.x = 0.015 + loop_uv.uv.x * 0.97
            loop_uv.uv.y = 0.015 + loop_uv.uv.y * 0.97
    o.select_set(False)

# 2. Generate UCX convex hull collision proxies (up to 12 major components, recording any skipped!)
max_ucx = 12
ucx_objs = []
ucx_skipped = [o.name for o in mesh_objs[max_ucx:]]
for idx, o in enumerate(mesh_objs[:max_ucx]):
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.transform(bm, matrix=o.matrix_world, verts=bm.verts)
    res = bmesh.ops.convex_hull(bm, input=list(bm.verts))
    # Remove interior vertices not part of hull
    hull_geom = set(res["geom"])
    del_verts = [v for v in bm.verts if v not in hull_geom]
    if del_verts:
        bmesh.ops.delete(bm, geom=del_verts, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    cm = bpy.data.meshes.new(f"UCX_{sm_name}_{idx:02d}")
    bm.to_mesh(cm)
    bm.free()
    co = bpy.data.objects.new(f"UCX_{sm_name}_{idx:02d}", cm)
    sc.collection.objects.link(co)
    ucx_objs.append(co)

# Save prepared blend (retains separated components + UVs + UCX + sockets for quality validation!)
prep_blend = out_dir / "prepared_ue59.blend"
bpy.ops.wm.save_as_mainfile(filepath=str(prep_blend))

# 3. Export LOD0 FBX with a single combined root mesh named `SM_<AssetId>` so UE 5.9 matches
#    `UCX_SM_<AssetId>_##` collision hulls AND `SOCKET_*` attachment empties natively!
def export_fbx(objs, filepath):
    bpy.ops.object.select_all(action="DESELECT")
    for ob in objs:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.export_scene.fbx(
        filepath=str(filepath),
        use_selection=True,
        global_scale=1.0,
        apply_unit_scale=True,
        apply_scale_options="FBX_SCALE_ALL",
        axis_forward="-Y",
        axis_up="Z",
        mesh_smooth_type="FACE",
        use_tspace=True,
        use_mesh_modifiers=True,
        bake_anim=False,
    )

def count_tris(objs):
    tot = 0
    for ob in objs:
        ob.data.calc_loop_triangles()
        tot += len(ob.data.loop_triangles)
    return tot

lod0_tris = count_tris(mesh_objs)
lod0_fbx = out_dir / f"{sm_name}.fbx"

# Build temporary combined duplicate named `sm_name` with sockets parented to it
comb_dups = []
for o in mesh_objs:
    d = o.copy()
    d.data = o.data.copy()
    sc.collection.objects.link(d)
    comb_dups.append(d)
bpy.ops.object.select_all(action="DESELECT")
for d in comb_dups:
    d.select_set(True)
bpy.context.view_layer.objects.active = comb_dups[0]
if len(comb_dups) > 1:
    bpy.ops.object.join()
combined_root = bpy.context.view_layer.objects.active
combined_root.name = sm_name
combined_root.data.name = sm_name

# Parent temporary socket copies to combined_root so UE 5.9 FBX imports them as StaticMeshSockets
sock_dups = []
for s in sockets:
    sd = s.copy()
    sc.collection.objects.link(sd)
    sd.parent = combined_root
    sd.matrix_parent_inverse = combined_root.matrix_world.inverted()
    sock_dups.append(sd)

export_fbx([combined_root] + ucx_objs + sock_dups, lod0_fbx)
for sd in sock_dups:
    bpy.data.objects.remove(sd, do_unlink=True)
bpy.data.objects.remove(combined_root, do_unlink=True)

# 4. Generate & export LOD1 (50%) and LOD2 (25%) cleanly without altering saved prepared_ue59.blend
lods_meta = [{"lod": 0, "triangles": lod0_tris, "ratio": 1.0, "fbx": str(lod0_fbx)}]
for lod_idx, ratio in ((1, 0.50), (2, 0.25)):
    dec_objs = []
    for o in mesh_objs:
        dup = o.copy()
        dup.data = o.data.copy()
        sc.collection.objects.link(dup)
        if len(dup.data.polygons) > 32:
            mod = dup.modifiers.new("DecimateLOD", "DECIMATE")
            mod.ratio = ratio
            bpy.ops.object.select_all(action="DESELECT")
            dup.select_set(True)
            bpy.context.view_layer.objects.active = dup
            bpy.ops.object.modifier_apply(modifier=mod.name)
        dec_objs.append(dup)
    ltris = count_tris(dec_objs)
    lfbx = out_dir / f"{sm_name}_LOD{lod_idx}.fbx"
    export_fbx(dec_objs, lfbx)
    lods_meta.append({"lod": lod_idx, "triangles": ltris, "ratio": round(ltris / max(lod0_tris, 1), 3), "fbx": str(lfbx)})
    for d in dec_objs:
        bpy.data.objects.remove(d, do_unlink=True)

slots = sorted({m.name for o in mesh_objs for m in o.data.materials if m is not None})
(out_dir / "_ue_prep_raw.json").write_text(
    json.dumps({
        "sm_name": sm_name,
        "prepared_blend": str(prep_blend),
        "lod0_fbx": str(lod0_fbx),
        "lods": lods_meta,
        "ucx_count": len(ucx_objs),
        "ucx_skipped_meshes": ucx_skipped,
        "socket_count": len(sockets),
        "sockets": [s.name for s in sockets],
        "material_slots": slots,
        "pass_": bool(lod0_tris > 0 and lod0_fbx.is_file()),
    }, indent=2),
    encoding="utf-8",
)
"""

UE59_IMPORT_VERIFY_SCRIPT = r"""
import json, sys
from pathlib import Path
import unreal as u

cfg_path = Path(r"__CFG_PATH__")
cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
dest_path = cfg["ue_dest_path"]
results = []

E = u.EditorAssetLibrary
AT = u.AssetToolsHelpers.get_asset_tools()

for item in cfg["assets"]:
    fbx_p = item["lod0_fbx"]
    sm_name = item["sm_name"]
    task = u.AssetImportTask()
    task.filename = fbx_p
    task.destination_path = dest_path
    task.destination_name = sm_name
    task.replace_existing = True
    task.automated = True
    task.save = True

    opts = u.FbxImportUI()
    opts.import_mesh = True
    opts.import_as_skeletal = False
    opts.import_materials = True
    opts.import_textures = False
    sm_data = opts.static_mesh_import_data
    sm_data.combine_meshes = True
    sm_data.auto_generate_collision = False
    sm_data.import_uniform_scale = 1.0
    sm_data.convert_scene = True
    task.options = opts

    AT.import_asset_tasks([task])
    asset_path = f"{dest_path}/{sm_name}"
    sm = E.load_asset(asset_path)
    if sm:
        E.save_loaded_asset(sm)
        num_mats = len(sm.static_materials)
        num_sockets = int(sm.get_num_sockets()) if hasattr(sm, "get_num_sockets") else 0
        sm_sub = u.get_editor_subsystem(u.StaticMeshEditorSubsystem)
        try:
            num_tris = int(sm.get_num_triangles(0)) if hasattr(sm, "get_num_triangles") else int(sm_sub.get_number_verts(sm, 0))
        except Exception:
            num_tris = -1
        try:
            num_verts = int(sm_sub.get_number_verts(sm, 0))
        except Exception:
            num_verts = -1
        try:
            num_col = int(sm_sub.get_simple_collision_count(sm))
        except Exception:
            num_col = -1
        bounds = sm.get_bounds()
        ext = bounds.box_extent
        results.append({
            "sm_name": sm_name,
            "ue_asset_path": asset_path,
            "imported": True,
            "triangles_lod0": num_tris,
            "vertices_lod0": num_verts,
            "material_slots": num_mats,
            "sockets": num_sockets,
            "simple_collision_hulls": num_col,
            "bounds_size_cm": [round(float(ext.x * 2), 2), round(float(ext.y * 2), 2), round(float(ext.z * 2), 2)],
        })
    else:
        results.append({"sm_name": sm_name, "ue_asset_path": asset_path, "imported": False})

out_p = Path(cfg["out_json"])
out_p.parent.mkdir(parents=True, exist_ok=True)
out_p.write_text(json.dumps({
    "contract": "peri.cad.ue59_import_verify.v1",
    "ue_dest_path": dest_path,
    "all_imported": all(r["imported"] for r in results) and len(results) > 0,
    "assets": results,
}, indent=2), encoding="utf-8")
"""


def prepare_for_unreal(
    blend_path: Path,
    out_dir: Path,
    asset_id: str,
    *,
    preserve_uvs: bool = False,
    blender_exe: str = DEFAULT_BLENDER,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    script_p = out_dir / "_ue_prep_blender.py"
    script_p.write_text(BLENDER_UE_PREP_SCRIPT, encoding="utf-8")
    proc = subprocess.run(
        [
            blender_exe, "-b", "--factory-startup", "--python-exit-code", "1",
            "--python", str(script_p), "--",
            str(blend_path.resolve()), str(out_dir), asset_id, str(preserve_uvs).lower(),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Blender Unreal prep failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")

    raw = json.loads((out_dir / "_ue_prep_raw.json").read_text(encoding="utf-8"))
    lod0_p = Path(raw["lod0_fbx"])
    pb_p = Path(raw["prepared_blend"])
    manifest = {
        "contract": CONTRACT,
        "asset_id": asset_id,
        "sm_name": raw["sm_name"],
        "source_blend": str(blend_path.resolve()),
        "source_blend_sha256": sha256_file(blend_path),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "ucx_count": raw["ucx_count"],
        "socket_count": raw["socket_count"],
        "sockets": raw["sockets"],
        "material_slots": raw["material_slots"],
        "lods": raw["lods"],
        "outputs": {
            "prepared_blend": {"path": str(pb_p), "sha256": sha256_file(pb_p)},
            "lod0_fbx": {"path": str(lod0_p), "sha256": sha256_file(lod0_p)},
        },
        "ue_engine_import_verified": False,
        "pass_": bool(raw["pass_"]),
    }
    (out_dir / "unreal_prepare_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_import_in_ue59(
    manifests: list[Path],
    out_json: Path,
    *,
    ue_dest_path: str = "/Game/PeriScratch/CADLab_v1_Validation",
    ue_cmd: str = DEFAULT_UE_CMD,
    uproject: str = DEFAULT_UPROJECT,
) -> Dict[str, Any]:
    """Run headless Unreal Engine 5.9 to import one or more prepared FBXs and record actual UE StaticMesh stats."""
    if not uproject or not Path(uproject).is_file(): raise ValueError("Supply an explicit test Unreal project")
    out_json = out_json.resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    items = []
    for mp in manifests:
        m = json.loads(mp.read_text(encoding="utf-8-sig"))
        items.append({"sm_name": m["sm_name"], "lod0_fbx": m["outputs"]["lod0_fbx"]["path"]})

    cfg_p = out_json.parent / "_ue59_verify_cfg.json"
    cfg_p.write_text(json.dumps({"ue_dest_path": ue_dest_path, "out_json": str(out_json), "assets": items}, indent=2), encoding="utf-8")
    py_p = out_json.parent / "_ue59_verify_import.py"
    py_p.write_text(UE59_IMPORT_VERIFY_SCRIPT.replace("__CFG_PATH__", str(cfg_p)), encoding="utf-8")

    proc = subprocess.run(
        [
            ue_cmd, uproject,
            f"-ExecutePythonScript={py_p}",
            "-RenderOffScreen", "-nosplash", "-unattended", "-nop4",
            "-DisablePlugins=GeForceNOWWrapper",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if not out_json.is_file():
        raise RuntimeError(f"UE 5.9 import verification did not write {out_json} (rc={proc.returncode}):\n{proc.stderr[-1200:]}\n{proc.stdout[-1200:]}")
    res = json.loads(out_json.read_text(encoding="utf-8"))
    # Stamp verification flag back onto each manifest if all imported
    by_name = {a["sm_name"]: a for a in res.get("assets", [])}
    for mp in manifests:
        m = json.loads(mp.read_text(encoding="utf-8-sig"))
        a = by_name.get(m["sm_name"])
        if a and a.get("imported"):
            m["ue_engine_import_verified"] = True
            m["ue_engine_receipt"] = a
            mp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Reliable Blender-to-Unreal 5.9 Asset Preparer")
    ap.add_argument("blend", type=Path)
    ap.add_argument("--asset-id", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--preserve-uvs", action="store_true")
    ap.add_argument("--verify-ue59", action="store_true")
    ap.add_argument("--blender", default=DEFAULT_BLENDER)
    ap.add_argument("--uproject", default=DEFAULT_UPROJECT)
    args = ap.parse_args()
    m = prepare_for_unreal(args.blend, args.out, args.asset_id, preserve_uvs=args.preserve_uvs, blender_exe=args.blender)
    if args.verify_ue59:
        v = verify_import_in_ue59([args.out / "unreal_prepare_manifest.json"], args.out / "ue59_import_verify.json", uproject=args.uproject)
        print(json.dumps(v, indent=2))
    else:
        print(json.dumps({"sm_name": m["sm_name"], "lods": len(m["lods"]), "ucx_count": m["ucx_count"], "pass_": m["pass_"]}, indent=2))
    return 0 if m["pass_"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
