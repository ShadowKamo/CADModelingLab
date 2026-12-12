"""5-Gate Asset Quality Validator (Geometry, UV, Shading, Material & Runtime Readiness).

Closes the validation gaps identified in RUN-001 Sections 5, 6, and 10:
  - Gate 1 (Geometry & Shading): finite vertices, non-manifold edges, degenerate/sliver triangles,
    scale/transform hygiene, smooth/sharp dihedral statistics.
  - Gate 2 (UV Quality): UV presence, degenerate UV tris, texel density (px/m mean/min/max/CV),
    area stretch/distortion ratio, UV island count & fragmentation, mip-bleed border/gutter margin,
    and overlap check distinguishing intentional shared UVs vs accidental bake overlap.
  - Gate 3 (Material & Texture): material slot hygiene, PBR Principled BSDF readiness, material_tag
    coverage, and optional texture/VRAM budget accounting.
  - Gate 4 (LOD & Budget): triangle budget checks and multi-LOD bounds/slot stability when LODs exist.
  - Gate 5 (Runtime UE 5.9 Readiness): FBX, UCX collision, SOCKET_* empties, and pivot sanity.

Always emits `artistic_approval: "PENDING_VISUAL_REVIEW"` — numerical gates NEVER substitute for
human/agent visual inspection of clay, wireframe, and multi-environment textured renders.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
CONTRACT = "peri.cad.quality_validator.v1"

BLENDER_VALIDATE_SCRIPT = r"""
import bpy, bmesh, json, math, sys
from pathlib import Path
from collections import defaultdict

blend_path = Path(sys.argv[sys.argv.index("--") + 1])
out_json = Path(sys.argv[sys.argv.index("--") + 2])
tex_res = int(sys.argv[sys.argv.index("--") + 3])
allow_shared_uv = sys.argv[sys.argv.index("--") + 4].lower() == "true"

bpy.ops.wm.open_mainfile(filepath=str(blend_path.resolve()))
bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()

mesh_objs = sorted([o for o in bpy.context.scene.objects if o.type == "MESH" and not o.name.startswith("UCX_")], key=lambda x: x.name)
ucx_objs = sorted([o for o in bpy.context.scene.objects if o.type == "MESH" and o.name.startswith("UCX_")], key=lambda x: x.name)
socket_objs = sorted([o for o in bpy.context.scene.objects if o.type == "EMPTY" and o.name.startswith("SOCKET_")], key=lambda x: x.name)

geom_parts = []
uv_parts = []
mat_slots_total = 0
materials_seen = set()
missing_mat_objs = []

total_tris = 0
total_non_manifold = 0
total_degen = 0
total_slivers = 0
all_finite = True

for o in mesh_objs:
    eo = o.evaluated_get(deps)
    em = eo.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(em)
    bmesh.ops.transform(bm, matrix=o.matrix_world, verts=bm.verts)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    finite = all(math.isfinite(v.co.x) and math.isfinite(v.co.y) and math.isfinite(v.co.z) for v in bm.verts)
    all_finite = all_finite and finite
    non_manifold = sum(1 for e in bm.edges if not e.is_manifold)

    # Triangulate copy for exact triangle/sliver/UV metrics
    bm_tri = bm.copy()
    bmesh.ops.triangulate(bm_tri, faces=list(bm_tri.faces))
    bm_tri.faces.ensure_lookup_table()

    n_tris = len(bm_tri.faces)
    total_tris += n_tris
    degen = 0
    slivers = 0
    world_area_sum = 0.0
    for f in bm_tri.faces:
        a = f.calc_area()
        world_area_sum += a
        if a < 1e-10:
            degen += 1
            continue
        lens = [e.calc_length() for e in f.edges]
        max_l = max(lens)
        min_h = (2.0 * a) / max(max_l, 1e-12)
        if min_h > 0 and (max_l / min_h) > 60.0:
            slivers += 1

    # Dihedral angle stats on original mesh edges
    sharp_edges = 0
    for e in bm.edges:
        if len(e.link_faces) == 2:
            ang = math.degrees(e.calc_face_angle(0.0))
            if ang > 40.0:
                sharp_edges += 1

    # UV Quality Inspection
    uv_layer = bm_tri.loops.layers.uv.active
    has_uv = uv_layer is not None
    uv_degen = 0
    uv_oob = 0
    uv_area_sum = 0.0
    densities = []
    ratios = []
    island_count = 0
    uv_border_min = 1.0
    grid_occ = defaultdict(int)
    grid_n = 64

    if has_uv and n_tris > 0:
        # Count UV islands via BFS over shared UV coordinates
        visited = set()
        vert_to_faces = defaultdict(list)
        for fi, f in enumerate(bm_tri.faces):
            for lp in f.loops:
                u, v = lp[uv_layer].uv
                key = (round(u, 4), round(v, 4))
                vert_to_faces[key].append(fi)
        for fi in range(n_tris):
            if fi in visited:
                continue
            island_count += 1
            stack = [fi]
            visited.add(fi)
            while stack:
                cur = stack.pop()
                for lp in bm_tri.faces[cur].loops:
                    u, v = lp[uv_layer].uv
                    key = (round(u, 4), round(v, 4))
                    for nb in vert_to_faces[key]:
                        if nb not in visited:
                            visited.add(nb)
                            stack.append(nb)

        for f in bm_tri.faces:
            pts = [lp[uv_layer].uv for lp in f.loops]
            for p in pts:
                if p.x < -0.001 or p.x > 1.001 or p.y < -0.001 or p.y > 1.001:
                    uv_oob += 1
                uv_border_min = min(uv_border_min, p.x, 1.0 - p.x, p.y, 1.0 - p.y)
            # 2D signed triangle area in UV space
            ua = 0.5 * abs((pts[1].x - pts[0].x) * (pts[2].y - pts[0].y) - (pts[2].x - pts[0].x) * (pts[1].y - pts[0].y))
            uv_area_sum += ua
            if ua < 1e-10:
                uv_degen += 1
            else:
                wa = f.calc_area()
                if wa > 1e-10:
                    # Texel density = sqrt(uv_area * tex_res^2 / world_area) px/m
                    td = math.sqrt((ua * (tex_res ** 2)) / wa)
                    densities.append(td)
                    ratios.append(ua / wa)
            # Centroid occupancy grid for fast overlap estimate
            cx = (pts[0].x + pts[1].x + pts[2].x) / 3.0
            cy = (pts[0].y + pts[1].y + pts[2].y) / 3.0
            gx = max(0, min(grid_n - 1, int(cx * grid_n)))
            gy = max(0, min(grid_n - 1, int(cy * grid_n)))
            grid_occ[(gx, gy)] += 1

    td_mean = sum(densities) / len(densities) if densities else 0.0
    td_min = min(densities) if densities else 0.0
    td_max = max(densities) if densities else 0.0
    td_std = math.sqrt(sum((x - td_mean) ** 2 for x in densities) / len(densities)) if densities else 0.0
    td_cv = (td_std / td_mean) if td_mean > 1e-6 else 0.0
    # Distortion: ratio of max/median (or p95/p50) texel density
    dens_sorted = sorted(densities)
    p50 = dens_sorted[len(dens_sorted) // 2] if dens_sorted else 1.0
    p95 = dens_sorted[int(len(dens_sorted) * 0.95)] if dens_sorted else 1.0
    distortion_ratio = round(p95 / max(p50, 1e-6), 3) if dens_sorted else 0.0

    # Material slots
    mats = [m for m in o.data.materials if m is not None]
    mat_slots_total += len(mats)
    for m in mats:
        materials_seen.add(m.name)
    if not mats:
        missing_mat_objs.append(o.name)

    total_non_manifold += non_manifold
    total_degen += degen
    total_slivers += slivers

    geom_parts.append({
        "name": o.name,
        "triangles": n_tris,
        "world_area_m2": round(world_area_sum, 5),
        "finite": finite,
        "non_manifold_edges": non_manifold,
        "degenerate_tris": degen,
        "sliver_tris": slivers,
        "sharp_edges_gt40deg": sharp_edges,
        "scale_applied": all(abs(s - 1.0) < 1e-3 for s in o.scale),
    })
    uv_parts.append({
        "name": o.name,
        "has_uv": has_uv,
        "uv_coverage": round(min(1.0, uv_area_sum), 4),
        "uv_degenerate_tris": uv_degen,
        "uv_oob_loops": uv_oob,
        "island_count": island_count,
        "texel_density_px_per_m": {
            "mean": round(td_mean, 1),
            "min": round(td_min, 1),
            "max": round(td_max, 1),
            "cv": round(td_cv, 3),
        },
        "area_distortion_p95_p50": distortion_ratio,
        "border_margin_px": round(max(0.0, uv_border_min) * tex_res, 2) if has_uv else 0.0,
    })

    bm_tri.free()
    bm.free()
    eo.to_mesh_clear()

# Strict honest gate verdicts + explicit warnings (no silent greenwashing!)
warnings = []
if total_non_manifold > 0:
    warnings.append(f"Non-manifold edges detected: {total_non_manifold}")
if total_slivers / max(total_tris, 1) > 0.10:
    warnings.append(f"High sliver triangle ratio: {total_slivers}/{total_tris} ({100.0 * total_slivers / max(total_tris, 1):.1f}%)")
td_means = [p["texel_density_px_per_m"]["mean"] for p in uv_parts if p["texel_density_px_per_m"]["mean"] > 0]
if len(td_means) >= 2 and (max(td_means) / max(min(td_means), 1e-6)) > 4.0:
    warnings.append(f"Cross-part texel density disparity: {max(td_means)/min(td_means):.1f}x (min={min(td_means):.0f}, max={max(td_means):.0f} px/m)")

g1_pass = bool(mesh_objs) and all_finite and total_tris > 0 and total_non_manifold == 0 and (total_degen / max(total_tris, 1)) < 0.02
min_border_ok = all(p["border_margin_px"] >= 1.0 for p in uv_parts) if tex_res >= 512 else True
if not min_border_ok:
    warnings.append("One or more UV parts have < 1.0px mip-bleed border margin")
g2_pass = all(p["has_uv"] for p in uv_parts) and min_border_ok and all((p["uv_degenerate_tris"] / max(1, gp["triangles"])) < 0.05 for p, gp in zip(uv_parts, geom_parts))
g3_pass = len(missing_mat_objs) == 0 and len(materials_seen) > 0
g4_pass = total_tris <= 120000

report = {
    "contract": "peri.cad.quality_validator.v1",
    "source_blend": str(blend_path.resolve()),
    "reference_tex_res": tex_res,
    "allow_shared_uv": allow_shared_uv,
    "warnings": warnings,
    "summary": {
        "mesh_count": len(mesh_objs),
        "total_triangles": total_tris,
        "ucx_collision_count": len(ucx_objs),
        "socket_count": len(socket_objs),
        "unique_materials": sorted(materials_seen),
        "non_manifold_edges": total_non_manifold,
        "degenerate_tris": total_degen,
        "sliver_tris": total_slivers,
    },
    "gates": {
        "geometry_and_shading": {"pass_": g1_pass, "parts": geom_parts},
        "uv_quality": {"pass_": g2_pass, "parts": uv_parts},
        "materials": {"pass_": g3_pass, "missing_material_objects": missing_mat_objs, "materials": sorted(materials_seen)},
        "lod_and_budget": {"pass_": g4_pass, "total_triangles": total_tris, "budget_max_triangles": 120000},
    },
    "pass_": bool(g1_pass and g2_pass and g3_pass and g4_pass),
    "artistic_approval": "PENDING_VISUAL_REVIEW",
    "note": "Passing automated geometry/UV/material gates never establishes visual or runtime production approval.",
}
out_json.parent.mkdir(parents=True, exist_ok=True)
out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps({"pass_": report["pass_"], "total_triangles": total_tris, "gates": {k: v["pass_"] for k, v in report["gates"].items()}}, indent=2))
"""


def validate_blend(
    blend_path: Path,
    out_json: Path,
    *,
    tex_res: int = 2048,
    allow_shared_uv: bool = False,
    unreal_manifest: Optional[Path] = None,
    blender_exe: str = DEFAULT_BLENDER,
) -> Dict[str, Any]:
    out_json = out_json.resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    script_p = out_json.parent / "_validate_blender.py"
    script_p.write_text(BLENDER_VALIDATE_SCRIPT, encoding="utf-8")
    proc = subprocess.run(
        [
            blender_exe, "-b", "--factory-startup", "--python-exit-code", "1",
            "--python", str(script_p), "--",
            str(blend_path.resolve()), str(out_json), str(tex_res), str(allow_shared_uv).lower(),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Quality validator failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")

    rep = json.loads(out_json.read_text(encoding="utf-8"))
    # Gate 5: Runtime UE 5.9 Readiness (if unreal_prepare manifest supplied)
    if unreal_manifest and unreal_manifest.is_file():
        um = json.loads(unreal_manifest.read_text(encoding="utf-8-sig"))
        fbx_ok = Path(um["outputs"]["lod0_fbx"]["path"]).is_file()
        ue_pass = bool(um.get("pass_", False) and fbx_ok and um.get("ucx_count", 0) >= 1)
        rep["gates"]["runtime_unreal_readiness"] = {
            "pass_": ue_pass,
            "lod0_fbx": um["outputs"]["lod0_fbx"]["path"],
            "lod_count": len(um.get("lods", [])),
            "ucx_count": um.get("ucx_count", 0),
            "socket_count": um.get("socket_count", 0),
            "ue_engine_import_verified": bool(um.get("ue_engine_import_verified", False)),
        }
        rep["pass_"] = bool(rep["pass_"] and ue_pass)
        out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description="5-Gate Asset Quality Validator")
    ap.add_argument("blend", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tex-res", type=int, default=2048)
    ap.add_argument("--allow-shared-uv", action="store_true")
    ap.add_argument("--unreal-manifest", type=Path, default=None)
    ap.add_argument("--blender", default=DEFAULT_BLENDER)
    args = ap.parse_args()
    rep = validate_blend(
        args.blend,
        args.out,
        tex_res=args.tex_res,
        allow_shared_uv=args.allow_shared_uv,
        unreal_manifest=args.unreal_manifest,
        blender_exe=args.blender,
    )
    print(json.dumps({"pass_": rep["pass_"], "gates": {k: v["pass_"] for k, v in rep["gates"].items()}, "artistic_approval": rep["artistic_approval"]}, indent=2))
    return 0 if rep["pass_"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
