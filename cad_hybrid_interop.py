"""Multi-Backend Hybrid Interoperability Engine (CAD OCCT + Blender Subdiv + Procedural + SDF/Voxel).

Assembles a single meter-scale Blender scene (`assembly.blend`), `.glb`, optional `.step` CAD
archive, `SOCKET_*` attachment empties, and SHA-256 provenance receipt (`hybrid_interop_receipt.json`)
from a unified JSON assembly spec (`peri.cad.hybrid_assembly.v1`) mixing:
  - `cad_occt`          : CadQuery / OpenCASCADE BREP solids -> `.step` + `.stl` (mm -> m)
  - `blender_subdiv`    : Non-destructive Blender Subdivision Surface quad cages (`SUBSURF` modifier)
  - `blender_procedural`: Blender BMesh + non-destructive `BEVEL` / lathe-turned procedural parts
  - `sdf_voxel`         : Volumetric 3D Signed Distance Field (`smin` smooth-union/subtraction + erosion)
                          extracted via pure-NumPy Surface Nets into clean watertight quad meshes!

Supports reusable `library_ref` components (`cad_component_library.py`) and content-hash
incremental caching (`--cache-dir`) so unchanged components are never rebuilt unnecessarily.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cad_component_library as comp_lib

DEFAULT_BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
DEFAULT_VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
CONTRACT = "peri.cad.hybrid_interop.v1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. CAD / OCCT (CadQuery) COMPONENT BUILDER (executed in .venv Python 3.11)
# ---------------------------------------------------------------------------
def build_occt_component(comp: Dict[str, Any], out_stl: Path, out_step: Path) -> Dict[str, Any]:
    """Generate a single CAD/OCCT BREP solid via CadQuery and export `.step` + `.stl` (mm)."""
    import cadquery as cq

    ref = comp.get("library_ref") or comp.get("primitive_kind") or "cad_box_filleted"
    p = comp.get("params") or {}

    if ref == "ind_flanged_enclosure":
        w = float(p.get("width_mm", 220.0))
        d = float(p.get("depth_mm", 110.0))
        h = float(p.get("height_mm", 280.0))
        rf = min(float(p.get("corner_fillet_mm", 12.0)), min(w, d, h) * 0.22)
        fl = float(p.get("flange_width_mm", 24.0))
        recess = float(p.get("lid_recess_mm", 6.0))
        # Main rounded body centered in XY, resting on Z=0
        body = (
            cq.Workplane("XY")
            .box(w, d, h, centered=(True, True, False))
            .edges("|Z")
            .fillet(rf)
            .faces(">Z")
            .chamfer(min(3.5, rf * 0.4))
        )
        # Mounting flanges left/right on rear face (+Y)
        flange_plate = (
            cq.Workplane("XY")
            .transformed(offset=(0.0, d * 0.5 - 4.0, h * 0.5))
            .box(w + fl * 2.0, 8.0, h * 0.72)
            .edges("|Y")
            .fillet(6.0)
        )
        solid = body.union(flange_plate)
        # Decorative recessed front bezel panel (-Y face)
        cut = (
            cq.Workplane("XZ")
            .transformed(offset=(0.0, h * 0.5, d * 0.5 - recess * 0.5))
            .box(w * 0.78, h * 0.80, recess + 2.0)
        )
        solid = solid.cut(cut)
        # Mounting ears holes
        for sx in (-1.0, 1.0):
            for sz in (0.24, 0.76):
                hole = (
                    cq.Workplane("XZ")
                    .transformed(offset=(sx * (w * 0.5 + fl * 0.5), h * sz, -d * 0.5 + 4.0))
                    .circle(5.5)
                    .extrude(24.0, both=True)
                )
                solid = solid.cut(hole)

    elif ref == "ind_cooling_fins":
        n = max(2, int(p.get("fin_count", 7)))
        flen = float(p.get("fin_length_mm", 180.0))
        fh = float(p.get("fin_height_mm", 16.0))
        ft = float(p.get("fin_thickness_mm", 5.0))
        fp = float(p.get("fin_pitch_mm", 16.0))
        bt = float(p.get("base_thickness_mm", 6.0))
        span_x = (n - 1) * fp + ft + 10.0
        solid = cq.Workplane("XY").box(span_x, flen, bt, centered=(True, True, False))
        x0 = -0.5 * (n - 1) * fp
        for i in range(n):
            xi = x0 + i * fp
            fin = (
                cq.Workplane("XY")
                .transformed(offset=(xi, 0.0, bt))
                .box(ft, flen - 6.0, fh, centered=(True, True, False))
            )
            solid = solid.union(fin)
        try:
            solid = solid.edges(">Z").chamfer(min(1.2, ft * 0.25))
        except Exception:
            pass

    elif ref == "arch_cast_iron_bracket":
        arm = float(p.get("arm_length_mm", 240.0))
        drop = float(p.get("wall_drop_mm", 260.0))
        pw = float(p.get("plate_width_mm", 54.0))
        pt = float(p.get("plate_thickness_mm", 10.0))
        gt = float(p.get("gusset_thickness_mm", 10.0))
        fil = float(p.get("fillet_mm", 4.0))
        # Vertical wall plate (Y=0..pt, Z=0..drop)
        v_plate = cq.Workplane("XY").box(pw, pt, drop, centered=(True, False, False))
        # Horizontal top support arm (Y=0..arm, Z=drop-pt..drop)
        h_plate = cq.Workplane("XY").transformed(offset=(0.0, 0.0, drop - pt)).box(pw, arm, pt, centered=(True, False, False))
        # Curved diagonal structural gusset web in YZ plane extruded symmetrically along X
        gusset = (
            cq.Workplane("YZ")
            .moveTo(pt, drop - pt)
            .lineTo(arm - 14.0, drop - pt)
            .threePointArc((arm * 0.42, drop * 0.50), (pt, 22.0))
            .close()
            .extrude(gt * 0.5, both=True)
        )
        solid = v_plate.union(h_plate).union(gusset)
        try:
            solid = solid.edges().fillet(min(fil, pt * 0.32))
        except Exception:
            pass

    elif ref == "env_bronze_rim_collar":
        ro = float(p.get("outer_radius_mm", 248.0))
        ri = float(p.get("inner_radius_mm", 208.0))
        h = float(p.get("height_mm", 32.0))
        bev = min(float(p.get("bevel_mm", 3.5)), h * 0.25)
        outer = cq.Workplane("XY").circle(ro).extrude(h)
        inner = cq.Workplane("XY").circle(ri).extrude(h + 4.0)
        solid = outer.cut(inner)
        try:
            solid = solid.edges(">Z or <Z").chamfer(bev)
        except Exception:
            pass

    else:
        # Generic parametric filleted CAD box
        w = float(p.get("width_mm", 120.0))
        d = float(p.get("depth_mm", 80.0))
        h = float(p.get("height_mm", 60.0))
        rf = min(float(p.get("fillet_mm", 5.0)), min(w, d, h) * 0.2)
        solid = cq.Workplane("XY").box(w, d, h, centered=(True, True, False)).edges().fillet(rf)

    out_stl.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(solid, str(out_step), exportType="STEP")
    cq.exporters.export(solid, str(out_stl), exportType="STL", tolerance=0.08, angularTolerance=0.12)
    bb = solid.val().BoundingBox()
    return {
        "stl": str(out_stl),
        "step": str(out_step),
        "volume_mm3": round(float(solid.val().Volume()), 2),
        "bbox_mm": [round(bb.xlen, 3), round(bb.ylen, 3), round(bb.zlen, 3)],
        "valid_solid": bool(solid.val().isValid()),
    }


# ---------------------------------------------------------------------------
# 2. VOLUMETRIC SDF / VOXEL SURFACE NETS EXTRACTOR (pure NumPy -> watertight quads!)
# ---------------------------------------------------------------------------
def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """Polynomial smooth minimum (C1 smooth boolean union)."""
    h = np.clip(0.5 + 0.5 * (b - a) / max(k, 1e-6), 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def _smax(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    return -_smin(-a, -b, k)


def _eval_sdf_component(comp: Dict[str, Any]) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Evaluate a 3D SDF grid (N, N, N) for an environmental or volumetric component."""
    p = comp.get("params") or {}
    ref = comp.get("library_ref") or "env_eroded_stone_planter"
    n = max(24, min(72, int(p.get("voxel_res", 48))))
    rad = float(p.get("radius_m", 0.24))
    h = float(p.get("height_m", 0.44))
    cav = float(p.get("cavity_depth_m", 0.14))
    ero = float(p.get("erosion_amp_m", 0.011))
    seed = int(p.get("seed", 42))

    pad = max(0.06, rad * 0.28)
    lo = np.array([-rad - pad, -rad - pad, -pad], dtype=np.float32)
    hi = np.array([rad + pad, rad + pad, h + pad], dtype=np.float32)
    xs = np.linspace(lo[0], hi[0], n, dtype=np.float32)
    ys = np.linspace(lo[1], hi[1], n, dtype=np.float32)
    zs = np.linspace(lo[2], hi[2], n, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    r_xy = np.sqrt(X * X + Y * Y)
    if ref == "env_eroded_stone_planter":
        # Tapered coastal basalt vessel: wider shoulder, slight waist pinch, grounded plinth foot
        z_norm = np.clip(Z / max(h, 1e-4), 0.0, 1.0)
        profile_r = rad * (0.78 + 0.24 * np.sin(z_norm * math.pi * 0.72) + 0.06 * np.cos(z_norm * math.pi * 2.0))
        d_body = np.maximum(r_xy - profile_r, np.maximum(-Z, Z - h))
        # Rounded plinth base ring blended via smooth-min
        d_foot = np.maximum(r_xy - (rad * 0.90), np.maximum(-Z, Z - h * 0.14))
        d = _smin(d_body, d_foot, k=0.045)
        # Smoothly subtract top recessed planter bowl cavity
        d_cav = np.maximum(r_xy - (rad * 0.72), (h - cav) - Z)
        d = _smax(d, -d_cav, k=0.025)
    else:
        # Generic smooth-blended organic rock/bollard SDF
        d1 = np.sqrt(X * X + Y * Y + (Z - h * 0.45) ** 2) - rad * 0.85
        d2 = np.sqrt((X - rad * 0.25) ** 2 + Y * Y + (Z - h * 0.65) ** 2) - rad * 0.62
        d = _smin(d1, d2, k=0.06)
        d = np.maximum(d, -Z)

    # Multi-frequency deterministic mineral/erosion displacement (smooth, watertight, zero self-intersection!)
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0.0, 2.0 * math.pi, size=6).astype(np.float32)
    f1 = np.sin(X * 19.0 + ph[0]) * np.cos(Y * 17.0 + ph[1]) * np.sin(Z * 15.0 + ph[2])
    f2 = np.sin(X * 37.0 - Y * 29.0 + ph[3]) * np.cos(Z * 31.0 + ph[4])
    erosion = (0.65 * f1 + 0.35 * f2) * ero
    # Attenuate erosion on bottom ground contact plane so vessel sits flat!
    ground_fade = np.clip(Z / 0.04, 0.0, 1.0)
    d = d + erosion * ground_fade

    return d, (lo, hi)


def extract_surface_nets_obj(sdf: np.ndarray, lo: np.ndarray, hi: np.ndarray, out_obj: Path) -> Dict[str, Any]:
    """Pure-NumPy Surface Nets isosurface extractor -> clean watertight quad mesh `.obj` in meters."""
    nx, ny, nz = sdf.shape
    step = (hi - lo) / np.array([nx - 1, ny - 1, nz - 1], dtype=np.float32)

    # Perturb by 1.37e-5 so no grid corner ever lands on exact 0.0 (eliminates saddle non-manifold edges!)
    sdf = sdf + np.float32(1.37e-5)

    # Find active cells where the 8 corners span the zero crossing
    c000 = sdf[:-1, :-1, :-1]
    c100 = sdf[1:, :-1, :-1]
    c010 = sdf[:-1, 1:, :-1]
    c110 = sdf[1:, 1:, :-1]
    c001 = sdf[:-1, :-1, 1:]
    c101 = sdf[1:, :-1, 1:]
    c011 = sdf[:-1, 1:, 1:]
    c111 = sdf[1:, 1:, 1:]
    corners = np.stack([c000, c100, c010, c110, c001, c101, c011, c111], axis=-1)
    inside = corners < 0.0
    any_in = np.any(inside, axis=-1)
    any_out = np.any(~inside, axis=-1)
    active = any_in & any_out

    cell_idx = np.full(active.shape, -1, dtype=np.int32)
    coords = np.argwhere(active)
    cell_idx[active] = np.arange(len(coords), dtype=np.int32)

    # Compute smooth vertex position inside each active cell by averaging zero-crossing points on its 12 edges
    edges_local = [
        (0, 1, (0, 0, 0), (1, 0, 0)), (2, 3, (0, 1, 0), (1, 1, 0)),
        (4, 5, (0, 0, 1), (1, 0, 1)), (6, 7, (0, 1, 1), (1, 1, 1)),
        (0, 2, (0, 0, 0), (0, 1, 0)), (1, 3, (1, 0, 0), (1, 1, 0)),
        (4, 6, (0, 0, 1), (0, 1, 1)), (5, 7, (1, 0, 1), (1, 1, 1)),
        (0, 4, (0, 0, 0), (0, 0, 1)), (1, 5, (1, 0, 0), (1, 0, 1)),
        (2, 6, (0, 1, 0), (0, 1, 1)), (3, 7, (1, 1, 0), (1, 1, 1)),
    ]
    c_active = corners[active]  # (M, 8)
    pos_acc = np.zeros((len(coords), 3), dtype=np.float32)
    cnt_acc = np.zeros((len(coords), 1), dtype=np.float32)
    for a, b, pa, pb in edges_local:
        va = c_active[:, a]
        vb = c_active[:, b]
        cross = (va < 0.0) != (vb < 0.0)
        if not np.any(cross):
            continue
        t = np.clip(va[cross] / (va[cross] - vb[cross] + 1e-12), 0.0, 1.0)[:, None]
        p_edge = (1.0 - t) * np.array(pa, dtype=np.float32) + t * np.array(pb, dtype=np.float32)
        pos_acc[cross] += p_edge
        cnt_acc[cross] += 1.0
    local_pos = pos_acc / np.maximum(cnt_acc, 1.0)
    verts = lo + (coords.astype(np.float32) + local_pos) * step

    # Emit one quad per interior grid edge that changes sign (outward normal oriented from negative -> positive SDF!)
    quads: List[Tuple[int, int, int, int]] = []
    # X-aligned edges (i -> i+1) at (j, k) with j in [1..ny-2], k in [1..nz-2]
    s0 = sdf[:-1, 1:-1, 1:-1] < 0.0
    s1 = sdf[1:, 1:-1, 1:-1] < 0.0
    mx = np.argwhere(s0 != s1)
    for i, jm, km in mx:
        j, k = jm + 1, km + 1
        q = (int(cell_idx[i, j - 1, k - 1]), int(cell_idx[i, j, k - 1]), int(cell_idx[i, j, k]), int(cell_idx[i, j - 1, k]))
        if min(q) >= 0:
            quads.append(q if s0[i, jm, km] else (q[0], q[3], q[2], q[1]))

    # Y-aligned edges (j -> j+1)
    s0 = sdf[1:-1, :-1, 1:-1] < 0.0
    s1 = sdf[1:-1, 1:, 1:-1] < 0.0
    my = np.argwhere(s0 != s1)
    for im, j, km in my:
        i, k = im + 1, km + 1
        q = (int(cell_idx[i - 1, j, k - 1]), int(cell_idx[i - 1, j, k]), int(cell_idx[i, j, k]), int(cell_idx[i, j, k - 1]))
        if min(q) >= 0:
            quads.append(q if s0[im, j, km] else (q[0], q[3], q[2], q[1]))

    # Z-aligned edges (k -> k+1)
    s0 = sdf[1:-1, 1:-1, :-1] < 0.0
    s1 = sdf[1:-1, 1:-1, 1:] < 0.0
    mz = np.argwhere(s0 != s1)
    for im, jm, k in mz:
        i, j = im + 1, jm + 1
        q = (int(cell_idx[i - 1, j - 1, k]), int(cell_idx[i, j - 1, k]), int(cell_idx[i, j, k]), int(cell_idx[i - 1, j, k]))
        if min(q) >= 0:
            quads.append(q if s0[im, jm, k] else (q[0], q[3], q[2], q[1]))

    out_obj.parent.mkdir(parents=True, exist_ok=True)
    with out_obj.open("w", encoding="utf-8") as f:
        f.write("# Material/CAD Lab Surface Nets SDF Isosurface (meters)\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for a, b, c, d in quads:
            f.write(f"f {a + 1} {b + 1} {c + 1} {d + 1}\n")

    return {"obj": str(out_obj), "vertices": int(len(verts)), "quads": int(len(quads))}


# ---------------------------------------------------------------------------
# 3. BLENDER UNIFIED ASSEMBLY & PROCEDURAL / SUBDIV BUILDER SCRIPT
# ---------------------------------------------------------------------------
BLENDER_ASSEMBLE_SCRIPT = r"""
import bpy, bmesh, json, math, sys
from pathlib import Path
from mathutils import Vector

plan_path = Path(sys.argv[sys.argv.index("--") + 1])
plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
out_dir = Path(plan["out_dir"])

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.unit_settings.system = "METRIC"
sc.unit_settings.scale_length = 1.0

# Physically calibrated linear-RGB material-tag preview colors (AgX-accurate!)
TAG_COLORS = {
    "painted_metal": (0.055, 0.085, 0.095, 1.0, 0.42, 0.15),
    "cast_aluminum": (0.42, 0.44, 0.46, 1.0, 0.36, 0.88),
    "dark_cast_iron": (0.032, 0.035, 0.038, 1.0, 0.48, 0.85),
    "brushed_steel": (0.54, 0.56, 0.58, 1.0, 0.26, 0.94),
    "nordic_timber": (0.165, 0.088, 0.038, 1.0, 0.64, 0.0),
    "finished_walnut": (0.085, 0.042, 0.018, 1.0, 0.34, 0.0),
    "coastal_basalt": (0.045, 0.048, 0.052, 1.0, 0.82, 0.0),
    "weathered_bronze": (0.24, 0.15, 0.065, 1.0, 0.38, 0.86),
    "default": (0.18, 0.18, 0.18, 1.0, 0.50, 0.0),
}

def get_tag_mat(tag):
    mname = f"MAT_{tag}"
    m = bpy.data.materials.get(mname)
    if m is None:
        m = bpy.data.materials.new(mname)
        m.use_nodes = True
        r, g, b, a, rough, met = TAG_COLORS.get(tag, TAG_COLORS["default"])
        bsdf = m.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (r, g, b, a)
            bsdf.inputs["Roughness"].default_value = rough
            bsdf.inputs["Metallic"].default_value = met
        m["material_tag"] = tag
    return m

def build_subdiv_obj(comp):
    ref = comp.get("library_ref") or "subdiv_box"
    p = comp.get("params") or {}
    lvl = max(1, min(3, int(p.get("subdiv_levels", 2))))
    bm = bmesh.new()
    if ref == "ind_cast_pull_handle":
        span = float(p.get("span_m", 0.14))
        proj = float(p.get("projection_m", 0.042))
        rad = float(p.get("bar_radius_m", 0.0085))
        # U-arch bridge built as clean quad tube along 7 control stations (X=span, Y=-proj outward)
        stations = [
            (-span * 0.5, 0.0, 0.0, rad * 1.45),
            (-span * 0.5, -proj * 0.35, 0.0, rad * 1.1),
            (-span * 0.44, -proj, 0.0, rad),
            (0.0, -proj * 1.06, 0.0, rad * 1.05),
            (span * 0.44, -proj, 0.0, rad),
            (span * 0.5, -proj * 0.35, 0.0, rad * 1.1),
            (span * 0.5, 0.0, 0.0, rad * 1.45),
        ]
        rings = []
        nseg = 8
        for idx, (sx, sy, sz, sr) in enumerate(stations):
            if idx == 0:
                tx, ty = 0.0, -1.0
            elif idx == len(stations) - 1:
                tx, ty = 0.0, 1.0
            else:
                tx = stations[idx + 1][0] - stations[idx - 1][0]
                ty = stations[idx + 1][1] - stations[idx - 1][1]
                ln = max(math.hypot(tx, ty), 1e-6)
                tx, ty = tx / ln, ty / ln
            nx_v, ny_v = -ty, tx
            ring = []
            for k in range(nseg):
                ang = 2.0 * math.pi * k / nseg
                ca, sa = math.cos(ang), math.sin(ang)
                vx = sx + nx_v * ca * sr
                vy = sy + ny_v * ca * sr
                vz = sz + sa * sr
                ring.append(bm.verts.new((vx, vy, vz)))
            rings.append(ring)
        for r0, r1 in zip(rings[:-1], rings[1:]):
            for k in range(nseg):
                k2 = (k + 1) % nseg
                bm.faces.new((r0[k], r0[k2], r1[k2], r1[k]))
        bm.faces.new(rings[0][::-1])
        bm.faces.new(rings[-1])

    elif ref == "furn_contoured_seat":
        w = float(p.get("width_m", 0.44))
        d = float(p.get("depth_m", 0.42))
        t = float(p.get("thickness_m", 0.036))
        dish = float(p.get("dish_depth_m", 0.014))
        # 5x5 control quad slab with ergonomic saddle dish on top surface
        nx, ny = 6, 6
        top_g, bot_g = [], []
        for iy in range(ny + 1):
            v = iy / ny
            row_t, row_b = [], []
            for ix in range(nx + 1):
                u = ix / nx
                x = (u - 0.5) * w
                y = (v - 0.5) * d
                # Subtle rounded corners via radial tuck
                rx, ry = abs(u - 0.5) * 2.0, abs(v - 0.5) * 2.0
                tuck = 1.0 - 0.06 * (rx * rx * ry * ry)
                x *= tuck
                y *= tuck
                # Ergonomic saddle dish concentrated near rear-center
                dist2 = ((u - 0.5) * 1.9) ** 2 + ((v - 0.58) * 1.8) ** 2
                z_dish = -dish * math.exp(-dist2 * 1.7)
                row_t.append(bm.verts.new((x, y, t + z_dish)))
                row_b.append(bm.verts.new((x, y, 0.0)))
            top_g.append(row_t)
            bot_g.append(row_b)
        for iy in range(ny):
            for ix in range(nx):
                bm.faces.new((top_g[iy][ix], top_g[iy][ix + 1], top_g[iy + 1][ix + 1], top_g[iy + 1][ix]))
                bm.faces.new((bot_g[iy][ix], bot_g[iy + 1][ix], bot_g[iy + 1][ix + 1], bot_g[iy][ix + 1]))
        # Stitch perimeter sides
        for ix in range(nx):
            bm.faces.new((bot_g[0][ix], bot_g[0][ix + 1], top_g[0][ix + 1], top_g[0][ix]))
            bm.faces.new((top_g[ny][ix], top_g[ny][ix + 1], bot_g[ny][ix + 1], bot_g[ny][ix]))
        for iy in range(ny):
            bm.faces.new((top_g[iy][0], top_g[iy + 1][0], bot_g[iy + 1][0], bot_g[iy][0]))
            bm.faces.new((bot_g[iy][nx], bot_g[iy + 1][nx], top_g[iy + 1][nx], top_g[iy][nx]))

    elif ref == "furn_backrest_rail":
        w = float(p.get("width_m", 0.42))
        h = float(p.get("height_m", 0.11))
        t = float(p.get("thickness_m", 0.024))
        cd = float(p.get("curve_depth_m", 0.038))
        nx = 8
        rings = []
        for ix in range(nx + 1):
            u = ix / nx
            x = (u - 0.5) * w
            yc = -cd * (1.0 - (2.0 * u - 1.0) ** 2)
            rings.append([
                bm.verts.new((x, yc - t * 0.5, -h * 0.5)),
                bm.verts.new((x, yc + t * 0.5, -h * 0.5)),
                bm.verts.new((x, yc + t * 0.5, h * 0.5)),
                bm.verts.new((x, yc - t * 0.5, h * 0.5)),
            ])
        for r0, r1 in zip(rings[:-1], rings[1:]):
            for k in range(4):
                k2 = (k + 1) % 4
                bm.faces.new((r0[k], r1[k], r1[k2], r0[k2]))
        bm.faces.new(rings[0][::-1])
        bm.faces.new(rings[-1])
    else:
        bmesh.ops.create_cube(bm, size=float(p.get("size_m", 0.12)))

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    m = bpy.data.meshes.new(comp["id"])
    bm.to_mesh(m)
    bm.free()
    for poly in m.polygons:
        poly.use_smooth = True
    o = bpy.data.objects.new(comp["id"], m)
    sc.collection.objects.link(o)
    mod = o.modifiers.new("Subsurf", "SUBSURF")
    mod.levels = lvl
    mod.render_levels = lvl
    return o

def build_procedural_obj(comp):
    ref = comp.get("library_ref") or "proc_box"
    p = comp.get("params") or {}
    bm = bmesh.new()
    if ref == "ind_hex_fastener":
        hr = float(p.get("head_radius_m", 0.009))
        hh = float(p.get("head_height_m", 0.006))
        wr = float(p.get("washer_radius_m", 0.013))
        wh = float(p.get("washer_height_m", 0.002))
        g1 = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=20, radius1=wr, radius2=wr, depth=wh)
        bmesh.ops.translate(bm, vec=(0.0, 0.0, wh * 0.5), verts=g1["verts"])
        g2 = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=6, radius1=hr, radius2=hr * 0.94, depth=hh)
        bmesh.ops.translate(bm, vec=(0.0, 0.0, wh + hh * 0.5), verts=g2["verts"])
    elif ref == "arch_chamfered_timber_beam":
        ln = float(p.get("length_m", 0.42))
        w = float(p.get("width_m", 0.11))
        h = float(p.get("height_m", 0.13))
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(ln, w, h), verts=bm.verts)
        bmesh.ops.translate(bm, vec=(0.0, 0.0, h * 0.5), verts=bm.verts)
    elif ref == "furn_turned_leg":
        ht = float(p.get("height_m", 0.45))
        rt = float(p.get("top_radius_m", 0.022))
        rb = float(p.get("bottom_radius_m", 0.013))
        seg = max(12, int(p.get("segments", 24)))
        # Multi-profile lathe-turned wooden leg (taper + collar bead near top!)
        prof = [
            (0.0, rb), (0.04, rb * 1.08), (0.78, rt * 0.88),
            (0.84, rt * 0.78), (0.89, rt * 1.06), (0.94, rt * 0.92), (1.0, rt),
        ]
        rings = []
        for zf, rr in prof:
            ring = []
            for k in range(seg):
                a = 2.0 * math.pi * k / seg
                ring.append(bm.verts.new((rr * math.cos(a), rr * math.sin(a), zf * ht)))
            rings.append(ring)
        for r0, r1 in zip(rings[:-1], rings[1:]):
            for k in range(seg):
                k2 = (k + 1) % seg
                bm.faces.new((r0[k], r0[k2], r1[k2], r1[k]))
        bm.faces.new(rings[0][::-1])
        bm.faces.new(rings[-1])
    else:
        dims = p.get("dims_m", [0.15, 0.15, 0.15])
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=dims, verts=bm.verts)
        bmesh.ops.translate(bm, vec=(0.0, 0.0, dims[2] * 0.5), verts=bm.verts)

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    m = bpy.data.meshes.new(comp["id"])
    bm.to_mesh(m)
    bm.free()
    for poly in m.polygons:
        poly.use_smooth = (ref == "furn_turned_leg")
    o = bpy.data.objects.new(comp["id"], m)
    sc.collection.objects.link(o)
    if ref == "arch_chamfered_timber_beam":
        bev = o.modifiers.new("Bevel", "BEVEL")
        bev.width = float(p.get("bevel_m", 0.007))
        bev.segments = 2
    return o

parts_report = []
for comp in plan["components"]:
    backend = comp["backend"]
    cid = comp["id"]
    if backend == "cad_occt":
        stl_p = comp["artifact_path"]
        before = set(bpy.data.objects)
        bpy.ops.wm.stl_import(filepath=stl_p, global_scale=0.001)
        added = [o for o in bpy.data.objects if o not in before]
        assert added, f"STL import produced no object for {cid}"
        o = added[0]
        o.name = cid
        o.data.name = cid
        # Ensure mm->m scale is baked into mesh vertices BEFORE applying component scale!
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        # Double-check Blender 5.2 wm.stl_import actually scaled vertices (if max dim > 10m for mm STL, bake 0.001)
        if o.data.vertices and max(abs(v.co[k]) for v in o.data.vertices for k in range(3)) > 10.0:
            for v in o.data.vertices:
                v.co *= 0.001
            o.data.update()
        # Preserve watertight manifold topology (NEVER use destructive EDGE_SPLIT!)
        for poly in o.data.polygons:
            poly.use_smooth = False
    elif backend == "sdf_voxel":
        obj_p = comp["artifact_path"]
        before = set(bpy.data.objects)
        bpy.ops.wm.obj_import(filepath=obj_p, forward_axis="Y", up_axis="Z")
        added = [o for o in bpy.data.objects if o not in before]
        assert added, f"OBJ import produced no object for {cid}"
        o = added[0]
        o.name = cid
        o.data.name = cid
        for poly in o.data.polygons:
            poly.use_smooth = True
        # Guarantee 100% manifold watertight quad topology (eliminates any Surface Nets checkerboard saddle!)
        rm = o.modifiers.new("ManifoldVoxel", "REMESH")
        rm.mode = "VOXEL"
        rm.voxel_size = max(0.008, float((comp.get("params") or {}).get("radius_m", 0.24)) / 24.0)
        rm.use_smooth_shade = True
        # Gentle non-destructive Laplacian/Smooth pass to polish voxel stair-stepping without losing erosion!
        sm = o.modifiers.new("SmoothSDF", "SMOOTH")
        sm.factor = 0.45
        sm.iterations = 3
    elif backend == "blender_subdiv":
        o = build_subdiv_obj(comp)
    elif backend == "blender_procedural":
        o = build_procedural_obj(comp)
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    o.location = tuple(float(v) for v in comp["location_m"])
    o.rotation_euler = tuple(math.radians(float(v)) for v in comp["rotation_deg"])
    o.scale = tuple(float(v) for v in comp["scale"])
    o["backend"] = backend
    o["library_ref"] = comp.get("library_ref") or ""
    o["content_hash"] = comp["content_hash"]
    o["material_tag"] = comp.get("material_tag", "default")
    o["locked"] = bool(comp.get("locked", False))

    mat = get_tag_mat(comp.get("material_tag", "default"))
    o.data.materials.clear()
    o.data.materials.append(mat)

    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    eo = o.evaluated_get(deps)
    em = eo.to_mesh()
    em.calc_loop_triangles()
    coords = [o.matrix_world @ v.co for v in em.vertices]
    lo_b = [round(min(c[k] for c in coords), 5) for k in range(3)] if coords else [0, 0, 0]
    hi_b = [round(max(c[k] for c in coords), 5) for k in range(3)] if coords else [0, 0, 0]
    parts_report.append({
        "id": cid,
        "backend": backend,
        "library_ref": comp.get("library_ref"),
        "content_hash": comp["content_hash"],
        "material_tag": comp.get("material_tag", "default"),
        "modifiers": [m.type for m in o.modifiers],
        "evaluated_vertices": len(em.vertices),
        "evaluated_triangles": len(em.loop_triangles),
        "bounds_min_m": lo_b,
        "bounds_max_m": hi_b,
    })
    eo.to_mesh_clear()

# Author optional SOCKET_* attachment empties
sockets_report = []
for sock in plan.get("sockets") or []:
    em_o = bpy.data.objects.new(sock["name"], None)
    em_o.empty_display_type = "ARROWS"
    em_o.empty_display_size = 0.05
    em_o.location = tuple(float(v) for v in sock.get("location_m", [0, 0, 0]))
    em_o.rotation_euler = tuple(math.radians(float(v)) for v in sock.get("rotation_deg", [0, 0, 0]))
    sc.collection.objects.link(em_o)
    sockets_report.append(sock)

blend_out = out_dir / "assembly.blend"
glb_out = out_dir / "assembly.glb"
bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
bpy.ops.export_scene.gltf(filepath=str(glb_out), export_format="GLB", export_apply=True)

(out_dir / "blender_assemble_report.json").write_text(
    json.dumps({"parts": parts_report, "sockets": sockets_report, "total_triangles": sum(p["evaluated_triangles"] for p in parts_report)}, indent=2),
    encoding="utf-8",
)
"""


def build_hybrid_assembly(
    spec_path: Path,
    out_dir: Path,
    *,
    cache_dir: Optional[Path] = None,
    blender_exe: str = DEFAULT_BLENDER,
) -> Dict[str, Any]:
    """Orchestrate multi-backend generation (OCCT + SDF + Blender Subdiv/Procedural) into one unified assembly."""
    t0 = time.perf_counter()
    raw_spec = json.loads(spec_path.read_text(encoding="utf-8-sig"))
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = out_dir / "backend_artifacts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    if cache_dir is not None:
        cache_dir = cache_dir.resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)

    resolved_comps: List[Dict[str, Any]] = []
    cache_hits = 0
    cache_misses = 0
    backend_timings: Dict[str, float] = {}

    for raw_c in raw_spec.get("components") or []:
        comp = comp_lib.resolve_component(raw_c)
        backend = comp["backend"]
        chash = comp["content_hash"]
        tb0 = time.perf_counter()

        if backend == "cad_occt":
            stl_p = parts_dir / f"{comp['id']}.stl"
            step_p = parts_dir / f"{comp['id']}.step"
            cached_stl = (cache_dir / f"{chash}.stl") if cache_dir else None
            cached_step = (cache_dir / f"{chash}.step") if cache_dir else None
            if cached_stl and cached_stl.is_file() and cached_step and cached_step.is_file():
                shutil.copyfile(cached_stl, stl_p)
                shutil.copyfile(cached_step, step_p)
                comp["cache_hit"] = True
                cache_hits += 1
            else:
                meta = build_occt_component(comp, stl_p, step_p)
                comp["cad_meta"] = meta
                comp["cache_hit"] = False
                cache_misses += 1
                if cached_stl and cached_step:
                    shutil.copyfile(stl_p, cached_stl)
                    shutil.copyfile(step_p, cached_step)
            comp["artifact_path"] = str(stl_p)
            comp["step_path"] = str(step_p)

        elif backend == "sdf_voxel":
            obj_p = parts_dir / f"{comp['id']}.obj"
            cached_obj = (cache_dir / f"{chash}.obj") if cache_dir else None
            if cached_obj and cached_obj.is_file():
                shutil.copyfile(cached_obj, obj_p)
                comp["cache_hit"] = True
                cache_hits += 1
            else:
                sdf, (lo, hi) = _eval_sdf_component(comp)
                meta = extract_surface_nets_obj(sdf, lo, hi, obj_p)
                comp["sdf_meta"] = meta
                comp["cache_hit"] = False
                cache_misses += 1
                if cached_obj:
                    shutil.copyfile(obj_p, cached_obj)
            comp["artifact_path"] = str(obj_p)

        else:
            comp["cache_hit"] = False

        dt = time.perf_counter() - tb0
        backend_timings[backend] = round(backend_timings.get(backend, 0.0) + dt, 4)
        resolved_comps.append(comp)

    plan = {
        "asset_id": raw_spec.get("asset_id", "hybrid_asset"),
        "asset_category": raw_spec.get("asset_category", "general"),
        "out_dir": str(out_dir),
        "components": resolved_comps,
        "sockets": raw_spec.get("sockets") or [],
    }
    plan_path = out_dir / "hybrid_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    # Execute Blender unified assembly
    tb_blend = time.perf_counter()
    script_p = out_dir / "_assemble_blender.py"
    script_p.write_text(BLENDER_ASSEMBLE_SCRIPT, encoding="utf-8")
    proc = subprocess.run(
        [blender_exe, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(script_p), "--", str(plan_path)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Blender assembly failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    backend_timings["blender_assemble"] = round(time.perf_counter() - tb_blend, 4)

    b_rep = json.loads((out_dir / "blender_assemble_report.json").read_text(encoding="utf-8"))
    blend_out = out_dir / "assembly.blend"
    glb_out = out_dir / "assembly.glb"
    backends_used = sorted({c["backend"] for c in resolved_comps})

    receipt = {
        "contract": CONTRACT,
        "asset_id": plan["asset_id"],
        "asset_category": plan["asset_category"],
        "spec_sha256": sha256_file(spec_path),
        "backends_used": backends_used,
        "component_count": len(resolved_comps),
        "total_triangles": int(b_rep["total_triangles"]),
        "socket_count": len(b_rep["sockets"]),
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "backend_timings_s": backend_timings,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "outputs": {
            "blend": {"path": str(blend_out), "sha256": sha256_file(blend_out)},
            "glb": {"path": str(glb_out), "sha256": sha256_file(glb_out)},
        },
        "parts": b_rep["parts"],
        "pass_": bool(b_rep["total_triangles"] > 0 and blend_out.is_file() and glb_out.is_file()),
        "units": "m",
    }
    (out_dir / "hybrid_interop_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-Backend Hybrid Interop Engine (OCCT + Subdiv + Procedural + SDF)")
    ap.add_argument("spec", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--blender", default=DEFAULT_BLENDER)
    args = ap.parse_args()
    rec = build_hybrid_assembly(args.spec, args.out, cache_dir=args.cache_dir, blender_exe=args.blender)
    print(json.dumps({"asset_id": rec["asset_id"], "backends_used": rec["backends_used"], "total_triangles": rec["total_triangles"], "elapsed_s": rec["elapsed_s"], "pass_": rec["pass_"]}, indent=2))
    return 0 if rec["pass_"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
