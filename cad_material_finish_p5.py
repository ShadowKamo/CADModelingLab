"""Pass 5 (Stages 4 & 5) High-Density 4K Hero PBR Material & Restrained Light-Wear Finish Engine.
Preserves cad_material_finish.py 100% intact for Pass 4 & all existing lab regression tests.

Key Stage 4 (4K Material & Texture Upgrade) Advances:
1. True Reoriented Normal Mapping (RNM) fusion of Stage 3 4K Cycles High-to-Low Rounded-Edge Normals
   (--cycles-hl-dir) with high-frequency 4K micro-surface, diamond knurling, and engraved stamping normals!
2. True 4K Full-Assembly Context Raytraced Cycles AO (cycles_ao.png) replacing coarse 256px CPU lattice AO!
3. Sub-assembly multi-zone finish on unified SM_VZ58_TopCover_Assembly:
   - Stamped triangular cover shell + raked rear plate + rear lug -> Czech slate-blue-gray baked enamel
   - Captured lower steel guide rod + dual parallel helical springs -> dark oiled blued spring steel!
4. 5-layer fibrous directional wood-grain phenolic ("beaver barf") calibrated directly to Series-06 & Series-18:
   deep espresso-walnut/mahogany resin pools + interlocking elongated chestnut/caramel wood shavings with crisp
   sub-millimeter wood-vessel grain striations + restrained golden slivers (zero bright-orange granola look!).
5. Sub-millimeter ceramic-enamel micro-stipple + whisper-fine underlying horizontal CNC cutter sheen on
   painted Czech military steel, plus authentic forged / CNC billet anodized aluminum finish for Stage 6 rail adapter!
6. Crisp 4K vector markings + Czech armored shield proof stamp + fine diamond knurling on pins/thumbwheels.

Key Stage 5 (--wear-mode light_wear) Advances:
- Clean separation between Stage 4 (--wear-mode clean) and Stage 5 (--wear-mode light_wear):
  - Thin semi-circular selector lever scratch arc on right receiver wall (-Y)
  - Restrained burnished edge sheen / subtle bare-metal rub ONLY on genuinely high-touch ridges & edges
  - Subtle finger/palm oil gloss polish on pistol grip swell, lower handguard grip flanks, stock cheek weld
  - Sparse hairline micro handling scuffs + whisper-faint carbon/oil patina strictly around gas vent & bolt face
  - Strictly NO heavy chipping, NO grime wreck, NO uniform wireframe-like bevel outlining!
"""
import argparse
import json
import hashlib
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from cad_material_finish import (
    sha,
    hash3,
    noise3,
    STROKE_GLYPHS,
    render_stroke_text_mask,
    render_sight_leaf_mask,
    sample_mask_bilinear,
    loadrgb,
    savepng,
)


def worley_fibrous_chips_3d(P, rot_mat, scale_xyz, seed, warp_amp=0.58):
    """High-density 4K anisotropic 3D Worley wood-shaving generator with crisp per-chip wood-vessel grain."""
    Pr = (P @ rot_mat.T) / np.array(scale_xyz, dtype=np.float32)[None, :]
    warp_x = noise3(P, 11.0, seed + 19) - 0.5
    warp_y = noise3(P, 8.2, seed + 37) - 0.5
    Pr[:, 0] += warp_x * warp_amp
    Pr[:, 1] += warp_y * warp_amp

    base = np.floor(Pr - 0.5).astype(np.int64)
    n = len(P)
    f1 = np.full(n, 1e9, dtype=np.float32)
    f2 = np.full(n, 1e9, dtype=np.float32)
    best_x = np.zeros(n, dtype=np.int64)
    best_y = np.zeros(n, dtype=np.int64)
    best_z = np.zeros(n, dtype=np.int64)
    best_dx = np.zeros(n, dtype=np.float32)
    best_dy = np.zeros(n, dtype=np.float32)

    for ox in (0, 1):
        cx = base[:, 0] + ox
        for oy in (0, 1):
            cy = base[:, 1] + oy
            for oz in (0, 1):
                cz = base[:, 2] + oz
                jx = 0.14 + 0.72 * hash3(cx, cy, cz, seed + 101)
                jy = 0.14 + 0.72 * hash3(cx, cy, cz, seed + 211)
                jz = 0.14 + 0.72 * hash3(cx, cy, cz, seed + 307)
                dx = (cx.astype(np.float32) + jx) - Pr[:, 0]
                dy = (cy.astype(np.float32) + jy) - Pr[:, 1]
                dz = (cz.astype(np.float32) + jz) - Pr[:, 2]
                dist = dx * dx + dy * dy + dz * dz
                closer = dist < f1
                second = (~closer) & (dist < f2)
                f2 = np.where(closer, f1, np.where(second, dist, f2))
                f1 = np.where(closer, dist, f1)
                best_x = np.where(closer, cx, best_x)
                best_y = np.where(closer, cy, best_y)
                best_z = np.where(closer, cz, best_z)
                best_dx = np.where(closer, dx, best_dx)
                best_dy = np.where(closer, dy, best_dy)

    edge_gap = np.sqrt(np.maximum(f2, 0.0)) - np.sqrt(np.maximum(f1, 0.0))
    flake_mask = np.clip((edge_gap - 0.045) / 0.10, 0.0, 1.0)
    tone = hash3(best_x, best_y, best_z, seed + 419)
    vis = hash3(best_x, best_y, best_z, seed + 521)
    # Multi-frequency wood-vessel striations running lengthwise along each wood shaving (resolves crisply at 4K!)
    ang_chip = (hash3(best_x, best_y, best_z, seed + 617) - 0.5) * 0.65
    g_coord = (best_dy * np.cos(ang_chip) - best_dx * np.sin(ang_chip)) * 18.0 + tone * 31.0
    g_along = (best_dx * np.cos(ang_chip) + best_dy * np.sin(ang_chip)) * 2.5
    fiber = (
        0.55 * (0.5 + 0.5 * np.sin(g_coord + 0.8 * np.sin(g_along * 2.2)))
        + 0.30 * (0.5 + 0.5 * np.sin(g_coord * 2.3 + tone * 14.0))
        + 0.15 * (0.5 + 0.5 * np.sin(g_coord * 4.7 + 1.5))
    )
    return flake_mask, tone, vis, fiber


def render_czech_shield_mask(size_px: int = 256):
    """Crisp stamped Czech heraldic proof shield emblem matching Series-14/15 left receiver wall."""
    im = Image.new("L", (size_px, size_px), 0)
    d = ImageDraw.Draw(im)
    s = size_px
    # Outer shield contour
    outer = [
        (s * 0.16, s * 0.10),
        (s * 0.84, s * 0.10),
        (s * 0.84, s * 0.58),
        (s * 0.72, s * 0.78),
        (s * 0.50, s * 0.92),
        (s * 0.28, s * 0.78),
        (s * 0.16, s * 0.58),
        (s * 0.16, s * 0.10),
    ]
    d.line(outer, fill=240, width=7, joint="curve")
    # Inner heraldic shield border + crossed swords / stylized crest emblem
    inner = [
        (s * 0.24, s * 0.18),
        (s * 0.76, s * 0.18),
        (s * 0.76, s * 0.55),
        (s * 0.66, s * 0.72),
        (s * 0.50, s * 0.83),
        (s * 0.34, s * 0.72),
        (s * 0.24, s * 0.55),
        (s * 0.24, s * 0.18),
    ]
    d.line(inner, fill=190, width=4, joint="curve")
    # Stylized crown & crossed Czech military proof mark inside shield
    d.line([(s * 0.34, s * 0.34), (s * 0.66, s * 0.66)], fill=235, width=6)
    d.line([(s * 0.66, s * 0.34), (s * 0.34, s * 0.66)], fill=235, width=6)
    d.line([(s * 0.36, s * 0.27), (s * 0.50, s * 0.22), (s * 0.64, s * 0.27)], fill=220, width=5)
    d.ellipse([s * 0.44, s * 0.44, s * 0.56, s * 0.56], outline=230, width=4)
    im = im.filter(ImageFilter.GaussianBlur(radius=1.0))
    return np.asarray(im, dtype=np.float32) / 255.0


def apply_world_markings_p5(part_name, P, N_vec, linear_part, orm_part, height_part, markings_list):
    """Apply ultra-crisp 4K world-space stamped engravings, proof crest, and paint-filled sight scale."""
    applied = 0
    face_axes = {
        "-Y": np.array([0.0, -1.0, 0.0], dtype=np.float32),
        "+Y": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "+Z": np.array([0.0, 0.0, 1.0], dtype=np.float32),
    }
    for mk in markings_list:
        if mk.get("part") != part_name:
            continue
        fdir = face_axes[mk["face"]]
        ndot = (N_vec * fdir[None, :]).sum(axis=1)
        fmask = ndot >= float(mk.get("normal_dot_min", 0.72))
        if not fmask.any():
            continue
        Pm = P[fmask]
        if mk["kind"] == "engraved_text":
            cx, cy, cz = mk["center_mm"]
            sw, sh = mk["size_mm"]
            if mk["face"] == "-Y":
                u = (Pm[:, 0] - (cx - sw * 0.5)) / sw
            else:
                u = ((cx + sw * 0.5) - Pm[:, 0]) / sw
            v = ((cz + sh * 0.5) - Pm[:, 2]) / sh
            w_px = max(256, int(96 * len(mk["text"])))
            gmask = render_stroke_text_mask(mk["text"], width_px=w_px, height_px=192, stroke_w=13)
            # Restrict stamp strictly to the target outer wall plane (prevents bleeding onto interior receiver trough walls)
            y_tol = float(mk.get("y_tol_mm", 3.5))
            alpha = sample_mask_bilinear(gmask, u, v) * (np.abs(Pm[:, 1] - cy) <= y_tol).astype(np.float32)
        elif mk["kind"] == "czech_proof_shield":
            cx, cy, cz = mk["center_mm"]
            sw, sh = mk["size_mm"]
            u = ((cx + sw * 0.5) - Pm[:, 0]) / sw
            v = ((cz + sh * 0.5) - Pm[:, 2]) / sh
            gmask = render_czech_shield_mask(256)
            y_tol = float(mk.get("y_tol_mm", 3.5))
            alpha = sample_mask_bilinear(gmask, u, v) * (np.abs(Pm[:, 1] - cy) <= y_tol).astype(np.float32)
        elif mk["kind"] == "sight_leaf_scale":
            x0, x1 = mk["x_range_mm"]
            yh = float(mk["y_half_mm"])
            zmin = float(mk["z_min_mm"])
            u = (Pm[:, 0] - x0) / max(1e-3, (x1 - x0))
            v = (yh - Pm[:, 1]) / (2.0 * yh)
            gmask = render_sight_leaf_mask(768, 384)
            alpha = sample_mask_bilinear(gmask, u, v) * (Pm[:, 2] >= zmin).astype(np.float32)
        else:
            continue

        hit = alpha > 0.02
        if not hit.any():
            continue
        applied += int(hit.sum())
        idx_all = np.nonzero(fmask)[0][hit]
        a_hit = alpha[hit]
        depth = float(mk.get("depth", 0.075))
        height_part[idx_all] -= depth * a_hit
        fill = mk.get("fill_rgb")
        if fill is not None:
            fill_lin = np.array([((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92 for c in fill], dtype=np.float32)
            linear_part[idx_all] = linear_part[idx_all] * (1.0 - a_hit[:, None] * 0.94) + fill_lin[None, :] * (a_hit[:, None] * 0.94)
            orm_part[idx_all, 1] = orm_part[idx_all, 1] * (1.0 - a_hit * 0.72) + 0.56 * (a_hit * 0.72)
            orm_part[idx_all, 2] = orm_part[idx_all, 2] * (1.0 - a_hit * 0.94)
        else:
            linear_part[idx_all] *= (1.0 - 0.42 * a_hit[:, None])
            orm_part[idx_all, 1] = np.clip(orm_part[idx_all, 1] + 0.14 * a_hit, 0.12, 0.85)
    return applied


def rnm_blend_normals(base_n_01, detail_n_01):
    """True Reoriented Normal Mapping (RNM) combining Cycles high-to-low base normal + 4K detail normal!"""
    t = base_n_01 * 2.0 - 1.0
    u = detail_n_01 * 2.0 - 1.0
    t[:, :, 2] += 1.0
    u[:, :, 0] = -u[:, :, 0]
    u[:, :, 1] = -u[:, :, 1]
    dot_tu = (t * u).sum(axis=2, keepdims=True)
    tz = np.maximum(t[:, :, 2:3], 1e-5)
    r = t * (dot_tu / tz) - u
    inv = 1.0 / np.sqrt(np.maximum((r * r).sum(axis=2, keepdims=True), 1e-12))
    r = r * inv
    return np.clip(r * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)


def synthesize_detail_normals_from_height(height, owner, strength_map):
    """Pure tangent-space micro-detail normal map from 4K height (scaled consistently for 4K texel density)."""
    h_l = np.roll(height, 1, axis=1)
    h_r = np.roll(height, -1, axis=1)
    h_d = np.roll(height, 1, axis=0)
    h_u = np.roll(height, -1, axis=0)
    o_l = np.roll(owner, 1, axis=1)
    o_r = np.roll(owner, -1, axis=1)
    o_d = np.roll(owner, 1, axis=0)
    o_u = np.roll(owner, -1, axis=0)
    h_l = np.where(o_l == owner, h_l, height)
    h_r = np.where(o_r == owner, h_r, height)
    h_d = np.where(o_d == owner, h_d, height)
    h_u = np.where(o_u == owner, h_u, height)
    h_l[:, 0] = height[:, 0]
    h_r[:, -1] = height[:, -1]
    h_d[0, :] = height[0, :]
    h_u[-1, :] = height[-1, :]

    gx = (h_r - h_l) * 0.5 * strength_map
    gy = (h_u - h_d) * 0.5 * strength_map
    nx = -gx
    ny = -gy
    nz = np.ones_like(nx)
    inv = 1.0 / np.sqrt(np.maximum(nx * nx + ny * ny + nz * nz, 1e-12))
    out_n = np.stack([nx * inv, ny * inv, nz * inv], axis=-1) * 0.5 + 0.5
    return np.clip(out_n, 0.0, 1.0).astype(np.float32)


def finish_p5(base, fields, out, tags, markings_path=None, cycles_hl_dir=None, wear_mode="light_wear"):
    g = json.loads((fields / "result.json").read_text(encoding="utf-8-sig"))
    b = json.loads((base / "result.json").read_text(encoding="utf-8-sig"))
    f = np.load(fields / "fields.npz")
    assert g["pass_"] and b["pass_"]
    ao_cpu, convex, concave, position, normal_geo, owner = [f[k] for k in ("ao", "convex", "concave", "position", "normal", "owner")]
    N = g["resolution"]
    assert ao_cpu.shape == (N, N) and position.shape == (N, N, 3)
    names = [p["name"] for p in g["parts"]]
    assert set(names) == set(tags) == set(b["per_part_pixels"])

    # Load Stage 3 Cycles OPTIX 4K High-to-Low Rounded-Edge Normal + Full-Assembly Context AO if provided!
    use_cycles_hl = False
    ao = ao_cpu.copy()
    hl_normal = loadrgb(base / "normal.png")
    if cycles_hl_dir is not None and (cycles_hl_dir / "cycles_hl_normal.png").is_file() and (cycles_hl_dir / "cycles_ao.png").is_file():
        hl_n_img = Image.open(cycles_hl_dir / "cycles_hl_normal.png").convert("RGB")
        ao_c_img = Image.open(cycles_hl_dir / "cycles_ao.png").convert("L")
        if hl_n_img.size != (N, N):
            hl_n_img = hl_n_img.resize((N, N), Image.BILINEAR)
        if ao_c_img.size != (N, N):
            ao_c_img = ao_c_img.resize((N, N), Image.BILINEAR)
        hl_normal = np.flip(np.asarray(hl_n_img, dtype=np.float32) / 255.0, 0).copy()
        ao_cycles = np.flip(np.asarray(ao_c_img, dtype=np.float32) / 255.0, 0).copy()
        # Combine full-assembly Cycles context AO with mild floor so crevices stay rich without crushing to pure black
        ao = np.clip(0.88 * ao_cycles + 0.12 * ao_cpu, 0.14, 1.0).astype(np.float32)
        use_cycles_hl = True

    markings_list = []
    if markings_path is not None:
        markings_list = json.loads(Path(markings_path).read_text(encoding="utf-8-sig")).get("markings", [])

    rgb = loadrgb(base / "basecolor.png")
    orm = loadrgb(base / "orm.png")
    height = np.full((N, N), 0.5, np.float32)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).astype(np.float32)
    wear = np.zeros((N, N), np.float32)
    micro = np.zeros((N, N), np.float32)
    bump_strength = np.full((N, N), 3.0, np.float32)
    # Resolution scale factor so 4K gradient magnitudes remain crisp and physically proportional!
    res_bump_scale = float(N) / 2048.0

    rows = []
    axes = {p["name"]: p["dominant_axis"] for p in g["parts"]}
    is_wear_pass = (wear_mode == "light_wear")

    # 5 diverse 3D orientation matrices for interlocking fibrous wood shavings
    R0 = np.array([[0.94, 0.28, -0.19], [-0.24, 0.94, 0.24], [0.25, -0.18, 0.95]], dtype=np.float32)
    R1 = np.array([[0.76, -0.58, 0.29], [0.52, 0.81, 0.27], [-0.39, -0.05, 0.92]], dtype=np.float32)
    R2 = np.array([[0.58, 0.42, 0.70], [-0.66, 0.75, 0.07], [-0.48, -0.51, 0.71]], dtype=np.float32)
    R3 = np.array([[0.82, 0.51, 0.25], [-0.48, 0.86, -0.16], [-0.30, 0.01, 0.95]], dtype=np.float32)
    R4 = np.array([[0.42, -0.78, 0.46], [0.85, 0.50, 0.14], [-0.31, 0.36, 0.88]], dtype=np.float32)

    total_marking_pixels = 0

    for i, name in enumerate(names, 1):
        mask = owner == i
        tag = tags[name]
        P = position[mask] * 1000.0  # mm in world space
        N_part = normal_geo[mask]
        axis = int(axes[name])

        # Multi-frequency 4K isotropic world-space noise pyramid (from 0.14 mm micro-stipple up to 34 mm patina!)
        n_ultra = noise3(P, 0.14, 11 + i)
        n_fine = noise3(P, 0.36, 17 + i)
        n_med = noise3(P, 1.35, 41 + i)
        n_macro = noise3(P, 8.5, 73 + i)
        n_patina = noise3(P, 30.0, 109 + i)

        # Sparse hairline directional handling micro-scuffs (ONLY activated subtly in Stage 5 light_wear!)
        Ps = P.copy()
        Ps[:, axis] *= 0.09
        scuff_raw = np.clip((noise3(Ps, 0.32, 223 + i) - 0.86) * 7.2, 0.0, 1.0)
        scuff_gate = np.clip((noise3(P, 16.0, 293 + i) - 0.56) * 3.0, 0.0, 1.0)
        scratches = scuff_raw * scuff_gate if is_wear_pass else (scuff_raw * scuff_gate * 0.12)

        lin_p = linear[mask].copy()
        orm_p = orm[mask].copy()
        h_p = np.full(len(P), 0.5, dtype=np.float32)
        bs_p = np.full(len(P), 3.0 * res_bump_scale, dtype=np.float32)

        # Detect sub-assembly dark oiled spring steel inside unified SM_VZ58_TopCover_Assembly!
        is_spring_rod_zone = np.zeros(len(P), dtype=bool)
        if name == "SM_VZ58_TopCover_Assembly":
            # Forward protruding springs/rod (X > 125.2 mm) + lower captured guide rod/spring beneath skirt
            # + internal upper recoil spring coils inside cavity -> authentic oiled dark blued spring steel!
            z_front = P[:, 0] > 125.2
            z_lower_rod = (P[:, 2] < 15.05) & (np.abs(P[:, 1]) < 6.2) & (P[:, 0] > 14.0)
            z_upper_coil = (P[:, 0] > 18.0) & (np.abs(P[:, 1]) < 5.0) & (P[:, 2] > 20.5) & (P[:, 2] < 30.2)
            is_spring_rod_zone = z_front | z_lower_rod | z_upper_coil

        if tag == "painted_metal":
            # Stage 4: Authentic Czech military cool charcoal slate-blue-gray baked enamel / Cerakote
            # Tight sub-mm ceramic bead stipple + faint underlying horizontal CNC mill striations (Series-04/15!)
            stipple = 0.52 * (n_ultra - 0.5) + 0.34 * (n_fine - 0.5) + 0.14 * (n_med - 0.5)
            # Whisper-fine horizontal CNC/milling cutter-pass sheen along X (visible on flat receiver walls in Series-04/15!)
            P_mill = np.column_stack((P[:, 0] * 0.08, P[:, 1] * 2.4, P[:, 2] * 3.6))
            mill_pass = noise3(P_mill, 0.42, 331 + i) - 0.5

            oil_var = n_patina - 0.5
            # Deep authentic slate-blue-gray enamel calibrated to Series-04/14/15 & sa_vz_58_a
            enamel_base = np.array([0.032, 0.041, 0.052], dtype=np.float32)
            if name == "SM_VZ58_Carrier_Visual":
                # Bolt carrier has slightly darker, slicker oiled blue-slate finish matching IMG_3768__27912.webp!
                enamel_base = np.array([0.024, 0.032, 0.042], dtype=np.float32)
            elif name == "SM_VZ58_Mag_30rd_Ext":
                enamel_base = np.array([0.029, 0.037, 0.046], dtype=np.float32)

            lin_p = enamel_base[None, :] * (
                1.0
                + 0.040 * stipple[:, None]
                + 0.032 * mill_pass[:, None]
                - 0.075 * oil_var[:, None]
                + 0.045 * (n_macro[:, None] - 0.5)
            )
            h_p = 0.5 + 0.026 * stipple + 0.011 * mill_pass - 0.014 * scratches
            base_r = 0.34 if name == "SM_VZ58_Carrier_Visual" else 0.38
            orm_p[:, 1] = np.clip(base_r + 0.065 * (n_macro - 0.5) - 0.085 * oil_var + 0.035 * stipple + 0.020 * mill_pass - 0.06 * scratches, 0.21, 0.54)
            orm_p[:, 2] = 0.48 if name == "SM_VZ58_Carrier_Visual" else 0.36
            bs_p[:] = 3.6 * res_bump_scale
            micro[mask] = stipple

            # Sub-zone override for captured steel guide rod + dual helical springs inside SM_VZ58_TopCover_Assembly!
            if is_spring_rod_zone.any():
                sm = is_spring_rod_zone
                rod_base = np.array([0.042, 0.045, 0.050], dtype=np.float32)
                # Slightly brighter burnished bare steel along the straight guide rod shaft vs darker blued coils
                is_straight_rod = sm & (P[:, 0] <= 132.0) & (P[:, 2] < 14.8) & (P[:, 2] > 10.4) & (np.abs(P[:, 1]) < 2.2)
                lin_p[sm] = rod_base[None, :] * (0.90 + 0.18 * (n_macro[sm, None] - 0.5))
                if is_straight_rod.any():
                    lin_p[is_straight_rod] = np.array([0.115, 0.118, 0.124], dtype=np.float32)[None, :] * (0.92 + 0.14 * (n_fine[is_straight_rod, None] - 0.5))
                orm_p[sm, 1] = np.clip(0.28 + 0.08 * (n_macro[sm] - 0.5), 0.18, 0.42)
                orm_p[sm, 2] = 0.88
                h_p[sm] = 0.5 + 0.018 * (n_fine[sm] - 0.5)

        elif tag == "machined_metal":
            is_bare_internal = ("GasPiston" in name)
            is_cnc_rail = ("RailAdapter" in name)
            is_forged = any(k in name for k in ("GasBlock", "FrontSight", "RearSight", "SlingSwivel", "Buttplate"))
            pebble = 0.50 * (n_ultra - 0.5) + 0.35 * (n_fine - 0.5) + 0.15 * (n_med - 0.5)

            if is_cnc_rail:
                # Stage 6 CNC-machined Type III Matte-Black Hard-Coat Anodized 7075 Billet Aluminum (newref_03!)
                # Crisp horizontal CNC mill pass grain along X + subtle anodized satin micro-sheen!
                P_cnc = np.column_stack((P[:, 0] * 0.06, P[:, 1] * 3.8, P[:, 2] * 4.5))
                cnc_grain = noise3(P_cnc, 0.36, 409 + i) - 0.5
                anod_base = np.array([0.018, 0.019, 0.021], dtype=np.float32)
                lin_p = anod_base[None, :] * (1.0 + 0.10 * cnc_grain[:, None] + 0.06 * (n_macro[:, None] - 0.5) - 0.06 * (n_patina[:, None] - 0.5))
                orm_p[:, 1] = np.clip(0.32 + 0.07 * (n_macro - 0.5) - 0.06 * (n_patina - 0.5) + 0.035 * cnc_grain + 0.02 * pebble, 0.20, 0.46)
                orm_p[:, 2] = 0.72
                h_p = 0.5 + 0.018 * cnc_grain + 0.014 * pebble - 0.012 * scratches
                bs_p[:] = 4.0 * res_bump_scale
                micro[mask] = cnc_grain

                # Crisp 4K world-space DIAMOND KNURLING on the 3 cylindrical clamping thumbwheels of Rail Adapter (newref_03!)
                # 1. Center vertical tension thumbwheel around (X=58.0, Y=-17.6, Z=23.5..29.5)
                # 2. Rear horizontal thumbscrew around (X=17.5, Y=-18..-24, Z=15.0)
                # 3. Front horizontal thumbscrew around (X=89.0, Y=-18..-24, Z=14.2)
                d_center = np.hypot(P[:, 0] - 58.0, P[:, 1] + 17.8)
                m_kn_c = (d_center > 3.2) & (d_center < 5.6) & (P[:, 2] > 23.0) & (P[:, 2] < 29.8)
                if m_kn_c.any():
                    ang = np.arctan2(P[m_kn_c, 1] + 17.8, P[m_kn_c, 0] - 58.0)
                    kn = np.sin(ang * 24.0 + P[m_kn_c, 2] * 5.2) * np.sin(ang * 24.0 - P[m_kn_c, 2] * 5.2)
                    h_p[m_kn_c] += 0.062 * kn
                    orm_p[m_kn_c, 1] = np.clip(orm_p[m_kn_c, 1] + 0.10 * (0.5 - 0.5 * kn), 0.22, 0.58)
                    lin_p[m_kn_c] *= (0.86 + 0.28 * (0.5 + 0.5 * kn))[:, None]

                for kx, kz in ((17.5, 15.0), (89.0, 14.2)):
                    dr = np.hypot(P[:, 0] - kx, P[:, 2] - kz)
                    m_kn_h = (dr > 3.0) & (dr < 5.2) & (np.abs(P[:, 1]) > 17.6) & (np.abs(P[:, 1]) < 24.2)
                    if m_kn_h.any():
                        ang = np.arctan2(P[m_kn_h, 2] - kz, P[m_kn_h, 0] - kx)
                        kn = np.sin(ang * 22.0 + P[m_kn_h, 1] * 5.0) * np.sin(ang * 22.0 - P[m_kn_h, 1] * 5.0)
                        h_p[m_kn_h] += 0.060 * kn
                        orm_p[m_kn_h, 1] = np.clip(orm_p[m_kn_h, 1] + 0.10 * (0.5 - 0.5 * kn), 0.22, 0.58)
                        lin_p[m_kn_h] *= (0.86 + 0.28 * (0.5 + 0.5 * kn))[:, None]

            elif is_bare_internal:
                # Gleaming turned bare military steel (GasPiston matching sa58_field_stripped.jpg)
                turn = noise3(P * np.array([4.8, 0.12, 0.12], dtype=np.float32), 0.65, 191 + i) - 0.5
                lin_p = np.array([0.28, 0.29, 0.31], dtype=np.float32)[None, :] * (0.94 + 0.10 * (n_macro[:, None] - 0.5) + 0.04 * turn[:, None])
                orm_p[:, 1] = np.clip(0.22 + 0.07 * (n_macro - 0.5) + 0.04 * turn - 0.05 * scratches, 0.13, 0.38)
                orm_p[:, 2] = 0.92
                h_p = 0.5 + 0.022 * turn + 0.012 * pebble
                bs_p[:] = 3.2 * res_bump_scale
                micro[mask] = turn
            else:
                # Deep dark satin cold-blued forged / milled military steel (Series-04/09/12 & newref_03)
                turn_scale = np.array([4.4 if axis == 0 else 0.14, 4.4 if axis == 1 else 0.14, 4.4 if axis == 2 else 0.14], dtype=np.float32)
                turn = noise3(P * turn_scale, 0.68, 191 + i) - 0.5
                pattern = (0.76 * pebble + 0.24 * turn) if is_forged else (0.48 * pebble + 0.52 * turn)
                micro[mask] = pattern
                blue_cool = np.array([0.026, 0.030, 0.036], dtype=np.float32)
                blue_warm = np.array([0.032, 0.031, 0.032], dtype=np.float32)
                if name == "SM_VZ58_Bolt_Visual":
                    # Bolt body is slightly brighter oiled parkerized/machined steel contrasting inside trough
                    blue_cool = np.array([0.075, 0.080, 0.088], dtype=np.float32)
                    blue_warm = np.array([0.084, 0.082, 0.082], dtype=np.float32)
                tint = blue_cool[None, :] * n_patina[:, None] + blue_warm[None, :] * (1.0 - n_patina[:, None])
                lin_p = np.clip(tint * (0.92 + 0.13 * (n_macro[:, None] - 0.5) + 0.05 * pattern[:, None]), 0.014, 0.45)
                orm_p[:, 1] = np.clip(0.30 + 0.095 * (n_macro - 0.5) - 0.075 * (n_patina - 0.5) + 0.045 * pebble - 0.06 * scratches, 0.16, 0.48)
                orm_p[:, 2] = 0.86
                h_p = 0.5 + (0.034 if is_forged else 0.022) * pebble + 0.015 * turn - 0.015 * scratches
                bs_p[:] = (4.2 if is_forged else 3.5) * res_bump_scale

                # Crisp 4K diamond knurling on right-side upper handguard locking pin head (Series-06/09!)
                if name == "SM_VZ58_Handguard_Upper_Ferrule":
                    dr_pin = np.hypot(P[:, 0] - 288.5, P[:, 2] - 17.5)
                    m_kn = (dr_pin > 2.8) & (P[:, 1] < -15.8) & (P[:, 1] > -19.0)
                    if m_kn.any():
                        ang = np.arctan2(P[m_kn, 2] - 17.5, P[m_kn, 0] - 288.5)
                        kn = np.sin(ang * 20.0 + P[m_kn, 1] * 4.8) * np.sin(ang * 20.0 - P[m_kn, 1] * 4.8)
                        h_p[m_kn] += 0.055 * kn
                        orm_p[m_kn, 1] = np.clip(orm_p[m_kn, 1] + 0.10 * (0.5 - 0.5 * kn), 0.20, 0.56)

        elif tag == "phenolic_composite":
            # Stage 4 HIGH-DENSITY 4K FIBROUS WOOD-CHIP PHENOLIC ("Beaver Barf") — Calibrated to Series-06 & Series-18!
            # Deep dark espresso-walnut & burgundy-chestnut molded resin pools + 5 scales of elongated interlocking
            # beechwood shavings with crisp sub-millimeter parallel wood-vessel grain striations!
            P_swirl = P.copy()
            P_swirl[:, axis] *= 0.34
            swirl_macro = noise3(P_swirl, 22.0, 503 + i)
            swirl_med = noise3(P_swirl, 8.0, 577 + i)
            cluster_density = np.clip(0.58 * swirl_macro + 0.42 * swirl_med, 0.0, 1.0)

            # Deep rich reddish-mahogany & dark chestnut-espresso resin matrix (calibrated directly to Series-06 & Series-18!)
            resin_espresso = np.array([0.015, 0.0038, 0.0014], dtype=np.float32)
            resin_chestnut = np.array([0.046, 0.0112, 0.0028], dtype=np.float32)
            pool = np.clip(0.55 * n_patina + 0.45 * swirl_macro, 0.0, 1.0)
            col_acc = resin_espresso[None, :] * (1.0 - pool[:, None]) + resin_chestnut[None, :] * pool[:, None]
            chip_h = np.zeros(len(P), dtype=np.float32)
            chip_rough = np.zeros(len(P), dtype=np.float32)

            # Warm reddish-walnut & chestnut fibrous wood-shaving palette (Series-06/18 — zero pale corkboard speckle!)
            c_dark_bark = np.array([0.028, 0.0072, 0.0020], dtype=np.float32)
            c_deep_walnut = np.array([0.062, 0.0165, 0.0040], dtype=np.float32)
            c_chestnut = np.array([0.108, 0.0320, 0.0078], dtype=np.float32)
            c_caramel = np.array([0.155, 0.0520, 0.0135], dtype=np.float32)
            c_honey_highlight = np.array([0.215, 0.0840, 0.0220], dtype=np.float32)

            # 5 interlocking scales from broad 16 mm beechwood shavings down to 1.8 mm compressed wood-fiber matrix
            layer_defs = [
                (R0, (16.0, 3.8, 2.2), 311 + i, 0.44, 0.72),
                (R1, (10.2, 2.4, 1.5), 467 + i, 0.46, 0.80),
                (R2, (6.0, 1.5, 1.1), 613 + i, 0.50, 0.84),
                (R3, (3.4, 0.88, 0.75), 751 + i, 0.56, 0.85),
                (R4, (1.8, 0.48, 0.48), 883 + i, 0.68, 0.72),
            ]
            for R_l, sc_l, sd_l, vis_base, opacity in layer_defs:
                fmask, tone, vis, fiber = worley_fibrous_chips_3d(P, R_l, sc_l, sd_l, warp_amp=0.60)
                eff_thr = np.clip(vis_base + 0.24 * (0.50 - cluster_density), 0.22, 0.88)
                present = (vis > eff_thr).astype(np.float32) * fmask * opacity
                t_c = np.where(
                    tone[:, None] < 0.34,
                    c_dark_bark[None, :] * (0.74 + 0.52 * fiber[:, None]),
                    np.where(
                        tone[:, None] < 0.70,
                        c_deep_walnut[None, :] * (0.78 + 0.44 * fiber[:, None]),
                        np.where(
                            tone[:, None] < 0.90,
                            c_chestnut[None, :] * (0.80 + 0.40 * fiber[:, None]),
                            np.where(
                                tone[:, None] < 0.97,
                                c_caramel[None, :] * (0.84 + 0.32 * fiber[:, None]),
                                c_honey_highlight[None, :] * (0.88 + 0.24 * fiber[:, None]),
                            ),
                        ),
                    ),
                )
                col_acc = col_acc * (1.0 - present[:, None]) + t_c * present[:, None]
                chip_h = np.maximum(chip_h, present * (0.30 + 0.70 * fiber))
                chip_rough = np.maximum(chip_rough, present * np.where(tone > 0.75, 0.11, 0.055))

            # Subtle molded bakelite micro-pores & fine surface waviness (visible in Series-18 stock raking light!)
            pores = np.clip((0.13 - n_ultra) * 5.5, 0.0, 1.0)
            mold_wave = (n_macro - 0.5) * 0.4 + (n_med - 0.5) * 0.6
            lin_p = np.clip(col_acc * (0.88 + 0.24 * swirl_med[:, None]) * (1.0 - 0.32 * pores[:, None]), 0.002, 0.65)
            micro[mask] = (chip_h - 0.35) + 0.18 * (n_ultra - 0.5)
            h_p = 0.5 + 0.020 * (chip_h - 0.35) + 0.012 * mold_wave - 0.032 * pores - 0.012 * scratches
            # Smooth satin-gloss lacquered phenolic (resin pools 0.18..0.24, wood fibers 0.26..0.36; paired with Clearcoat!)
            orm_p[:, 1] = np.clip(0.195 + chip_rough + 0.055 * (n_patina - 0.5) + 0.08 * pores + 0.07 * scratches, 0.14, 0.44)
            orm_p[:, 2] = 0.0
            bs_p[:] = 2.6 * res_bump_scale

        else:
            pattern = 0.65 * (n_fine - 0.5) + 0.35 * (n_med - 0.5)
            micro[mask] = pattern
            lin_p *= (1.0 + 0.03 * pattern[:, None])
            h_p = 0.5 + 0.025 * pattern
            orm_p[:, 1] = np.clip(orm_p[:, 1] + 0.06 * pattern, 0.04, 1.0)

        # Apply crisp 4K world-space markings (1, 30, SA VZ 58, 1964, Czech proof shield, U 1-8 sight scale)
        if markings_list:
            total_marking_pixels += apply_world_markings_p5(name, P, N_part, lin_p, orm_p, h_p, markings_list)

        # ----------------------------------------------------------------------
        # STAGE 5 — RESTRAINED, PHYSICALLY LOCALIZED LIGHT HANDLING WEAR ONLY!
        # Stage 4 (--wear-mode clean) stays factory-clean with zero artificial edge outlines.
        # Stage 5 (--wear-mode light_wear) adds subtle realistic wear strictly on touched zones.
        # ----------------------------------------------------------------------
        w = np.zeros(len(P), dtype=np.float32)
        if is_wear_pass:
            # High-touch localization mask: concentrate wear ONLY on genuine operator-touched zones!
            touch = np.full(len(P), 0.18, dtype=np.float32)
            if name == "SM_VZ58_Receiver_Base":
                # Touched zones: top rails, magwell bottom lip, rear takedown pin, selector area
                touch = np.maximum(touch, np.clip((P[:, 2] - 8.0) / 8.0, 0.0, 1.0) * 0.72)
                touch = np.maximum(touch, ((P[:, 0] > 148.0) & (P[:, 0] < 224.0) & (P[:, 2] < -20.0)).astype(np.float32) * 0.85)
                touch = np.maximum(touch, ((P[:, 0] < 16.0) & (P[:, 2] > 10.0)).astype(np.float32) * 0.65)
            elif name == "SM_VZ58_TopCover_Assembly":
                # Top triangular crest, 3 front ribs, rear takedown corner
                touch = np.maximum(touch, np.clip((P[:, 2] - 28.0) / 9.0, 0.0, 1.0) * 0.75)
                touch = np.maximum(touch, (P[:, 0] < 16.0).astype(np.float32) * 0.55)
                touch = np.where(is_spring_rod_zone, 0.15, touch)
            elif name == "SM_VZ58_Carrier_Visual":
                # Charging handle knob & stem (Y < -14 mm) + top triangular spine & sliding side rail edges!
                touch = np.maximum(touch, np.clip((-P[:, 1] - 12.0) / 22.0, 0.0, 1.0) * 0.95)
                touch = np.maximum(touch, np.clip((P[:, 2] - 27.0) / 7.5, 0.0, 1.0) * 0.65)
                touch = np.maximum(touch, ((P[:, 2] > 14.0) & (P[:, 2] < 19.0) & (np.abs(P[:, 1]) > 11.0)).astype(np.float32) * 0.78)
            elif name == "SM_VZ58_Mag_30rd_Ext":
                # Magazine front/rear spine, rib crests, floorplate lip, upper insertion zone
                touch = np.maximum(touch, ((P[:, 2] > -60.0) | (P[:, 2] < -175.0)).astype(np.float32) * 0.78)
                touch = np.maximum(touch, (np.abs(P[:, 1]) > 10.5).astype(np.float32) * 0.55)
            elif name == "SM_VZ58_TopCover_RailAdapter":
                # Top Picatinny tooth corners + knurled thumbwheel rims
                touch = np.maximum(touch, np.clip((P[:, 2] - 40.0) / 10.0, 0.0, 1.0) * 0.70)
            elif tag == "machined_metal":
                # Selector thumb shelf, trigger face, mag catch, rear sight pinch buttons, front sight hood crown
                touch[:] = 0.58
            elif tag == "phenolic_composite":
                touch[:] = 0.42

            # Restrained fractured edge sheen/rub — calibrated to 2.5%..6.5% visibly readable light handling wear!
            edge_base = np.clip((convex[mask] - 0.06) / 0.44, 0.0, 1.0) ** 1.55
            breakup = np.clip((0.46 * n_med + 0.30 * n_fine + 0.24 * n_macro) * 1.48 - 0.26, 0.0, 1.0)
            base_str = {
                "painted_metal": 0.46,
                "machined_metal": 0.38,
                "phenolic_composite": 0.26,
                "cast_metal": 0.20,
                "polymer": 0.12,
            }.get(tag, 0.18)
            w = base_str * touch * edge_base * breakup

            if tag == "painted_metal":
                # Believable gunmetal burnished sheen on touched edges — never chalky Tron outlines!
                burnished_edge = np.array([0.24, 0.26, 0.28], dtype=np.float32)
                w_e = np.clip(w * 1.35, 0.0, 0.72)
                lin_p = lin_p * (1.0 - w_e[:, None]) + burnished_edge[None, :] * w_e[:, None]
                orm_p[:, 2] = np.clip(orm_p[:, 2] * (1.0 - w_e) + 0.86 * w_e, 0.0, 1.0)
                orm_p[:, 1] = np.clip(orm_p[:, 1] * (1.0 - w_e * 0.82) + 0.20 * (w_e * 0.82), 0.14, 0.65)
                h_p -= 0.016 * w_e

                # Signature restrained SEMI-CIRCULAR SELECTOR LEVER ARC SCRATCH on flat right receiver wall (-Y)!
                if name == "SM_VZ58_Receiver_Base":
                    right_face = (N_part[:, 1] < -0.82) & (P[:, 2] > -26.2)
                    if right_face.any():
                        dx_s = P[:, 0] - 69.0
                        dz_s = P[:, 2] + 16.0
                        rad_s = np.hypot(dx_s, dz_s)
                        ang_s = np.degrees(np.arctan2(dz_s, dx_s))
                        arc_band = np.exp(-((rad_s - 13.8) / 0.58) ** 2)
                        arc_ang = ((ang_s > -86.0) & (ang_s < -14.0)).astype(np.float32)
                        arc_break = np.clip(0.58 + 0.55 * (n_fine - 0.5), 0.0, 1.0)
                        arc_m = right_face.astype(np.float32) * arc_band * arc_ang * arc_break * 0.44
                        lin_p = lin_p * (1.0 - arc_m[:, None]) + burnished_edge[None, :] * arc_m[:, None]
                        orm_p[:, 1] = np.clip(orm_p[:, 1] - 0.12 * arc_m, 0.16, 0.60)
                        orm_p[:, 2] = np.clip(orm_p[:, 2] + 0.38 * arc_m, 0.0, 0.85)
                        h_p -= 0.011 * arc_m
                        w = np.maximum(w, arc_m * 0.65)

                # Subtle carrier lower sliding-rail rub & oily flank handling marks (matches IMG_3768__27912.webp!)
                if name == "SM_VZ58_Carrier_Visual":
                    rail_rub = ((P[:, 2] > 14.5) & (P[:, 2] < 18.6) & (np.abs(P[:, 1]) > 11.2)).astype(np.float32) * (0.45 + 0.55 * n_med) * 0.34
                    lin_p = lin_p * (1.0 - rail_rub[:, None]) + (burnished_edge * 0.75)[None, :] * rail_rub[:, None]
                    orm_p[:, 1] = np.clip(orm_p[:, 1] - 0.10 * rail_rub, 0.15, 0.55)
                    w = np.maximum(w, rail_rub * 0.6)

                # Restrained vertical magazine insertion rub streaks where mag engages steel magwell (Z > -44 mm)
                if name == "SM_VZ58_Mag_30rd_Ext":
                    P_vs = np.column_stack((P[:, 0] * 1.4, P[:, 1] * 1.4, P[:, 2] * 0.06))
                    v_streak = 0.65 * noise3(P_vs, 1.8, 711) + 0.35 * noise3(P_vs, 0.55, 719)
                    v_mask = np.clip((v_streak - 0.58) / 0.30, 0.0, 1.0) ** 1.65
                    z_band = np.clip((P[:, 2] + 44.0) / 14.0, 0.0, 1.0)
                    ins_m = z_band * v_mask * (0.50 + 0.50 * n_fine) * 0.34
                    lin_p = lin_p * (1.0 - ins_m[:, None]) + (burnished_edge * 0.72)[None, :] * ins_m[:, None]
                    orm_p[:, 1] = np.clip(orm_p[:, 1] - 0.11 * ins_m, 0.16, 0.56)
                    w = np.maximum(w, ins_m * 0.55)

                # Subtle fine handling scuffs across touched metal flats (very restrained!)
                sc_e = scratches * touch * 0.52
                lin_p = lin_p * (1.0 - sc_e[:, None]) + (burnished_edge * 0.78)[None, :] * sc_e[:, None]
                orm_p[:, 1] = np.clip(orm_p[:, 1] - 0.09 * sc_e, 0.17, 0.62)

            elif tag == "machined_metal":
                w_m = np.clip(w * 1.65, 0.0, 0.56)
                lin_p = np.clip(lin_p * (1.0 + 0.85 * w_m[:, None]) + 0.055 * w_m[:, None], 0.0, 0.78)
                orm_p[:, 1] = np.clip(orm_p[:, 1] * (1.0 - w_m * 0.72) + 0.16 * (w_m * 0.72), 0.14, 0.55)
                if name == "SM_VZ58_GasBlock_Ext":
                    d_vent = np.hypot(P[:, 0] - 415.5, P[:, 2] - 11.5)
                    soot = np.clip(1.0 - d_vent / 14.0, 0.0, 1.0) * (0.5 + 0.5 * n_med) * 0.30
                    lin_p *= (1.0 - soot[:, None])
                    orm_p[:, 1] = np.clip(orm_p[:, 1] + 0.14 * soot, 0.16, 0.72)

            elif tag == "phenolic_composite":
                warm_edge = np.array([0.24, 0.125, 0.044], dtype=np.float32)
                w_p = np.clip(w * 2.1, 0.0, 0.44)
                lin_p = lin_p * (1.0 - w_p[:, None]) + warm_edge[None, :] * w_p[:, None]
                orm_p[:, 1] = np.clip(orm_p[:, 1] + 0.10 * w_p, 0.14, 0.48)

                # Subtle hand-oiled sheen polish on grip palm swell, lower handguard flanks & stock cheek weld
                polish = np.zeros(len(P), dtype=np.float32)
                if name == "SM_VZ58_Grip_Phenolic":
                    polish = np.exp(-((P[:, 2] + 64.0) / 26.0) ** 2) * 0.065
                elif name == "SM_VZ58_Handguard_Lower_Phenolic":
                    polish = np.exp(-((P[:, 0] - 320.0) / 55.0) ** 2) * 0.058
                elif name == "SM_VZ58_Stock_Fixed_Phenolic":
                    polish = np.exp(-((P[:, 0] + 105.0) / 62.0) ** 2) * np.clip((P[:, 2] + 35.0) / 35.0, 0.0, 1.0) * 0.060
                orm_p[:, 1] = np.clip(orm_p[:, 1] - polish, 0.12, 0.46)
                orm_p[:, 1] = np.clip(orm_p[:, 1] + 0.08 * scratches, 0.12, 0.50)

        else:
            # Stage 4 (--wear-mode clean): tiny organic edge response strictly for realism (<2% coverage, no visible scratches)
            edge_subtle = np.clip((convex[mask] - 0.25) / 0.55, 0.0, 1.0) ** 2.6
            w = 0.06 * edge_subtle * np.clip(n_med, 0.2, 1.0)
            orm_p[:, 1] = np.clip(orm_p[:, 1] - 0.03 * w, 0.14, 0.65)

        wear[mask] = w

        # Smooth Cycles full-context contact AO + concave crevice shading
        ao_crev = np.clip(1.0 - ao[mask], 0.0, 1.0)
        crev_str = 0.24 if is_wear_pass else 0.18
        grime = np.clip(concave[mask] * (0.45 + 0.45 * n_med) + 0.55 * (ao_crev ** 1.35), 0.0, 1.0)
        lin_p *= (1.0 - crev_str * grime[:, None])
        orm_p[:, 1] = np.clip(orm_p[:, 1] + 0.07 * grime, 0.13, 0.85)

        linear[mask] = lin_p
        orm[mask] = orm_p
        height[mask] = h_p
        bump_strength[mask] = bs_p

        rows.append(
            dict(
                name=name,
                tag=tag,
                dominant_axis=axis,
                edge_wear_pixels=int((w > 0.04).sum()),
                edge_wear_max=float(w.max()),
                microstructure_range=[float(micro[mask].min()), float(micro[mask].max())],
            )
        )

    # Synthesize 4K tangent-space micro-detail normals from height & fuse with Stage 3 Cycles High-to-Low Rounded-Edge Normals via RNM!
    detail_normal = synthesize_detail_normals_from_height(height, owner, bump_strength)
    normal = rnm_blend_normals(hl_normal, detail_normal)

    orm[:, :, 0] = ao
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * np.maximum(linear, 0.0) ** (1.0 / 2.4) - 0.055)
    height = np.clip(height, 0.0, 1.0)

    out.mkdir(parents=True, exist_ok=True)
    savepng(out / "basecolor.png", srgb)
    savepng(out / "orm.png", orm)
    savepng(out / "normal.png", normal)
    savepng(out / "height.png", height, 1)
    savepng(out / "wear.png", wear, 1)
    savepng(out / "microstructure.png", micro * 0.5 + 0.5, 1)

    occupied = owner > 0
    wear_pixels = int(((wear > 0.04) & occupied).sum())
    wear_coverage = wear_pixels / max(1, int(occupied.sum()))
    report = dict(
        contract="peri.cad.material_finish.v0.3_pass5",
        wear_mode=wear_mode,
        used_cycles_high_low_bake=use_cycles_hl,
        source_base_sha256=sha(base / "basecolor.png"),
        source_geometry_fields_sha256=sha(fields / "fields.npz"),
        resolution=N,
        parts=rows,
        marking_pixels=total_marking_pixels,
        wear_pixels=wear_pixels,
        wear_coverage=wear_coverage,
        ao_pixels=int(((ao < 0.999) & occupied).sum()),
        convex_edge_pixels=int(((convex > 0.1) & occupied).sum()),
        concave_edge_pixels=int(((concave > 0.1) & occupied).sum()),
        pass_=bool(np.isfinite(srgb).all() and wear_coverage < 0.25),
    )
    (out / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("wear_mode", "used_cycles_high_low_bake", "resolution", "marking_pixels", "wear_pixels", "wear_coverage", "pass_")}))
    return 0 if report["pass_"] else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("fields", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tags", type=Path, required=True)
    p.add_argument("--markings", type=Path, default=None)
    p.add_argument("--cycles-hl-dir", type=Path, default=None)
    p.add_argument("--wear-mode", choices=("clean", "light_wear"), default="light_wear")
    a = p.parse_args()
    tags = json.loads(a.tags.read_text(encoding="utf-8-sig"))["materials"]
    return finish_p5(
        a.base,
        a.fields,
        a.out,
        tags,
        markings_path=a.markings,
        cycles_hl_dir=a.cycles_hl_dir,
        wear_mode=a.wear_mode,
    )


if __name__ == "__main__":
    raise SystemExit(main())
