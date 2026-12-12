"""Manufacturing-aware photorealistic PBR finish driven by world-space geometry, smooth AO,
edge-distance maps, and optional world-space 3D stamped engravings / sight numerals.
Synthesizes true tangent-space micro-normals from finished surface height, macro-clustered
3D oriented Voronoi lacquered wood-chip phenolic, cool slate-blue-gray baked enamel with
fractured bare-steel wear, and dark cold-blued forged / bright turned machined steel.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def hash3(x, y, z, seed):
    x = x.astype(np.uint64)
    y = y.astype(np.uint64)
    z = z.astype(np.uint64)
    n = (
        x * np.uint64(0x9E3779B185EBCA87)
        ^ y * np.uint64(0xC2B2AE3D27D4EB4F)
        ^ z * np.uint64(0x165667B19E3779F9)
        ^ np.uint64(seed)
    )
    n ^= n >> np.uint64(30)
    n *= np.uint64(0xBF58476D1CE4E5B9)
    n ^= n >> np.uint64(27)
    n *= np.uint64(0x94D049BB133111EB)
    n ^= n >> np.uint64(31)
    return (n & np.uint64(0xFFFFFFFF)).astype(np.float32) / np.float32(4294967295)


def noise3(P, scale, seed):
    q = P / scale
    base = np.floor(q).astype(np.int64)
    f = (q - base).astype(np.float32)
    f = f * f * (3.0 - 2.0 * f)
    x, y, z = base.T
    u, v, w = f.T
    c000 = hash3(x, y, z, seed)
    c100 = hash3(x + 1, y, z, seed)
    c010 = hash3(x, y + 1, z, seed)
    c110 = hash3(x + 1, y + 1, z, seed)
    c001 = hash3(x, y, z + 1, seed)
    c101 = hash3(x + 1, y, z + 1, seed)
    c011 = hash3(x, y + 1, z + 1, seed)
    c111 = hash3(x + 1, y + 1, z + 1, seed)
    a = c000 * (1.0 - u) + c100 * u
    b = c010 * (1.0 - u) + c110 * u
    c = c001 * (1.0 - u) + c101 * u
    d = c011 * (1.0 - u) + c111 * u
    return (a * (1.0 - v) + b * v) * (1.0 - w) + (c * (1.0 - v) + d * v) * w


def worley_chips_3d(P, rot_mat, scale_xyz, seed, warp_amp=0.52):
    """Vectorized 8-cell 3D anisotropic Worley/Voronoi flake field with organic swirl warp."""
    Pr = (P @ rot_mat.T) / np.array(scale_xyz, dtype=np.float32)[None, :]
    warp_x = noise3(P, 9.5, seed + 19) - 0.5
    warp_y = noise3(P, 7.2, seed + 37) - 0.5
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

    edge_gap = np.sqrt(np.maximum(f2, 0.0)) - np.sqrt(np.maximum(f1, 0.0))
    flake_mask = np.clip((edge_gap - 0.06) / 0.13, 0.0, 1.0)
    tone = hash3(best_x, best_y, best_z, seed + 419)
    vis = hash3(best_x, best_y, best_z, seed + 521)
    fiber = 0.5 + 0.5 * np.sin((Pr[:, 1] * 13.0 + Pr[:, 2] * 8.0 + tone * 25.0) + best_dx * 2.4)
    return flake_mask, tone, vis, fiber


# Crisp military stencil/engraving vector-stroke glyph paths in normalized [0..1]x[0..1] (y=0 top, y=1 bottom)
STROKE_GLYPHS = {
    "0": [[(0.2, 0.05), (0.8, 0.05), (0.9, 0.2), (0.9, 0.8), (0.8, 0.95), (0.2, 0.95), (0.1, 0.8), (0.1, 0.2), (0.2, 0.05)]],
    "1": [[(0.28, 0.22), (0.52, 0.05), (0.52, 0.95)], [(0.25, 0.95), (0.80, 0.95)]],
    "2": [[(0.15, 0.22), (0.30, 0.05), (0.75, 0.05), (0.88, 0.20), (0.88, 0.38), (0.15, 0.95), (0.90, 0.95)]],
    "3": [[(0.15, 0.18), (0.30, 0.05), (0.76, 0.05), (0.88, 0.20), (0.86, 0.38), (0.68, 0.48), (0.42, 0.48)], [(0.68, 0.48), (0.88, 0.60), (0.88, 0.82), (0.74, 0.95), (0.28, 0.95), (0.14, 0.82)]],
    "4": [[(0.72, 0.95), (0.72, 0.05), (0.12, 0.66), (0.92, 0.66)]],
    "5": [[(0.85, 0.05), (0.20, 0.05), (0.16, 0.46), (0.72, 0.46), (0.88, 0.58), (0.88, 0.80), (0.74, 0.95), (0.26, 0.95), (0.14, 0.82)]],
    "6": [[(0.82, 0.14), (0.68, 0.05), (0.30, 0.05), (0.14, 0.24), (0.14, 0.80), (0.28, 0.95), (0.74, 0.95), (0.88, 0.80), (0.88, 0.56), (0.74, 0.44), (0.28, 0.44), (0.14, 0.56)]],
    "7": [[(0.14, 0.05), (0.88, 0.05), (0.40, 0.95)]],
    "8": [[(0.28, 0.48), (0.16, 0.36), (0.16, 0.18), (0.30, 0.05), (0.70, 0.05), (0.84, 0.18), (0.84, 0.36), (0.72, 0.48), (0.28, 0.48), (0.14, 0.60), (0.14, 0.82), (0.28, 0.95), (0.72, 0.95), (0.86, 0.82), (0.86, 0.60), (0.72, 0.48)]],
    "9": [[(0.86, 0.44), (0.72, 0.56), (0.28, 0.56), (0.14, 0.44), (0.14, 0.20), (0.28, 0.05), (0.72, 0.05), (0.86, 0.20), (0.86, 0.78), (0.70, 0.95), (0.26, 0.95), (0.16, 0.86)]],
    "U": [[(0.15, 0.05), (0.15, 0.78), (0.30, 0.95), (0.70, 0.95), (0.85, 0.78), (0.85, 0.05)]],
    "S": [[(0.84, 0.18), (0.70, 0.05), (0.28, 0.05), (0.14, 0.18), (0.14, 0.36), (0.28, 0.47), (0.72, 0.53), (0.86, 0.65), (0.86, 0.82), (0.72, 0.95), (0.28, 0.95), (0.14, 0.82)]],
    "A": [[(0.12, 0.95), (0.50, 0.05), (0.88, 0.95)], [(0.26, 0.64), (0.74, 0.64)]],
    "V": [[(0.12, 0.05), (0.50, 0.95), (0.88, 0.05)]],
    "Z": [[(0.14, 0.05), (0.86, 0.05), (0.14, 0.95), (0.86, 0.95)]],
    ".": [[(0.45, 0.86), (0.55, 0.86), (0.55, 0.95), (0.45, 0.95)]],
    " ": [],
}


def render_stroke_text_mask(text: str, width_px: int = 384, height_px: int = 128, stroke_w: int = 10):
    im = Image.new("L", (width_px, height_px), 0)
    d = ImageDraw.Draw(im)
    chars = list(text.upper())
    n = max(1, len(chars))
    pad_x = width_px * 0.06
    pad_y = height_px * 0.12
    cell_w = (width_px - 2 * pad_x) / n
    ch_w = cell_w * 0.76
    ch_h = height_px - 2 * pad_y
    for idx, ch in enumerate(chars):
        ox = pad_x + idx * cell_w + cell_w * 0.12
        oy = pad_y
        for path in STROKE_GLYPHS.get(ch, []):
            pts = [(ox + x * ch_w, oy + y * ch_h) for x, y in path]
            if len(pts) >= 2:
                d.line(pts, fill=255, width=stroke_w, joint="curve")
                for px, py in pts:
                    r = stroke_w * 0.45
                    d.ellipse([px - r, py - r, px + r, py + r], fill=255)
    im = im.filter(ImageFilter.GaussianBlur(radius=1.1))
    return np.asarray(im, dtype=np.float32) / 255.0


def render_sight_leaf_mask(width_px: int = 512, height_px: int = 256):
    """Authentic Sa vz. 58 tangent rear-sight leaf markings matching VZ-58 studio close-up #09:
    Left column (+Y, top half in U/V): U, 2, 4, 6, 8 (rear-to-front along +X).
    Right column (-Y, bottom half):    1, 3, 5, 7 (staggered between left ticks) + center groove & tick lines!
    """
    im = Image.new("L", (width_px, height_px), 0)
    d = ImageDraw.Draw(im)
    # Center longitudinal sight rib hairline
    cy = height_px // 2
    d.line([(16, cy), (width_px - 16, cy)], fill=235, width=5)

    def draw_glyph(ch, x0, y0, gw, gh, sw=7):
        for path in STROKE_GLYPHS.get(ch, []):
            # Rotate glyph +90 deg so upright faces shooter looking from -X toward +X!
            # Wait: shooter sits at -X looking toward +X: left is +Y (row 0), right is -Y (row H), top of digit points toward +X (right of image)!
            # So local glyph (gx right, gy down) maps to: screen_x = x0 + (1 - gy) * gw, screen_y = y0 + gx * gh!
            pts = [(x0 + (1.0 - gy) * gw, y0 + gx * gh) for gx, gy in path]
            if len(pts) >= 2:
                d.line(pts, fill=255, width=sw, joint="curve")
                for px, py in pts:
                    r = sw * 0.45
                    d.ellipse([px - r, py - r, px + r, py + r], fill=255)

    # Left half (+Y, y = 18..cy-12): U, 2, 4, 6, 8 along x from rear (30) to front (width-50)
    left_chars = ["U", "2", "4", "6", "8"]
    right_chars = ["1", "3", "5", "7"]
    x_start, x_end = 36.0, width_px - 44.0
    step_x = (x_end - x_start) / len(left_chars)
    for k, ch in enumerate(left_chars):
        xk = x_start + k * step_x
        # Vertical tick line across left half
        d.line([(xk + 4, 16), (xk + 4, cy - 4)], fill=230, width=4)
        draw_glyph(ch, xk + 14, 24, step_x * 0.66, cy - 42, sw=7)
    for k, ch in enumerate(right_chars):
        xk = x_start + (k + 0.5) * step_x
        d.line([(xk + 4, cy + 4), (xk + 4, height_px - 16)], fill=230, width=4)
        draw_glyph(ch, xk + 14, cy + 18, step_x * 0.66, cy - 42, sw=7)

    im = im.filter(ImageFilter.GaussianBlur(radius=0.9))
    return np.asarray(im, dtype=np.float32) / 255.0


def sample_mask_bilinear(mask_img, u_norm, v_norm):
    h, w = mask_img.shape
    inside = (u_norm >= 0.0) & (u_norm <= 1.0) & (v_norm >= 0.0) & (v_norm <= 1.0)
    out = np.zeros(len(u_norm), dtype=np.float32)
    if not inside.any():
        return out
    fx = u_norm[inside] * (w - 1)
    fy = v_norm[inside] * (h - 1)
    x0 = np.clip(np.floor(fx).astype(np.int32), 0, w - 1)
    y0 = np.clip(np.floor(fy).astype(np.int32), 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    wx = fx - x0
    wy = fy - y0
    val = (
        mask_img[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + mask_img[y0, x1] * wx * (1.0 - wy)
        + mask_img[y1, x0] * (1.0 - wx) * wy
        + mask_img[y1, x1] * wx * wy
    )
    out[inside] = val
    return out


def apply_world_markings(part_name, P, N_vec, linear_part, orm_part, height_part, markings_list):
    """Apply crisp world-space millimeter stamped engravings & paint-filled sight markings."""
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
            # Right face (-Y): +X goes right, +Z goes up -> v=0 at top (+Z)
            # Left face (+Y):  -X goes right (reading left-to-right facing left side!), +Z goes up!
            if mk["face"] == "-Y":
                u = (Pm[:, 0] - (cx - sw * 0.5)) / sw
            else:
                u = ((cx + sw * 0.5) - Pm[:, 0]) / sw
            v = ((cz + sh * 0.5) - Pm[:, 2]) / sh
            w_px = max(160, int(64 * len(mk["text"])))
            gmask = render_stroke_text_mask(mk["text"], width_px=w_px, height_px=128, stroke_w=11)
            alpha = sample_mask_bilinear(gmask, u, v)
        elif mk["kind"] == "sight_leaf_scale":
            x0, x1 = mk["x_range_mm"]
            yh = float(mk["y_half_mm"])
            zmin = float(mk["z_min_mm"])
            u = (Pm[:, 0] - x0) / max(1e-3, (x1 - x0))
            # v=0 at +Y (left of leaf looking forward), v=1 at -Y (right of leaf)
            v = (yh - Pm[:, 1]) / (2.0 * yh)
            gmask = render_sight_leaf_mask(512, 256)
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
            linear_part[idx_all] = linear_part[idx_all] * (1.0 - a_hit[:, None] * 0.92) + fill_lin[None, :] * (a_hit[:, None] * 0.92)
            orm_part[idx_all, 1] = orm_part[idx_all, 1] * (1.0 - a_hit * 0.7) + 0.58 * (a_hit * 0.7)
            orm_part[idx_all, 2] = orm_part[idx_all, 2] * (1.0 - a_hit * 0.92)
        else:
            # Recessed dark raw-stamped metal groove catching shadowed contrast
            linear_part[idx_all] *= (1.0 - 0.45 * a_hit[:, None])
            orm_part[idx_all, 1] = np.clip(orm_part[idx_all, 1] + 0.16 * a_hit, 0.12, 0.85)
    return applied


def loadrgb(path):
    return np.flip(np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0, 0).copy()


def savepng(path, a, channels=3):
    x = np.flip(np.uint8(np.clip(np.rint(a * 255.0), 0, 255)), 0)
    Image.fromarray(x, "RGB" if channels == 3 else "L").save(path)


def synthesize_normals_from_height(height, owner, base_normal, strength_map):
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

    bn = base_normal * 2.0 - 1.0
    nx = bn[:, :, 0] * 0.22 - gx
    ny = bn[:, :, 1] * 0.22 - gy
    nz = np.maximum(bn[:, :, 2], 0.55)
    inv = 1.0 / np.sqrt(np.maximum(nx * nx + ny * ny + nz * nz, 1e-12))
    out_n = np.stack([nx * inv, ny * inv, nz * inv], axis=-1) * 0.5 + 0.5
    return np.clip(out_n, 0.0, 1.0).astype(np.float32)


def finish(base, fields, out, tags, markings_path=None):
    g = json.loads((fields / "result.json").read_text(encoding="utf-8-sig"))
    b = json.loads((base / "result.json").read_text(encoding="utf-8-sig"))
    f = np.load(fields / "fields.npz")
    assert g["pass_"] and b["pass_"]
    ao, convex, concave, position, normal_geo, owner = [f[k] for k in ("ao", "convex", "concave", "position", "normal", "owner")]
    N = g["resolution"]
    assert ao.shape == (N, N) and position.shape == (N, N, 3)
    names = [p["name"] for p in g["parts"]]
    assert set(names) == set(tags) == set(b["per_part_pixels"])

    markings_list = []
    if markings_path is not None:
        markings_list = json.loads(Path(markings_path).read_text(encoding="utf-8-sig")).get("markings", [])

    rgb = loadrgb(base / "basecolor.png")
    orm = loadrgb(base / "orm.png")
    base_normal = loadrgb(base / "normal.png")
    height = np.flip(np.asarray(Image.open(base / "height.png").convert("L"), dtype=np.float32) / 255.0, 0).copy()
    assert rgb.shape == orm.shape == base_normal.shape == (N, N, 3) and height.shape == (N, N)

    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).astype(np.float32)
    wear = np.zeros((N, N), np.float32)
    micro = np.zeros((N, N), np.float32)
    bump_strength = np.full((N, N), 2.5, np.float32)
    rows = []
    axes = {p["name"]: p["dominant_axis"] for p in g["parts"]}
    strengths = {
        "painted_metal": 0.40,
        "cast_metal": 0.08,
        "machined_metal": 0.14,
        "polymer": 0.06,
        "phenolic_composite": 0.16,
    }

    R0 = np.array([[0.94, 0.28, -0.19], [-0.24, 0.94, 0.24], [0.25, -0.18, 0.95]], dtype=np.float32)
    R1 = np.array([[0.76, -0.58, 0.29], [0.52, 0.81, 0.27], [-0.39, -0.05, 0.92]], dtype=np.float32)
    R2 = np.array([[0.58, 0.42, 0.70], [-0.66, 0.75, 0.07], [-0.48, -0.51, 0.71]], dtype=np.float32)

    total_marking_pixels = 0

    for i, name in enumerate(names, 1):
        mask = owner == i
        tag = tags[name]
        assert tag in strengths
        P = position[mask] * 1000.0
        N_part = normal_geo[mask]
        axis = int(axes[name])
        n_fine = noise3(P, 0.35, 17 + i)
        n_med = noise3(P, 1.35, 41 + i)
        n_macro = noise3(P, 7.8, 73 + i)
        n_patina = noise3(P, 26.0, 109 + i)

        Ps = P.copy()
        Ps[:, axis] *= 0.14
        scratches = np.clip((noise3(Ps, 0.55, 223 + i) - 0.80) * 5.2, 0.0, 1.0)

        lin_p = linear[mask].copy()
        orm_p = orm[mask].copy()
        h_p = height[mask].copy()

        if tag == "painted_metal":
            # Authentic Czech military cool charcoal slate-blue-gray Cerakote / stove-enamel (B > G > R, zero green cast!)
            peel = 0.56 * (n_fine - 0.5) + 0.44 * (n_med - 0.5)
            micro[mask] = peel
            oil_var = n_patina - 0.5
            # Subtle cool-slate balancing & realistic handling sheen breakup
            lin_p *= np.array([0.92, 0.98, 1.08], dtype=np.float32)[None, :]
            lin_p *= (1.0 + 0.045 * peel[:, None] - 0.09 * oil_var[:, None] + 0.04 * (n_macro[:, None] - 0.5))
            h_p = 0.5 + 0.042 * peel - 0.018 * scratches
            orm_p[:, 1] = np.clip(0.37 + 0.09 * (n_macro - 0.5) - 0.12 * oil_var + 0.045 * peel - 0.08 * scratches, 0.20, 0.58)
            orm_p[:, 2] = 0.38
            bump_strength[mask] = 4.4

        elif tag == "cast_metal":
            pits = np.clip((0.28 - n_fine) * 4.0, 0.0, 1.0)
            pattern = 0.65 * (n_med - 0.5) + 0.35 * (n_macro - 0.5)
            micro[mask] = pits
            lin_p *= (1.0 - 0.12 * pits[:, None] + 0.03 * pattern[:, None])
            h_p = 0.5 - 0.06 * pits + 0.025 * pattern
            orm_p[:, 1] = np.clip(0.62 + 0.12 * pits + 0.07 * pattern, 0.28, 0.85)
            bump_strength[mask] = 5.5

        elif tag == "machined_metal":
            # Distinguish gleaming bare turned internal steel (GasPiston / RecoilSpring) vs dark cold-blued exterior hardware!
            is_bare_internal = ("GasPiston" in name) or ("RecoilSpring" in name)
            pebble = 0.55 * (n_fine - 0.5) + 0.45 * (n_med - 0.5)
            turn = 0.5 * (noise3(P * np.array([0.15 if axis != 0 else 4.2, 0.15 if axis != 1 else 4.2, 0.15 if axis != 2 else 4.2], dtype=np.float32), 0.75, 191 + i) - 0.5)
            pattern = (0.35 * pebble + 0.65 * turn) if is_bare_internal else (0.70 * pebble + 0.30 * turn)
            micro[mask] = pattern

            if is_bare_internal:
                # Bright turned bare military steel matching sa58_field_stripped.jpg!
                lin_p = np.clip(lin_p * np.array([3.3, 3.4, 3.6], dtype=np.float32)[None, :] * (0.94 + 0.10 * (n_macro[:, None] - 0.5)), 0.08, 0.62)
                orm_p[:, 1] = np.clip(0.24 + 0.08 * (n_macro - 0.5) + 0.04 * turn - 0.06 * scratches, 0.14, 0.42)
                orm_p[:, 2] = 0.90
                bump_strength[mask] = 3.8
            else:
                # Deep dark satin cold-blued forged military gunmetal matching VZ-58 studio #04/#09/#12!
                tint_cool = np.array([1.22, 1.38, 1.62], dtype=np.float32)
                tint_warm = np.array([1.40, 1.36, 1.34], dtype=np.float32)
                tint = tint_cool[None, :] * n_patina[:, None] + tint_warm[None, :] * (1.0 - n_patina[:, None])
                lin_p = np.clip(lin_p * tint * (0.92 + 0.12 * (n_macro[:, None] - 0.5) + 0.04 * pattern[:, None]), 0.03, 0.55)
                orm_p[:, 1] = np.clip(0.30 + 0.11 * (n_macro - 0.5) - 0.09 * (n_patina - 0.5) + 0.055 * pebble - 0.09 * scratches, 0.14, 0.50)
                orm_p[:, 2] = 0.86
                bump_strength[mask] = 4.6
            h_p = 0.5 + 0.052 * pebble + 0.020 * turn - 0.022 * scratches

        elif tag == "phenolic_composite":
            # Pass 4 Swirling Macro-Clustered Deep Burgundy-Oxblood Lacquered Beechwood Phenolic ("Beaver Barf"):
            # Matches VZ-58 studio #02/#06/#15/#18 & sa_vz_58_b: large glossy dark espresso-mahogany resin pools
            # alternating with swirled clusters of broad curled beechwood shavings & sparse golden-ochre slivers!
            P_swirl = P.copy()
            P_swirl[:, axis] *= 0.36
            swirl_macro = noise3(P_swirl, 19.0, 503 + i)
            swirl_med = noise3(P_swirl, 7.5, 577 + i)
            # Non-uniform molded cluster density: some areas deep dark resin (~0.15), adjacent bands rich wood chips (~0.95)!
            cluster_density = np.clip(0.60 * swirl_macro + 0.40 * swirl_med, 0.0, 1.0)

            resin_deep = np.array([0.011, 0.0024, 0.0011], dtype=np.float32)
            resin_oxblood = np.array([0.038, 0.0068, 0.0022], dtype=np.float32)
            pool = np.clip(0.55 * n_patina + 0.45 * swirl_macro, 0.0, 1.0)
            col_acc = resin_deep[None, :] * (1.0 - pool[:, None]) + resin_oxblood[None, :] * pool[:, None]
            chip_h = np.zeros(len(P), dtype=np.float32)
            chip_rough = np.zeros(len(P), dtype=np.float32)

            # Broader, longer, non-uniform overlapping wood shavings (eliminating uniform corkboard grain!)
            layer_defs = [
                (R0, (14.5, 3.6, 2.2), 311 + i, 0.42, 0.78),  # broad curled beechwood flakes
                (R1, (8.2, 2.0, 1.4), 467 + i, 0.48, 0.85),   # medium overlapping mahogany/amber chips
                (R2, (3.8, 0.95, 0.85), 613 + i, 0.64, 0.90), # sparse crisp golden-ochre splinters
            ]
            c_dark_walnut = np.array([0.032, 0.0065, 0.0018], dtype=np.float32)
            c_oxblood_chip = np.array([0.092, 0.0165, 0.0036], dtype=np.float32)
            c_burnt_amber = np.array([0.195, 0.048, 0.0095], dtype=np.float32)
            c_gold_sliver = np.array([0.420, 0.175, 0.036], dtype=np.float32)

            for R_l, sc_l, sd_l, vis_base, opacity in layer_defs:
                fmask, tone, vis, fiber = worley_chips_3d(P, R_l, sc_l, sd_l, warp_amp=0.62)
                # Cluster density gates chip presence so deep glossy resin pools remain visible!
                eff_thr = np.clip(vis_base + 0.28 * (0.52 - cluster_density), 0.18, 0.88)
                present = (vis > eff_thr).astype(np.float32) * fmask * opacity
                t_c = np.where(
                    tone[:, None] < 0.42,
                    c_dark_walnut[None, :] * (0.72 + 0.56 * fiber[:, None]),
                    np.where(
                        tone[:, None] < 0.76,
                        c_oxblood_chip[None, :] * (0.80 + 0.40 * fiber[:, None]),
                        np.where(
                            tone[:, None] < 0.92,
                            c_burnt_amber[None, :] * (0.84 + 0.32 * fiber[:, None]),
                            c_gold_sliver[None, :] * (0.88 + 0.24 * fiber[:, None]),
                        ),
                    ),
                )
                col_acc = col_acc * (1.0 - present[:, None]) + t_c * present[:, None]
                chip_h = np.maximum(chip_h, present * (0.35 + 0.65 * fiber))
                chip_rough = np.maximum(chip_rough, present * np.where(tone > 0.76, 0.13, 0.06))

            pores = np.clip((0.15 - n_fine) * 5.0, 0.0, 1.0)
            lin_p = np.clip(col_acc * (0.86 + 0.28 * swirl_med[:, None]) * (1.0 - 0.38 * pores[:, None]), 0.0015, 0.80)
            micro[mask] = (chip_h - 0.30) + 0.22 * (n_fine - 0.5)
            h_p = 0.5 + 0.030 * (chip_h - 0.35) - 0.045 * pores - 0.016 * scratches
            # Rich glossy hand-rubbed lacquer finish (0.15..0.22 resin pools, 0.25..0.38 wood grain & scuffs!)
            orm_p[:, 1] = np.clip(0.165 + chip_rough + 0.065 * (n_patina - 0.5) + 0.09 * pores + 0.09 * scratches, 0.12, 0.46)
            orm_p[:, 2] = 0.0
            bump_strength[mask] = 3.2

        else:
            pattern = 0.7 * (n_fine - 0.5) + 0.3 * (n_med - 0.5)
            micro[mask] = pattern
            lin_p *= (1.0 + 0.028 * pattern[:, None])
            h_p = 0.5 + 0.03 * pattern
            orm_p[:, 1] = np.clip(orm_p[:, 1] + 0.065 * pattern, 0.04, 1.0)
            bump_strength[mask] = 3.0

        # Apply deterministic world-space stamped engravings & white-filled sight numerals BEFORE edge wear & normal synthesis!
        if markings_list:
            total_marking_pixels += apply_world_markings(name, P, N_part, lin_p, orm_p, h_p, markings_list)

        # Organic noise-fractured convex edge wear
        edge_base = np.clip((convex[mask] - 0.05) / 0.48, 0.0, 1.0) ** 1.90
        chip_breakup = np.clip((0.52 * n_med + 0.33 * n_fine + 0.15 * n_macro) * 1.48 - 0.24, 0.0, 1.0)
        w = strengths[tag] * edge_base * (0.30 + 0.95 * chip_breakup)
        wear[mask] = w

        if tag == "painted_metal":
            bare_steel = np.array([0.34, 0.37, 0.40], dtype=np.float32)
            w_chip = np.clip(w * 1.35, 0.0, 1.0)
            lin_p = lin_p * (1.0 - w_chip[:, None]) + bare_steel[None, :] * w_chip[:, None]
            orm_p[:, 2] = np.clip(orm_p[:, 2] * (1.0 - w_chip) + 0.88 * w_chip, 0.0, 1.0)
            orm_p[:, 1] = np.clip(orm_p[:, 1] * (1.0 - w_chip) + 0.20 * w_chip, 0.12, 0.72)
            h_p -= 0.030 * w_chip
        elif tag == "phenolic_composite":
            blonde_wear = np.array([0.28, 0.14, 0.045], dtype=np.float32)
            w_p = np.clip(w * 2.1, 0.0, 0.52)
            lin_p = lin_p * (1.0 - w_p[:, None]) + blonde_wear[None, :] * w_p[:, None]
            orm_p[:, 1] = np.clip(orm_p[:, 1] + 0.12 * w_p, 0.12, 0.54)
        elif tag == "machined_metal":
            w_m = np.clip(w * 2.5, 0.0, 0.68)
            lin_p = np.clip(lin_p * (1.0 + 0.65 * w_m[:, None]), 0.0, 0.92)
            orm_p[:, 1] = np.clip(orm_p[:, 1] * (1.0 - w_m) + 0.15 * w_m, 0.12, 0.65)
        elif tag == "polymer":
            lin_p *= (1.0 + 0.12 * w[:, None])
        else:
            lin_p *= (1.0 + 0.08 * w[:, None])

        # Smooth AO & concave crevice carbon/oil darkening
        ao_crev = np.clip(1.0 - ao[mask], 0.0, 1.0)
        grime = np.clip(concave[mask] * (0.55 + 0.45 * n_med) + 0.45 * (ao_crev ** 1.4), 0.0, 1.0)
        lin_p *= (1.0 - 0.26 * grime[:, None])
        orm_p[:, 1] = np.clip(orm_p[:, 1] + (0.08 if tag != "phenolic_composite" else 0.10) * grime, 0.12, 0.88)

        linear[mask] = lin_p
        orm[mask] = orm_p
        height[mask] = h_p

        rows.append(
            dict(
                name=name,
                tag=tag,
                dominant_axis=axis,
                edge_wear_pixels=int((w > 0.05).sum()),
                edge_wear_max=float(w.max()),
                microstructure_range=[float(micro[mask].min()), float(micro[mask].max())],
            )
        )

    # Synthesize crisp tangent-space micro-normals from final height (incl. stamped engravings!)
    normal = synthesize_normals_from_height(height, owner, base_normal, bump_strength)

    orm[:, :, 0] = ao
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * np.maximum(linear, 0.0) ** (1.0 / 2.4) - 0.055)
    height = np.clip(height, 0.0, 1.0)

    out.mkdir(parents=True, exist_ok=False)
    savepng(out / "basecolor.png", srgb)
    savepng(out / "orm.png", orm)
    savepng(out / "normal.png", normal)
    savepng(out / "height.png", height, 1)
    savepng(out / "wear.png", wear, 1)
    savepng(out / "microstructure.png", micro * 0.5 + 0.5, 1)

    occupied = owner > 0
    wear_pixels = int(((wear > 0.05) & occupied).sum())
    wear_coverage = wear_pixels / max(1, int(occupied.sum()))
    report = dict(
        contract="peri.cad.material_finish.v0.2",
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
        pass_=bool(wear_pixels > 0 and wear_coverage < 0.30 and np.isfinite(srgb).all()),
        limitations="Macro-clustered Voronoi phenolic, cool slate-blue-gray enamel, blued/turned steel, world-space stamped markings, and height-synthesized tangent-space micro-normals; authored presets, not physical metrology; requires human visual review.",
    )
    (out / "result.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("marking_pixels", "wear_pixels", "wear_coverage", "ao_pixels", "convex_edge_pixels", "pass_")}))
    return 0 if report["pass_"] else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("fields", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tags", type=Path, required=True)
    p.add_argument("--markings", type=Path, default=None)
    a = p.parse_args()
    tags = json.loads(a.tags.read_text(encoding="utf-8-sig"))["materials"]
    return finish(a.base, a.fields, a.out, tags, markings_path=a.markings)


if __name__ == "__main__":
    raise SystemExit(main())
