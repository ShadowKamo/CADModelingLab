"""Smooth per-texel BVH ambient occlusion and world-space edge-curvature geometry maps.
Eliminates flat per-triangle AO seams via normal- & owner-aware bilateral upsampling.
"""
import bpy, sys, json, struct, zlib, hashlib, math
from pathlib import Path
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

raw_args = sys.argv[sys.argv.index("--") + 1:]
N = 1024
args = []
_i = 0
while _i < len(raw_args):
    if raw_args[_i] == "--resolution" and _i + 1 < len(raw_args):
        N = int(raw_args[_i + 1])
        assert 256 <= N <= 4096
        _i += 2
    else:
        args.append(raw_args[_i])
        _i += 1

source, out = map(Path, args[:2])
out.mkdir(parents=True, exist_ok=False)
bpy.ops.wm.open_mainfile(filepath=str(source.resolve()))

ao_radius = 0.032
edge_falloff = 0.00095
rays = 24

objects = sorted([o for o in bpy.context.scene.objects if o.type == "MESH"], key=lambda o: o.name)
assert objects

scene_v = []
scene_f = []
data = []
for o in objects:
    m = o.data
    m.calc_loop_triangles()
    assert m.uv_layers.active
    v = np.array([tuple(o.matrix_world @ x.co) for x in m.vertices], dtype=np.float64)
    f = np.array([list(t.vertices) for t in m.loop_triangles], dtype=np.int32)
    uv = np.array([[tuple(m.uv_layers.active.data[i].uv) for i in t.loops] for t in m.loop_triangles], dtype=np.float64)
    scene_f.extend((f + len(scene_v)).tolist())
    scene_v.extend(v.tolist())
    data.append((o.name, v, f, uv, int(np.argmax(np.ptp(v, axis=0)))))

tree = BVHTree.FromPolygons([Vector(p) for p in scene_v], scene_f, all_triangles=True)

# Precompute deterministic Fibonacci hemisphere unit directions in tangent space
k_idx = np.arange(rays, dtype=np.float64)
u_hemi = (k_idx + 0.5) / rays
r_hemi = np.sqrt(u_hemi)
z_hemi = np.sqrt(1.0 - u_hemi)
phi_base = k_idx * 2.399963229728653


def cast_ao_point(p_arr, n_arr, phase_offset=0.0):
    nx, ny, nz = float(n_arr[0]), float(n_arr[1]), float(n_arr[2])
    if abs(nz) < 0.9:
        tx, ty, tz = -ny, nx, 0.0
    else:
        tx, ty, tz = 0.0, nz, -ny
    tlen = math.sqrt(tx * tx + ty * ty + tz * tz) or 1.0
    tx /= tlen; ty /= tlen; tz /= tlen
    bx = ny * tz - nz * ty
    by = nz * tx - nx * tz
    bz = nx * ty - ny * tx
    ox = float(p_arr[0]) + nx * 1.2e-4
    oy = float(p_arr[1]) + ny * 1.2e-4
    oz = float(p_arr[2]) + nz * 1.2e-4
    orig = Vector((ox, oy, oz))
    hits = 0
    for k in range(rays):
        ph = phi_base[k] + phase_offset
        rk = r_hemi[k]
        zk = z_hemi[k]
        cp = math.cos(ph) * rk
        sp = math.sin(ph) * rk
        d = Vector((tx * cp + bx * sp + nx * zk, ty * cp + by * sp + ny * zk, tz * cp + bz * sp + nz * zk))
        loc, _, _, _ = tree.ray_cast(orig, d, ao_radius)
        if loc is not None:
            hits += 1
    return 1.0 - hits / rays


ao = np.ones((N, N), np.float32)
convex = np.zeros((N, N), np.float32)
concave = np.zeros((N, N), np.float32)
position = np.zeros((N, N, 3), np.float32)
normalmap = np.zeros((N, N, 3), np.float32)
owner = np.zeros((N, N), np.int32)
tri_id_map = np.full((N, N), -1, np.int32)

part_meta = []
overlap = 0
all_centroids = []
all_tri_normals = []
tri_offset = 0

for oid, (name, v, f, uv, axis) in enumerate(data, 1):
    t = v[f]
    centers = t.mean(1)
    normals = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
    all_centroids.append(centers)
    all_tri_normals.append(normals)

    _, ids = np.unique(np.round(v, 8), axis=0, return_inverse=True)
    wf = ids[f]
    edge_owners = {}
    for i, tri in enumerate(wf):
        for a, b in zip(tri, np.roll(tri, -1)):
            edge_owners.setdefault(tuple(sorted((int(a), int(b)))), []).append(i)
    edge_class = {}
    adjacent = 0
    for key, owners in edge_owners.items():
        if len(owners) != 2:
            continue
        i, j = owners
        angle = float(np.arccos(np.clip(normals[i] @ normals[j], -1.0, 1.0)))
        if angle < math.radians(4):
            continue
        sign = float((centers[j] - centers[i]) @ normals[i])
        edge_class[key] = (1 if sign < 0 else -1, angle / np.pi)
        adjacent += 1

    pixels = 0
    convex_hits = 0
    concave_hits = 0
    for i, a in enumerate(uv):
        e = a[1] - a[0]
        g = a[2] - a[0]
        det = e[0] * g[1] - e[1] * g[0]
        if abs(det) < 1e-12:
            continue
        lo = np.clip(np.floor(a.min(0) * N).astype(int), 0, N - 1)
        hi = np.clip(np.ceil(a.max(0) * N).astype(int), 0, N - 1)
        Y, X = np.mgrid[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
        dx = (X + 0.5) / N - a[0, 0]
        dy = (Y + 0.5) / N - a[0, 1]
        u = (dx * g[1] - dy * g[0]) / det
        vbar = (e[0] * dy - e[1] * dx) / det
        w0 = 1.0 - u - vbar
        inside = (u > 1e-6) & (vbar > 1e-6) & (w0 > 1e-6) & (u + vbar < 1.0 - 1e-6)
        yy, xx = Y[inside], X[inside]
        overlap += int(np.count_nonzero(owner[yy, xx]))
        owner[yy, xx] = oid
        tri_id_map[yy, xx] = tri_offset + i
        pixels += len(xx)
        position[yy, xx] = w0[inside, None] * t[i, 0] + u[inside, None] * t[i, 1] + vbar[inside, None] * t[i, 2]
        normalmap[yy, xx] = normals[i]

        weights = (w0[inside], u[inside], vbar[inside])
        vals_c = []
        vals_n = []
        for opposite, (ia, ib) in enumerate(((1, 2), (2, 0), (0, 1))):
            key = tuple(sorted((int(wf[i, ia]), int(wf[i, ib]))))
            cl = edge_class.get(key)
            if cl is None:
                continue
            length = np.linalg.norm(t[i, ib] - t[i, ia])
            alt = np.linalg.norm(np.cross(t[i, ia] - t[i, opposite], t[i, ib] - t[i, opposite])) / max(length, 1e-20)
            strength = cl[1] * np.exp(-(weights[opposite] * alt) / edge_falloff)
            if cl[0] > 0:
                vals_c.append(strength)
            else:
                vals_n.append(strength)
        if vals_c:
            cv = np.maximum.reduce(vals_c)
            convex[yy, xx] = np.maximum(convex[yy, xx], cv)
            convex_hits += int((cv > 0.1).sum())
        if vals_n:
            nv = np.maximum.reduce(vals_n)
            concave[yy, xx] = np.maximum(concave[yy, xx], nv)
            concave_hits += int((nv > 0.1).sum())

    tri_offset += len(f)
    part_meta.append((oid, name, axis, len(f), pixels, adjacent, convex_hits, concave_hits))

occupied = owner > 0
assert occupied.any()

# Smooth per-texel BVH AO on a deterministic lattice (up to 256x256) + owner/normal-aware bilateral upsample
stride = max(1, N // 256)
C = (N + stride - 1) // stride
ao_c = np.full((C, C), -1.0, np.float32)
own_c = np.zeros((C, C), np.int32)
nrm_c = np.zeros((C, C, 3), np.float32)

half = stride // 2
for cy in range(C):
    y0 = cy * stride
    y1 = min(N, y0 + stride)
    for cx in range(C):
        x0 = cx * stride
        x1 = min(N, x0 + stride)
        py = min(y0 + half, y1 - 1)
        px = min(x0 + half, x1 - 1)
        if owner[py, px] == 0:
            sub = owner[y0:y1, x0:x1]
            if not sub.any():
                continue
            ly, lx = np.nonzero(sub)
            pick = len(ly) // 2
            py, px = y0 + int(ly[pick]), x0 + int(lx[pick])
        phase = ((cy * 73 + cx * 151) & 1023) * (2.0 * math.pi / 1024.0)
        ao_c[cy, cx] = cast_ao_point(position[py, px], normalmap[py, px], phase)
        own_c[cy, cx] = owner[py, px]
        nrm_c[cy, cx] = normalmap[py, px]

# Two-pass owner- and normal-aware bilateral filter on coarse AO grid (zero edge bleed!)
for _ in range(2):
    valid = ao_c >= 0.0
    num = np.where(valid, ao_c * 2.0, 0.0)
    den = np.where(valid, 2.0, 0.0)
    for dy, dx, w_sp in ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                         (-1, -1, 0.5), (-1, 1, 0.5), (1, -1, 0.5), (1, 1, 0.5)):
        sy = slice(max(0, -dy), min(C, C - dy))
        sx = slice(max(0, -dx), min(C, C - dx))
        ty = slice(max(0, dy), min(C, C + dy))
        tx = slice(max(0, dx), min(C, C + dx))
        same = valid[ty, tx] & valid[sy, sx] & (own_c[ty, tx] == own_c[sy, sx])
        ndot = (nrm_c[ty, tx] * nrm_c[sy, sx]).sum(axis=2)
        w = np.where(same & (ndot > 0.72), w_sp, 0.0)
        num[ty, tx] += w * ao_c[sy, sx]
        den[ty, tx] += w
    ao_c = np.where(den > 0.0, num / np.maximum(den, 1e-6), ao_c).astype(np.float32)

# Vectorized owner- and normal-aware bilinear upsample from C x C -> N x N
fy = (np.arange(N, dtype=np.float32) - half) / stride
fx = (np.arange(N, dtype=np.float32) - half) / stride
y0_arr = np.clip(np.floor(fy).astype(np.int32), 0, C - 1)
x0_arr = np.clip(np.floor(fx).astype(np.int32), 0, C - 1)
y1_arr = np.clip(y0_arr + 1, 0, C - 1)
x1_arr = np.clip(x0_arr + 1, 0, C - 1)
wy1 = np.clip(fy - y0_arr, 0.0, 1.0)[:, None]
wx1 = np.clip(fx - x0_arr, 0.0, 1.0)[None, :]
wy0 = 1.0 - wy1
wx0 = 1.0 - wx1

num_full = np.zeros((N, N), np.float32)
den_full = np.zeros((N, N), np.float32)
for yy_c, wy in ((y0_arr, wy0), (y1_arr, wy1)):
    for xx_c, wx in ((x0_arr, wx0), (x1_arr, wx1)):
        o_s = own_c[yy_c[:, None], xx_c[None, :]]
        a_s = ao_c[yy_c[:, None], xx_c[None, :]]
        n_s = nrm_c[yy_c[:, None], xx_c[None, :]]
        nd = (n_s * normalmap).sum(axis=2)
        ok = occupied & (a_s >= 0.0) & (o_s == owner) & (nd > 0.68)
        w = np.where(ok, wy * wx, 0.0)
        num_full += w * np.where(ok, a_s, 0.0)
        den_full += w

# Fallback for any tiny sub-stride UV island that didn't hit a matching coarse cell
ao_filled = den_full > 1e-5
ao[ao_filled] = num_full[ao_filled] / den_full[ao_filled]
missing_mask = occupied & (~ao_filled)
if missing_mask.any():
    all_c = np.vstack(all_centroids)
    all_n = np.vstack(all_tri_normals)
    miss_tids = np.unique(tri_id_map[missing_mask])
    tri_cache = {}
    for tid in miss_tids:
        if tid >= 0:
            tri_cache[int(tid)] = cast_ao_point(all_c[tid], all_n[tid], (int(tid) * 0.6180339) % (2.0 * math.pi))
    my, mx = np.nonzero(missing_mask)
    for py, px in zip(my, mx):
        tid = int(tri_id_map[py, px])
        ao[py, px] = tri_cache.get(tid, 1.0)

counts = []
for oid, name, axis, ntri, pixels, adjacent, convex_hits, concave_hits in part_meta:
    pm = owner == oid
    ao_vals = ao[pm]
    counts.append(dict(
        name=name,
        dominant_axis=axis,
        triangles=ntri,
        ao_min=float(ao_vals.min()) if ao_vals.size else 1.0,
        ao_mean=float(ao_vals.mean()) if ao_vals.size else 1.0,
        pixels=pixels,
        classified_edges=adjacent,
        convex_edge_pixels=convex_hits,
        concave_edge_pixels=concave_hits,
    ))

# Deterministic 4-neighbor gutter fill, 4 texels
for _ in range(4):
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        sy = slice(max(0, -dy), min(N, N - dy))
        sx = slice(max(0, -dx), min(N, N - dx))
        ty = slice(max(0, dy), min(N, N + dy))
        tx = slice(max(0, dx), min(N, N + dx))
        take = (owner[ty, tx] == 0) & (owner[sy, sx] > 0)
        for arr in (ao, convex, concave, position, normalmap):
            arr[ty, tx][take] = arr[sy, sx][take]
        owner[ty, tx][take] = owner[sy, sx][take]


def png(path, a):
    a = np.flip(np.uint8(np.clip(np.rint(a * 255), 0, 255)), 0)
    def ch(k, b):
        return struct.pack(">I", len(b)) + k + b + struct.pack(">I", zlib.crc32(k + b) & 0xffffffff)
    raw = b"".join(b"\x00" + r.tobytes() for r in a)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + ch(b"IHDR", struct.pack(">IIBBBBB", N, N, 8, 2 if a.ndim == 3 else 0, 0, 0, 0))
        + ch(b"IDAT", zlib.compress(raw, 6))
        + ch(b"IEND", b"")
    )


png(out / "ao.png", ao)
png(out / "curvature.png", np.stack([convex, concave, np.zeros_like(ao)], -1))
np.savez_compressed(out / "fields.npz", ao=ao, convex=convex, concave=concave, position=position, normal=normalmap, owner=owner)

result = dict(
    contract="peri.cad.geometry_maps.v0.3",
    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    resolution=N,
    ao_rays_per_triangle=rays,
    ao_sampling="per_texel_bilateral_256_lattice",
    ao_radius_m=ao_radius,
    edge_falloff_mm=edge_falloff * 1000.0,
    parts=counts,
    covered_pixels=int(occupied.sum()),
    overlap_samples=overlap,
    ao_pixels=int(((ao < 0.999) & occupied).sum()),
    convex_pixels=int(((convex > 0.1) & occupied).sum()),
    concave_pixels=int(((concave > 0.1) & occupied).sum()),
    pass_=overlap == 0 and all(r["pixels"] > 0 for r in counts) and bool(((ao < 0.999) & occupied).any()) and bool(((convex > 0.1) & occupied).any()),
    limitations="Per-texel coarse-lattice BVH raycast AO upsampled with owner/normal bilateral filtering; convex/concave wear fields use dihedral edge class and exponential world-space distance; finite-distance approximate occlusion.",
)
(out / "result.json").write_text(json.dumps(result, indent=2, default=str))
print(json.dumps({k: result[k] for k in ("covered_pixels", "overlap_samples", "ao_pixels", "convex_pixels", "concave_pixels", "pass_")}, default=str))
assert result["pass_"]
