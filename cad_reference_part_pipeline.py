"""Reusable Stage 1 reference-to-part pipeline orchestrator for CAD-Modeling-Lab.
Reuses existing CAD-Lab tools without duplicating capabilities; writes isolated runs with SHA-256 receipts.
Supports:
  --mode cad-prop     : CadQuery/OCCT recipe -> tessellation -> surface audit -> Blender bridge -> UV/GamePrep/LOD/Bake/GeometryMaps/Finish/AB/Collision/Quality/MultiView
  --mode hybrid-pack  : Validated Blender/hybrid .blend (1 BU = 1 m) -> hygiene audit -> UV/GamePrep/LOD/RefColor/Bake/GeometryMaps/Finish/AB/DetailBudget/Quality/MultiView
  --mode blender-exterior : Alias for hybrid-pack.
No production asset writes or live Unreal Engine imports are performed by this tool.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


HYGIENE_BLENDER_SCRIPT = r"""
import bpy, sys, json, math, hashlib
from pathlib import Path
from mathutils import Vector

source, out_json = map(Path, sys.argv[sys.argv.index("--") + 1:][:2])
bpy.ops.wm.open_mainfile(filepath=str(source.resolve()))
bpy.context.view_layer.update()

meshes = []
sockets = []
all_finite = True
for o in sorted(bpy.context.scene.objects, key=lambda x: x.name):
    if o.type == "EMPTY" and o.name.startswith("SOCKET_"):
        loc = [round(float(v), 6) for v in o.matrix_world.translation]
        rot = [round(math.degrees(float(a)), 3) for a in o.matrix_world.to_euler()]
        sockets.append(dict(name=o.name, location_m=loc, rotation_deg=rot))
    elif o.type == "MESH":
        m = o.data
        m.calc_loop_triangles()
        coords = [o.matrix_world @ v.co for v in m.vertices]
        finite = all(math.isfinite(c.x) and math.isfinite(c.y) and math.isfinite(c.z) for c in coords)
        all_finite = all_finite and finite
        lo = [min(c[k] for c in coords) for k in range(3)] if coords else [0, 0, 0]
        hi = [max(c[k] for c in coords) for k in range(3)] if coords else [0, 0, 0]
        dims = [round(hi[k] - lo[k], 6) for k in range(3)]
        meshes.append(dict(
            name=o.name,
            vertices=len(m.vertices),
            triangles=len(m.loop_triangles),
            dimensions_m=dims,
            bounds_min_m=[round(x, 6) for x in lo],
            bounds_max_m=[round(x, 6) for x in hi],
            scale=[round(float(x), 6) for x in o.scale],
            finite=finite,
        ))

passed = bool(meshes) and all_finite and all(r["triangles"] > 0 for r in meshes)
report = dict(
    contract="peri.cad.source_hygiene.v0.1",
    source=str(source.resolve()),
    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    mesh_count=len(meshes),
    total_triangles=sum(r["triangles"] for r in meshes),
    socket_count=len(sockets),
    meshes=meshes,
    sockets=sockets,
    pass_=passed,
    units="m",
)
out_json.parent.mkdir(parents=True, exist_ok=True)
out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(dict(mesh_count=len(meshes), total_triangles=report["total_triangles"], socket_count=len(sockets), pass_=passed)))
assert passed, "source hygiene check failed"
"""


def resolve_blender(explicit: str | None) -> str:
    if explicit and Path(explicit).is_file():
        return str(Path(explicit).resolve())
    found = shutil.which("blender")
    if found:
        return found
    if Path(DEFAULT_BLENDER).is_file():
        return DEFAULT_BLENDER
    raise FileNotFoundError("Blender 5.2 executable not found")


def run_pipeline(args) -> int:
    mode = "hybrid-pack" if args.mode == "blender-exterior" else args.mode
    blender = resolve_blender(args.blender)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config_path = args.config.resolve()
    cfg = read_json(config_path)

    input_files = [config_path]
    if mode == "cad-prop":
        if not args.recipe:
            raise ValueError("--recipe is required in --mode cad-prop")
        recipe_path = args.recipe.resolve()
        input_files.append(recipe_path)
    else:
        if not args.blend:
            raise ValueError("--blend is required in --mode hybrid-pack / blender-exterior")
        blend_path = args.blend.resolve()
        input_files.append(blend_path)

    ref_color_cfg = args.ref_color_config.resolve() if args.ref_color_config else None
    ref_source = args.ref_source.resolve() if args.ref_source else None
    detail_budget_cfg = args.detail_budget.resolve() if args.detail_budget else None
    spec_path = args.spec.resolve() if args.spec else None
    markings_cfg = args.markings.resolve() if args.markings else None
    for opt_p in (ref_color_cfg, detail_budget_cfg, spec_path, markings_cfg):
        if opt_p:
            input_files.append(opt_p)

    input_hashes = {str(p): sha256_file(p) for p in input_files}
    start = time.perf_counter()
    stages = []
    report = dict(
        contract="peri.cad.reference_part_pipeline.v0.1",
        mode=mode,
        asset_label=args.label or out.name,
        intended_use="Stage 1 isolated visual game-asset preparation; no production promotion or Unreal import.",
        resolution=args.resolution,
        inputs=input_hashes,
        stages=stages,
        lifecycle_status="Generated",
        visual_review="PENDING_MANUAL_INSPECTION",
        engine_import="NOT_PERFORMED",
        production_approval="NOT_APPROVED",
        pass_=False,
        limitations=(
            "Automated geometric, UV, LOD, and texture receipts do not replace human visual inspection. "
            "cad_strategy_compare.py compares CAD-only receipts and is not a cross-tool strategy selector."
        ),
    )

    def save():
        report["elapsed_s"] = round(time.perf_counter() - start, 3)
        (out / "pipeline_result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    def bcmd(script_path: Path, *script_args):
        return [blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(script_path), "--", *[str(a) for a in script_args]]

    def run_stage(name: str, cmd: list[str], receipt: Path, pass_keys=("pass_", "pass"), timeout: int = 360):
        t0 = time.perf_counter()
        row = dict(name=name, pass_=False)
        stages.append(row)
        try:
            with (out / f"{name}.log").open("w", encoding="utf-8") as logf:
                proc = subprocess.run([str(x) for x in cmd], cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT, timeout=timeout)
            row["exit_code"] = proc.returncode
            if proc.returncode != 0:
                raise RuntimeError(f"stage {name} exited with code {proc.returncode}")
            if not receipt.is_file():
                raise RuntimeError(f"stage {name} missing receipt {receipt}")
            r = read_json(receipt)
            ok = any(r.get(k) is True for k in pass_keys)
            if not ok:
                raise RuntimeError(f"stage {name} receipt reported failure")
            row["receipt"] = str(receipt.relative_to(out))
            row["receipt_sha256"] = sha256_file(receipt)
            row["pass_"] = True
            return r
        except Exception as e:
            row["error"] = str(e)
            raise
        finally:
            row["elapsed_s"] = round(time.perf_counter() - t0, 3)
            save()

    try:
        # Stage 01: Source acquisition / CAD bridge / hygiene audit
        cad_dir = None
        if mode == "cad-prop":
            cad_raw = out / "01a_cad_features"
            run_stage(
                "01a_cad_features",
                [sys.executable, str(ROOT / "cad_features.py"), str(recipe_path), "--out", str(cad_raw), "--require-no-interference"],
                cad_raw / "result.json",
            )
            cad_tess = out / "01b_tessellation"
            run_stage(
                "01b_tessellation",
                [sys.executable, str(ROOT / "cad_tessellation.py"), str(cad_raw), "--out", str(cad_tess)],
                cad_tess / "result.json",
            )
            audit_json = out / "01c_surface_audit.json"
            run_stage(
                "01c_surface_audit",
                [sys.executable, str(ROOT / "cad_surface_audit.py"), "audit", str(cad_tess), "--out", str(audit_json)],
                audit_json,
            )
            bridge_dir = out / "01d_blender_bridge"
            run_stage(
                "01d_blender_bridge",
                bcmd(ROOT / "cad_blender_bridge.py", cad_tess, bridge_dir),
                bridge_dir / "bridge_result.json",
            )
            source_blend = bridge_dir / "asset.blend"
            cad_dir = cad_tess
        else:
            hygiene_script = out / "_source_hygiene.py"
            hygiene_script.write_text(HYGIENE_BLENDER_SCRIPT, encoding="utf-8")
            hygiene_receipt = out / "01_source_hygiene" / "result.json"
            run_stage(
                "01_source_hygiene",
                bcmd(hygiene_script, blend_path, hygiene_receipt),
                hygiene_receipt,
            )
            source_blend = blend_path

        # Stage 02: Per-part UV preparation
        uv_dir = out / "02_uv"
        run_stage("02_uv", bcmd(ROOT / "cad_uv_prepare.py", source_blend, uv_dir), uv_dir / "uv_result.json")

        # Stage 03: Shared UV atlas, authored tags, independent LODs, convex/AABB proxies
        gp_dir = out / "03_gameprep"
        run_stage("03_gameprep", bcmd(ROOT / "cad_gameprep.py", uv_dir / "asset_uv.blend", gp_dir, config_path), gp_dir / "result.json")

        # Stage 04-05: 6-view silhouette LOD evaluation and guarded selection
        lod_q_dir = out / "04_lod_quality"
        run_stage("04_lod_quality", bcmd(ROOT / "cad_lod_quality.py", gp_dir, lod_q_dir), lod_q_dir / "result.json")
        lod_s_dir = out / "05_lod_select"
        run_stage("05_lod_select", bcmd(ROOT / "cad_lod_select.py", gp_dir, lod_q_dir, lod_s_dir), lod_s_dir / "result.json")

        # Stage 06: Optional reference color calibration
        ref_color_out = None
        if ref_color_cfg and ref_source:
            ref_color_out = out / "06_ref_color" / "result.json"
            ref_color_out.parent.mkdir(parents=True, exist_ok=True)
            run_stage(
                "06_ref_color",
                [sys.executable, str(ROOT / "cad_reference_color.py"), str(ref_color_cfg), "--source", str(ref_source), "--out", str(ref_color_out)],
                ref_color_out,
            )

        # Stage 07: Base PBR material bake (supports 1K or 2K)
        bake_dir = out / "07_bake"
        bake_args = [gp_dir / "atlas.blend", bake_dir]
        if ref_color_out:
            bake_args.append(ref_color_out)
        bake_args.extend(["--resolution", str(args.resolution)])
        run_stage("07_bake", bcmd(ROOT / "cad_material_bake.py", *bake_args), bake_dir / "result.json", timeout=600)

        # Stage 08: World-space AO & convex/concave geometry fields
        geo_dir = out / "08_geometry_maps"
        run_stage(
            "08_geometry_maps",
            bcmd(ROOT / "cad_geometry_maps.py", gp_dir / "atlas.blend", geo_dir, "--resolution", str(args.resolution)),
            geo_dir / "result.json",
            timeout=600,
        )

        # Stage 09: Manufacturing-aware PBR finish
        finish_dir = out / "09_finish"
        tags_path = out / "_material_tags.json"
        tags_path.write_text(json.dumps(dict(materials=cfg["materials"]), indent=2), encoding="utf-8")
        finish_cmd = [sys.executable, str(ROOT / "cad_material_finish.py"), str(bake_dir), str(geo_dir), "--tags", str(tags_path), "--out", str(finish_dir)]
        if markings_cfg:
            finish_cmd.extend(["--markings", str(markings_cfg)])
        run_stage(
            "09_finish",
            finish_cmd,
            finish_dir / "result.json",
            timeout=300,
        )

        # Stage 10: Fixed Blender 5.2 A/B studio render
        ab_dir = out / "10_ab_render"
        run_stage(
            "10_ab_render",
            bcmd(ROOT / "cad_material_ab_render.py", gp_dir / "atlas.blend", bake_dir, finish_dir, ab_dir),
            ab_dir / "result.json",
            timeout=300,
        )

        # Stage 11: Optional collision box decomposition (cad-prop) & optional detail budget
        if mode == "cad-prop" and cad_dir is not None:
            col_dir = out / "11a_box_collision"
            run_stage(
                "11a_box_collision",
                [sys.executable, str(ROOT / "cad_box_decomposition.py"), str(cad_dir), "--budget", "4", "--out", str(col_dir)],
                col_dir / "result.json",
            )
        if detail_budget_cfg:
            db_out = out / "11b_detail_budget" / "result.json"
            db_out.parent.mkdir(parents=True, exist_ok=True)
            run_stage(
                "11b_detail_budget",
                [sys.executable, str(ROOT / "cad_detail_budget.py"), str(detail_budget_cfg), "--out", str(db_out)],
                db_out,
            )

        # Stage 12: Emit cad_asset_quality-compatible prepare receipt & run cad_asset_quality.py
        prep_dir = out / "12_prepare_summary"
        prep_dir.mkdir(parents=True, exist_ok=True)
        prep_receipt = prep_dir / "result.json"
        prep_stages = [dict(name=s["name"], pass_=s["pass_"], elapsed_s=s["elapsed_s"]) for s in stages]
        prep_receipt.write_text(
            json.dumps(
                dict(
                    contract="peri.cad.asset_prepare_summary.v0.1",
                    mode=mode,
                    stages=prep_stages,
                    pass_=all(s["pass_"] for s in prep_stages),
                ),
                indent=2,
            ),
            encoding="utf-8",
        )

        quality_json = out / "13_quality_report.json"
        run_stage(
            "13_quality",
            [
                sys.executable,
                str(ROOT / "cad_asset_quality.py"),
                "--geometry", str(geo_dir),
                "--finish", str(finish_dir),
                "--lod", str(lod_s_dir),
                "--prepare", str(prep_dir),
                "--out", str(quality_json),
            ],
            quality_json,
        )

        # Stage 14: Neutral-gray multi-view inspection sheets
        mv_dir = out / "14_multiview"
        mv_args = [gp_dir / "atlas.blend", mv_dir, "--modes", args.multiview_modes, "--textures", finish_dir]
        if spec_path:
            mv_args.extend(["--spec", spec_path])
        run_stage(
            "14_multiview",
            bcmd(ROOT / "cad_multiview_sheet.py", *mv_args),
            mv_dir / "multiview_result.json",
            timeout=480,
        )

        # Verify inputs remained immutable throughout run
        if any(sha256_file(Path(k)) != v for k, v in input_hashes.items()):
            raise RuntimeError("input file mutated during pipeline run")

        report["lifecycle_status"] = "Game-Prepared (Pending Visual Review)"
        report["outputs"] = {
            "uv_blend": str((uv_dir / "asset_uv.blend").relative_to(out)),
            "atlas_blend": str((gp_dir / "atlas.blend").relative_to(out)),
            "selected_lod_glb": str((lod_s_dir / "asset_lod.glb").relative_to(out)),
            "baked_glb": str((bake_dir / "asset_baked.glb").relative_to(out)),
            "finish_dir": str(finish_dir.relative_to(out)),
            "ab_comparison_png": str((ab_dir / "comparison.png").relative_to(out)),
            "quality_report": str(quality_json.relative_to(out)),
            "multiview_dir": str(mv_dir.relative_to(out)),
        }
        report["pass_"] = True
    except Exception as e:
        report["error"] = str(e)
    finally:
        save()

    print(json.dumps(dict(
        passed=report["pass_"],
        mode=mode,
        stages=len(stages),
        passed_stages=sum(1 for s in stages if s["pass_"]),
        elapsed_s=report["elapsed_s"],
        error=report.get("error"),
    )))
    return 0 if report["pass_"] else 1


def main():
    p = argparse.ArgumentParser(description="Stage 1 reference-to-part CAD/Hybrid asset preparation runner.")
    p.add_argument("--mode", choices=("cad-prop", "hybrid-pack", "blender-exterior"), required=True)
    p.add_argument("--recipe", type=Path, help="CadQuery/OCCT feature recipe JSON (for --mode cad-prop)")
    p.add_argument("--blend", type=Path, help="Source .blend in meters (for --mode hybrid-pack / blender-exterior)")
    p.add_argument("--config", type=Path, required=True, help="GamePrep config JSON (materials, lod_ratios, lod_max_bounds_error_m)")
    p.add_argument("--out", type=Path, required=True, help="Fresh unique output directory")
    p.add_argument("--label", type=str, default="", help="Human-readable asset label")
    p.add_argument("--resolution", type=int, default=1024, help="Texture map resolution (512..2048)")
    p.add_argument("--ref-source", type=Path, help="Reference image directory for cad_reference_color.py")
    p.add_argument("--ref-color-config", type=Path, help="Reference color patch config JSON")
    p.add_argument("--detail-budget", type=Path, help="Detail budget config JSON")
    p.add_argument("--markings", type=Path, help="Optional world-space stamped markings config JSON")
    p.add_argument("--spec", type=Path, help="Optional part spec JSON for exploded/macro multiview")
    p.add_argument("--multiview-modes", default="clay,wireframe,textured", help="Comma-separated modes for cad_multiview_sheet.py")
    p.add_argument("--blender", type=str, default=None, help="Explicit path to blender.exe")
    return run_pipeline(p.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
