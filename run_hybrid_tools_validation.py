"""End-to-End 4-Domain Validation Suite for CAD & Asset Tools v1.0.

Exercises all 7 new reusable Asset Studio capabilities across 4 representative nonfunctional
game-art asset classes:
  1. Architectural : `arch_nordic_bracket` (CAD OCCT + Blender Procedural + Reusable Fasteners)
  2. Industrial    : `ind_junction_enclosure` (CAD OCCT + Blender Subdiv + Procedural + Defect Revision Loop)
  3. Furniture     : `furn_workshop_chair` (Blender Subdiv + Blender Procedural Lathe)
  4. Environmental : `env_coastal_planter` (Volumetric SDF/Voxel Surface Nets + CAD OCCT Bronze Collar)

Outputs isolated evidence under `runs/hybrid_tools_v1_validation/` with strategy plans,
reference manifests, multi-backend assemblies, 5-gate quality reports, UE 5.9 FBX/LOD/UCX
packages, multi-environment comparison boards, and cached defect-driven revision receipts.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cad_defect_revision as defect_rev
import cad_hybrid_interop as interop
import cad_quality_validator as qval
import cad_strategy_selector as selector
import cad_unreal_prepare as ueprep
import cad_visual_compare as vcmp

OUT_ROOT = ROOT / "runs" / "hybrid_tools_v1_validation"
CACHE_DIR = OUT_ROOT / "_component_cache"

ASSET_SPECS = [
    # 1. ARCHITECTURAL
    {
        "asset_id": "arch_nordic_bracket",
        "asset_category": "architectural",
        "strategy_inputs": [
            {"name": "cast_bracket", "form_class": "prismatic", "precision_edges": True, "viewing_distance_m": 1.2, "silhouette_impact": "high"},
            {"name": "timber_beam", "form_class": "timber_framing", "precision_edges": False, "viewing_distance_m": 1.5, "silhouette_impact": "high"},
            {"name": "mount_bolts", "form_class": "repeated_ornament", "repeated_pattern": True, "viewing_distance_m": 1.2, "silhouette_impact": "medium"},
        ],
        "components": [
            {"id": "cast_bracket", "library_ref": "arch_cast_iron_bracket", "locked": True, "location_m": [0.0, 0.0, 0.0]},
            {"id": "timber_beam", "library_ref": "arch_chamfered_timber_beam", "location_m": [0.0, 0.14, 0.26], "rotation_deg": [0.0, 0.0, 0.0]},
            {"id": "bolt_upper", "library_ref": "ind_hex_fastener", "location_m": [0.0, 0.011, 0.21], "rotation_deg": [-90.0, 0.0, 0.0]},
            {"id": "bolt_lower", "library_ref": "ind_hex_fastener", "location_m": [0.0, 0.011, 0.06], "rotation_deg": [-90.0, 0.0, 0.0]},
        ],
        "sockets": [{"name": "SOCKET_WallMount", "location_m": [0.0, 0.0, 0.13], "rotation_deg": [0.0, 0.0, 0.0]}],
    },
    # 2. INDUSTRIAL
    {
        "asset_id": "ind_junction_enclosure",
        "asset_category": "industrial",
        "strategy_inputs": [
            {"name": "enclosure_shell", "form_class": "prismatic", "precision_edges": True, "viewing_distance_m": 1.0, "silhouette_impact": "high"},
            {"name": "cooling_fins", "form_class": "repeated_ornament", "precision_edges": True, "repeated_pattern": True, "viewing_distance_m": 1.0, "silhouette_impact": "high"},
            {"name": "pull_handle", "form_class": "cast_organic", "smooth_organic_transitions": True, "viewing_distance_m": 0.9, "silhouette_impact": "high"},
            {"name": "lid_bolts", "form_class": "repeated_ornament", "repeated_pattern": True, "viewing_distance_m": 1.0, "silhouette_impact": "medium"},
        ],
        "components": [
            {"id": "enclosure_shell", "library_ref": "ind_flanged_enclosure", "locked": True, "location_m": [0.0, 0.0, 0.0]},
            {"id": "cooling_fins", "library_ref": "ind_cooling_fins", "location_m": [0.0, 0.0, 0.28], "params": {"fin_count": 7, "fin_height_mm": 16.0}},
            {"id": "pull_handle", "library_ref": "ind_cast_pull_handle", "location_m": [0.0, -0.052, 0.14], "params": {"span_m": 0.13, "projection_m": 0.038}},
            {"id": "bolt_tl", "library_ref": "ind_hex_fastener", "location_m": [-0.075, -0.054, 0.235], "rotation_deg": [90.0, 0.0, 0.0]},
            {"id": "bolt_tr", "library_ref": "ind_hex_fastener", "location_m": [0.075, -0.054, 0.235], "rotation_deg": [90.0, 0.0, 0.0]},
            {"id": "bolt_bl", "library_ref": "ind_hex_fastener", "location_m": [-0.075, -0.054, 0.045], "rotation_deg": [90.0, 0.0, 0.0]},
            {"id": "bolt_br", "library_ref": "ind_hex_fastener", "location_m": [0.075, -0.054, 0.045], "rotation_deg": [90.0, 0.0, 0.0]},
        ],
        "sockets": [{"name": "SOCKET_ConduitEntry", "location_m": [0.0, 0.0, 0.0], "rotation_deg": [0.0, 0.0, 0.0]}],
    },
    # 3. FURNITURE
    {
        "asset_id": "furn_workshop_chair",
        "asset_category": "furniture",
        "strategy_inputs": [
            {"name": "contoured_seat", "form_class": "contoured_shell", "smooth_organic_transitions": True, "viewing_distance_m": 1.4, "silhouette_impact": "high"},
            {"name": "backrest_rail", "form_class": "contoured_shell", "smooth_organic_transitions": True, "viewing_distance_m": 1.4, "silhouette_impact": "high"},
            {"name": "turned_legs", "form_class": "cylindrical_turned", "precision_edges": False, "repeated_pattern": True, "viewing_distance_m": 1.4, "silhouette_impact": "high"},
        ],
        "components": [
            {"id": "contoured_seat", "library_ref": "furn_contoured_seat", "location_m": [0.0, 0.0, 0.44]},
            {"id": "leg_fl", "library_ref": "furn_turned_leg", "location_m": [-0.165, -0.155, 0.0], "rotation_deg": [-4.0, 4.0, 0.0]},
            {"id": "leg_fr", "library_ref": "furn_turned_leg", "location_m": [0.165, -0.155, 0.0], "rotation_deg": [-4.0, -4.0, 0.0]},
            {"id": "leg_bl", "library_ref": "furn_turned_leg", "location_m": [-0.165, 0.155, 0.0], "rotation_deg": [4.0, 4.0, 0.0]},
            {"id": "leg_br", "library_ref": "furn_turned_leg", "location_m": [0.165, 0.155, 0.0], "rotation_deg": [4.0, -4.0, 0.0]},
            {"id": "stile_l", "library_ref": "furn_turned_leg", "location_m": [-0.17, 0.175, 0.46], "rotation_deg": [-7.0, 0.0, 0.0], "params": {"height_m": 0.36, "top_radius_m": 0.016, "bottom_radius_m": 0.018}},
            {"id": "stile_r", "library_ref": "furn_turned_leg", "location_m": [0.17, 0.175, 0.46], "rotation_deg": [-7.0, 0.0, 0.0], "params": {"height_m": 0.36, "top_radius_m": 0.016, "bottom_radius_m": 0.018}},
            {"id": "backrest_rail", "library_ref": "furn_backrest_rail", "location_m": [0.0, 0.215, 0.77], "rotation_deg": [-7.0, 0.0, 0.0]},
        ],
        "sockets": [{"name": "SOCKET_SeatCenter", "location_m": [0.0, 0.0, 0.475], "rotation_deg": [0.0, 0.0, 0.0]}],
    },
    # 4. ENVIRONMENTAL
    {
        "asset_id": "env_coastal_planter",
        "asset_category": "environmental",
        "strategy_inputs": [
            {"name": "stone_body", "form_class": "eroded_volumetric", "volumetric_erosion": True, "viewing_distance_m": 1.6, "silhouette_impact": "high"},
            {"name": "bronze_collar", "form_class": "cylindrical_turned", "precision_edges": True, "viewing_distance_m": 1.4, "silhouette_impact": "high"},
        ],
        "components": [
            {"id": "stone_body", "library_ref": "env_eroded_stone_planter", "locked": True, "location_m": [0.0, 0.0, 0.0]},
            {"id": "bronze_collar", "library_ref": "env_bronze_rim_collar", "location_m": [0.0, 0.0, 0.415]},
        ],
        "sockets": [{"name": "SOCKET_PlantCenter", "location_m": [0.0, 0.0, 0.32], "rotation_deg": [0.0, 0.0, 0.0]}],
    },
]


def main() -> int:
    t0 = time.perf_counter()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    board_rows = []

    for spec in ASSET_SPECS:
        aid = spec["asset_id"]
        adir = OUT_ROOT / aid
        adir.mkdir(parents=True, exist_ok=True)

        # 1. Strategy Selection Plan
        strat_plan = selector.plan_assembly_strategies({
            "asset_id": aid,
            "asset_category": spec["asset_category"],
            "components": spec["strategy_inputs"],
        })
        (adir / "strategy_plan.json").write_text(json.dumps(strat_plan, indent=2), encoding="utf-8")

        # 2. Reference Manifest & Coverage Matrix (explicitly labeling synthetic/nonfunctional coverage)
        vcmp.build_reference_manifest({
            "asset_id": aid,
            "references": [],
            "coverage_matrix": [
                {"view_or_feature": "Main exterior silhouette", "reference_ids": [], "status": "INFERRED", "notes": "Representative nonfunctional validation asset built from parametric design brief."},
                {"view_or_feature": "Underside / mounting rear", "reference_ids": [], "status": "INFERRED", "notes": "Simplified closed visual backing; not functional engineering."},
            ],
        }, adir / "reference_manifest.json")

        # 3. Hybrid Multi-Backend Assembly Build
        spec_p = adir / "assembly_spec.json"
        spec_p.write_text(json.dumps({
            "asset_id": aid,
            "asset_category": spec["asset_category"],
            "components": spec["components"],
            "sockets": spec["sockets"],
        }, indent=2), encoding="utf-8")
        build_rec = interop.build_hybrid_assembly(spec_p, adir / "build", cache_dir=CACHE_DIR)

        # 4. Unreal Engine 5.9 Preparation (LOD0-2, UCX, SOCKET, FBX)
        ue_rec = ueprep.prepare_for_unreal(Path(build_rec["outputs"]["blend"]["path"]), adir / "unreal_prep", asset_id=aid)

        # 5. 5-Gate Quality Validation
        qa_rec = qval.validate_blend(
            Path(ue_rec["outputs"]["prepared_blend"]["path"]),
            adir / "quality_report.json",
            unreal_manifest=adir / "unreal_prep" / "unreal_prepare_manifest.json",
        )

        # 6. Standardized Multi-Environment Visual Comparison Renders
        vcmp.render_standardized_views(
            Path(build_rec["outputs"]["blend"]["path"]),
            adir / "views",
            modes=["clay", "wireframe", "daylight", "overcast", "grazing"],
            samples=24,
        )

        board_rows.append([
            (f"{aid} — Clay", adir / "views" / "view_clay.png"),
            (f"{aid} — Wireframe", adir / "views" / "view_wireframe.png"),
            (f"{aid} — Daylight", adir / "views" / "view_daylight.png"),
            (f"{aid} — Grazing", adir / "views" / "view_grazing.png"),
        ])

        summary_rows.append({
            "asset_id": aid,
            "category": spec["asset_category"],
            "backends_used": build_rec["backends_used"],
            "hybrid_recommended": strat_plan["hybrid_recommended"],
            "total_triangles": build_rec["total_triangles"],
            "lods": [l["triangles"] for l in ue_rec["lods"]],
            "ucx_count": ue_rec["ucx_count"],
            "socket_count": ue_rec["socket_count"],
            "quality_pass": qa_rec["pass_"],
            "quality_gates": {k: v["pass_"] for k, v in qa_rec["gates"].items()},
            "elapsed_build_s": build_rec["elapsed_s"],
        })
        print(f"Validated {aid}: backends={build_rec['backends_used']} tris={build_rec['total_triangles']} qa={qa_rec['pass_']}", flush=True)

    # Stitch 4-Domain Showcase Board
    showcase_png = OUT_ROOT / "board_hybrid_4domains_showcase.png"
    vcmp.stitch_grid_sheet(
        "CAD & Asset Tools v1.0 — 4-Domain Multi-Backend Hybrid Validation Showcase",
        "CAD OCCT + Blender Subdiv + Blender Procedural + Surface Nets SDF/Voxel | Clay, Wireframe, Daylight & Grazing Studio",
        board_rows,
        showcase_png,
        cell_w=420,
        cell_h=315,
    )

    # 7. Automated Defect-Driven Revision Workflow on `ind_junction_enclosure`
    # Target: D001 — Increase cooling fin count (7 -> 11) & fin height (16mm -> 22mm) + deepen pull handle projection (38mm -> 54mm)
    # while `enclosure_shell` remains `locked: true` and hits the OCCT component cache!
    ind_dir = OUT_ROOT / "ind_junction_enclosure"
    ledger_p = ind_dir / "defect_ledger.json"
    ledger_p.write_text(json.dumps({
        "contract": "peri.cad.defect_ledger.v1",
        "asset_id": "ind_junction_enclosure",
        "defects": [
            {
                "id": "D001",
                "observation": "Top cooling fin bank reads too sparse and low-profile in hero 3/4 silhouette; front pull handle projection is slightly shallow.",
                "evidence": str(ind_dir / "views" / "view_clay.png"),
                "suspected_cause": "geometry",
                "status": "OPEN",
                "edits": [
                    {"component_id": "cooling_fins", "action": "override_params", "params": {"fin_count": 11, "fin_pitch_mm": 12.0, "fin_height_mm": 22.0}},
                    {"component_id": "pull_handle", "action": "override_params", "params": {"projection_m": 0.054, "span_m": 0.145}},
                ],
            }
        ],
    }, indent=2), encoding="utf-8")

    rev_rec = defect_rev.run_defect_revision(
        ind_dir / "assembly_spec.json",
        ind_dir,
        ledger_p,
        OUT_ROOT / "ind_junction_enclosure_rev1",
        cache_dir=CACHE_DIR,
        render_samples=24,
    )

    report = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "showcase_board": str(showcase_png),
        "assets": summary_rows,
        "defect_revision": {
            "asset_id": rev_rec["asset_id"],
            "changed_components": rev_rec["changed_components"],
            "preserved_components": rev_rec["preserved_components"],
            "cache_hits": rev_rec["cache_hits"],
            "pass_": rev_rec["pass_"],
            "clay_diff": rev_rec["clay_diff"],
            "daylight_diff": rev_rec["daylight_diff"],
        },
        "all_passed": all(r["quality_pass"] for r in summary_rows) and bool(rev_rec["pass_"]),
    }
    (OUT_ROOT / "validation_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"elapsed_s": report["elapsed_s"], "all_passed": report["all_passed"], "showcase_board": str(showcase_png)}, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
