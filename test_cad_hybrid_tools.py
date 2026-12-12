"""Regression tests for CAD & Asset Tools v1.0 reusable hybrid capabilities."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cad_component_library as comp_lib
import cad_hybrid_interop as interop
import cad_quality_validator as qval
import cad_strategy_selector as selector
import cad_unreal_prepare as ueprep
import cad_visual_compare as vcmp


class HybridAssetToolsTests(unittest.TestCase):
    def test_01_strategy_selector_by_visual_characteristics(self):
        plan = selector.plan_assembly_strategies({
            "asset_id": "test_multi_prop",
            "asset_category": "industrial",
            "components": [
                {"name": "housing", "form_class": "prismatic", "precision_edges": True},
                {"name": "cast_grip", "form_class": "cast_organic", "smooth_organic_transitions": True},
                {"name": "eroded_base", "form_class": "eroded_volumetric", "volumetric_erosion": True},
                {"name": "fine_knurl", "form_class": "micro_relief", "silhouette_impact": "low", "viewing_distance_m": 2.0, "separable": False},
            ],
        })
        by_name = {d["component"]: d["primary_strategy"] for d in plan["decisions"]}
        self.assertEqual(by_name["housing"], "cad_occt")
        self.assertEqual(by_name["cast_grip"], "blender_subdiv")
        self.assertEqual(by_name["eroded_base"], "sdf_voxel")
        self.assertEqual(by_name["fine_knurl"], "normal_height_detail")
        self.assertTrue(plan["hybrid_recommended"])

    def test_02_cross_backend_pareto_and_hash_guard(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            r1 = p / "r1.json"
            r2 = p / "r2.json"
            r1.write_text(json.dumps({"target_sha256": "abc123", "pass_": True, "elapsed_s": 4.0, "triangles": 2400, "silhouette_iou": 0.96, "shading_defects": 0}), encoding="utf-8")
            r2.write_text(json.dumps({"target_sha256": "abc123", "pass_": True, "elapsed_s": 8.0, "triangles": 5200, "silhouette_iou": 0.94, "shading_defects": 1}), encoding="utf-8")
            res = selector.compare_backend_runs({
                "target_sha256": "abc123",
                "runs": [
                    {"name": "cad_candidate", "backend": "cad_occt", "receipt": str(r1)},
                    {"name": "subdiv_candidate", "backend": "blender_subdiv", "receipt": str(r2)},
                ],
            })
            self.assertEqual(res["pareto_front"], ["cad_candidate"])
            self.assertEqual(res["artistic_approval"], "PENDING_VISUAL_REVIEW")

            # Mismatched target hash must fail closed
            r3 = p / "r3.json"
            r3.write_text(json.dumps({"target_sha256": "WRONG", "pass_": True}), encoding="utf-8")
            with self.assertRaises(ValueError):
                selector.compare_backend_runs({
                    "target_sha256": "abc123",
                    "runs": [{"name": "bad", "backend": "sdf_voxel", "receipt": str(r3)}],
                })

    def test_03_component_library_nondestructive_and_locked_guard(self):
        spec = {
            "asset_id": "test_lock",
            "components": [
                {"id": "body", "library_ref": "ind_flanged_enclosure", "locked": True},
                {"id": "fins", "library_ref": "ind_cooling_fins", "params": {"fin_count": 5}},
            ],
        }
        # Locked component must refuse modification
        with self.assertRaises(PermissionError):
            comp_lib.apply_nondestructive_edit(spec, [{"component_id": "body", "action": "override_params", "params": {"width_mm": 300.0}}])

        # Unlocked edit preserves locked sibling hash identically
        res = comp_lib.apply_nondestructive_edit(spec, [{"component_id": "fins", "action": "override_params", "params": {"fin_count": 9}}])
        self.assertEqual(res["changed_components"], ["fins"])
        self.assertEqual(res["preserved_components"], ["body"])
        self.assertEqual(res["before_hashes"]["body"], res["after_hashes"]["body"])

    def test_04_reference_manifest_coverage_validation(self):
        with tempfile.TemporaryDirectory() as td:
            out_m = Path(td) / "ref.json"
            m = vcmp.build_reference_manifest({
                "asset_id": "test_ref",
                "references": [],
                "coverage_matrix": [
                    {"view_or_feature": "Front", "reference_ids": [], "status": "INFERRED", "notes": "No photo"},
                ],
            }, out_m)
            self.assertTrue(m["has_unobserved_inferred"])
            with self.assertRaises(ValueError):
                vcmp.build_reference_manifest({
                    "asset_id": "bad",
                    "coverage_matrix": [{"view_or_feature": "Front", "status": "GUESSED"}],
                }, out_m)

    def test_05_hybrid_interop_cache_and_ue_prepare_validate(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache = root / "cache"
            spec_p = root / "spec.json"
            spec_p.write_text(json.dumps({
                "asset_id": "SmokePlanter",
                "asset_category": "environmental",
                "components": [
                    {"id": "stone_body", "library_ref": "env_eroded_stone_planter", "params": {"voxel_res": 28}},
                    {"id": "bronze_collar", "library_ref": "env_bronze_rim_collar"},
                    {"id": "fastener", "library_ref": "ind_hex_fastener", "location_m": [0.23, 0.0, 0.43]},
                ],
                "sockets": [{"name": "SOCKET_Top", "location_m": [0.0, 0.0, 0.44]}],
            }), encoding="utf-8")

            # First build: cache misses
            r1 = interop.build_hybrid_assembly(spec_p, root / "b1", cache_dir=cache)
            self.assertTrue(r1["pass_"])
            self.assertEqual(set(r1["backends_used"]), {"cad_occt", "sdf_voxel", "blender_procedural"})
            self.assertEqual(r1["cache_hits"], 0)
            self.assertEqual(r1["cache_misses"], 2)

            # Second identical build: 100% cache hits on OCCT + SDF!
            r2 = interop.build_hybrid_assembly(spec_p, root / "b2", cache_dir=cache)
            self.assertTrue(r2["pass_"])
            self.assertEqual(r2["cache_hits"], 2)
            self.assertEqual(r2["cache_misses"], 0)

            # Unreal prepare + 5-gate quality validator
            ue = ueprep.prepare_for_unreal(Path(r1["outputs"]["blend"]["path"]), root / "ue", asset_id="SmokePlanter")
            self.assertTrue(ue["pass_"])
            self.assertEqual(len(ue["lods"]), 3)
            self.assertGreaterEqual(ue["ucx_count"], 1)
            self.assertEqual(ue["socket_count"], 1)

            qa = qval.validate_blend(
                Path(ue["outputs"]["prepared_blend"]["path"]),
                root / "qa.json",
                unreal_manifest=root / "ue" / "unreal_prepare_manifest.json",
            )
            self.assertTrue(qa["pass_"])
            self.assertEqual(qa["summary"]["non_manifold_edges"], 0)
            self.assertTrue(all(p["border_margin_px"] >= 1.0 for p in qa["gates"]["uv_quality"]["parts"]))
            self.assertEqual(qa["artistic_approval"], "PENDING_VISUAL_REVIEW")
            self.assertTrue(all(g["pass_"] for g in qa["gates"].values()))

    def test_06_strict_schema_guards_from_independent_review(self):
        # Unknown keys on component must fail closed (no silent dummy placeholder cubes!)
        with self.assertRaises(ValueError):
            comp_lib.resolve_component({"id": "bad_part", "component": "ind_hex_fastener", "location": [0, 0, 0]})
        # Unknown form_class must fail closed (no silent defaulting!)
        with self.assertRaises(ValueError):
            selector.recommend_component_strategy({"name": "x", "form_class": "unsupported_shape"})


if __name__ == "__main__":
    unittest.main()
