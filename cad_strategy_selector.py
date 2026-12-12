"""Visual-Characteristics Modeling Strategy Selector & Cross-Backend Comparator.

Implements RUN-001 Section 4 ("Select tools by the visual task") as a reusable Asset Studio
capability rather than a CAD-only receipt comparator:
  1. `recommend_component_strategy(component_desc)` evaluates a component's visible form traits
     (planar/cylindrical precision, smooth cast/molded curvature, repeated arrays, organic/eroded
     volumetric form, viewing distance, silhouette impact, and animation/separability) and returns
     a ranked primary + fallback backend (`cad_occt`, `blender_subdiv`, `blender_procedural`,
     `sdf_voxel`, `normal_height_detail`) with explicit engineering/artistic rationale.
  2. `plan_assembly_strategies(spec)` classifies every component in an asset plan and emits a
     machine-readable strategy plan JSON (`peri.cad.strategy_plan.v1`).
  3. `compare_backend_runs(config)` compares receipts across heterogeneous backends (CAD OCCT,
     Blender Subdiv, Blender Procedural, SDF/Voxel) on the SAME visual target (verifying matching
     target hashes) and computes a multi-objective Pareto front without collapsing visual quality
     into a single arbitrary number.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

CONTRACT_PLAN = "peri.cad.strategy_plan.v1"
CONTRACT_COMPARE = "peri.cad.cross_backend_compare.v1"

BACKENDS = (
    "cad_occt",
    "blender_subdiv",
    "blender_procedural",
    "sdf_voxel",
    "normal_height_detail",
)


ALLOWED_FORM_CLASSES = frozenset({
    "prismatic",
    "cylindrical_turned",
    "cast_organic",
    "contoured_shell",
    "eroded_volumetric",
    "repeated_ornament",
    "micro_relief",
    "timber_framing",
    "fabric_soft",
})


def recommend_component_strategy(comp: Dict[str, Any]) -> Dict[str, Any]:
    """Select primary and fallback modeling strategy from visual characteristics."""
    name = str(comp.get("name", "unnamed_component"))
    form = str(comp.get("form_class", "prismatic")).lower()
    if form not in ALLOWED_FORM_CLASSES:
        raise ValueError(f"Unknown form_class '{form}' on component '{name}'. Allowed: {sorted(ALLOWED_FORM_CLASSES)}")
    # Supported form_class values:
    # prismatic, cylindrical_turned, cast_organic, contoured_shell, eroded_volumetric,
    # repeated_ornament, micro_relief, timber_framing, fabric_soft
    precision_edges = bool(comp.get("precision_edges", form in ("prismatic", "cylindrical_turned")))
    smooth_organic = bool(comp.get("smooth_organic_transitions", form in ("cast_organic", "contoured_shell", "fabric_soft")))
    volumetric_erosion = bool(comp.get("volumetric_erosion", form == "eroded_volumetric"))
    repeated_pattern = bool(comp.get("repeated_pattern", form == "repeated_ornament"))
    silhouette_impact = str(comp.get("silhouette_impact", "high")).lower()  # high, medium, low
    viewing_distance_m = float(comp.get("viewing_distance_m", 1.2))
    needs_parametric_revision = bool(comp.get("parametric_revision", precision_edges))
    separable = bool(comp.get("separable", True))

    scores: Dict[str, float] = {b: 0.0 for b in BACKENDS}
    reasons: Dict[str, List[str]] = {b: [] for b in BACKENDS}

    # 1. Surface micro-relief that does not break silhouette at gameplay distance
    if form == "micro_relief" or (silhouette_impact == "low" and viewing_distance_m >= 1.5 and not separable):
        scores["normal_height_detail"] += 5.0
        reasons["normal_height_detail"].append(
            f"Low silhouette impact at {viewing_distance_m:.2f}m viewing distance; normal/height map avoids wasted triangles."
        )

    # 2. CAD / OCCT strengths: planar/cylindrical precision, controlled fillets/booleans, parametric revisions
    if form in ("prismatic", "cylindrical_turned") and precision_edges:
        scores["cad_occt"] += 4.2
        reasons["cad_occt"].append("Exact planar/cylindrical BREP booleans, fillets, and chamfers.")
    if needs_parametric_revision and not volumetric_erosion and not smooth_organic:
        scores["cad_occt"] += 1.6
        reasons["cad_occt"].append("Parametric BREP dimensions support clean scoped revisions.")
    if form == "repeated_ornament" and precision_edges:
        scores["cad_occt"] += 2.2
        reasons["cad_occt"].append("Exact patterned pockets/ribs via OCCT arrays.")

    # 3. Blender Subdivision strengths: smooth cast, molded, or ergonomically contoured shells
    if form in ("cast_organic", "contoured_shell", "fabric_soft") or smooth_organic:
        scores["blender_subdiv"] += 4.5
        reasons["blender_subdiv"].append("Smooth G2-like surface flow and controlled crease transitions for cast/molded/contoured forms.")
    if not precision_edges and not volumetric_erosion:
        scores["blender_subdiv"] += 1.0
        reasons["blender_subdiv"].append("Direct game-friendly quad topology with non-destructive Subsurf level control.")

    # 4. Blender Procedural strengths: repeated elements, architectural timber/beams, turned spindles, hardware
    if form in ("timber_framing", "repeated_ornament", "cylindrical_turned") or repeated_pattern:
        scores["blender_procedural"] += 3.8
        reasons["blender_procedural"].append("Fast repeatable BMesh/modifier generation with clean quad UVs and low poly overhead.")
    if not volumetric_erosion:
        scores["blender_procedural"] += 1.2
        reasons["blender_procedural"].append("Zero CAD-tessellation cleanup; direct meter-scale Blender mesh.")

    # 5. SDF / Voxel strengths: irregular volumetric forms, erosion, organic rock/stone, smooth multi-primitive blending
    if form == "eroded_volumetric" or volumetric_erosion:
        scores["sdf_voxel"] += 5.2
        reasons["sdf_voxel"].append("Smooth volumetric boolean blending and natural erosion/chipping without boolean self-intersection.")
    if form == "cast_organic" and not precision_edges:
        scores["sdf_voxel"] += 2.6
        reasons["sdf_voxel"].append("Viable volumetric smooth-union fallback for complex cast transitions.")

    ranked = sorted(BACKENDS, key=lambda b: (-scores[b], b))
    primary = ranked[0]
    fallback = ranked[1]

    return {
        "component": name,
        "form_class": form,
        "primary_strategy": primary,
        "fallback_strategy": fallback,
        "scores": {k: round(v, 2) for k, v in scores.items()},
        "rationale": reasons[primary] or [f"Defaulted to {primary} based on balanced visual characteristics."],
        "fallback_rationale": reasons[fallback] or [f"Secondary viable option: {fallback}."],
        "separable": separable,
        "viewing_distance_m": viewing_distance_m,
        "silhouette_impact": silhouette_impact,
    }


def plan_assembly_strategies(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Generate a full per-component strategy plan for an asset."""
    comps = spec.get("components") or []
    decisions = [recommend_component_strategy(c) for c in comps]
    counts: Dict[str, int] = {}
    for d in decisions:
        p = d["primary_strategy"]
        counts[p] = counts.get(p, 0) + 1
    return {
        "contract": CONTRACT_PLAN,
        "asset_id": str(spec.get("asset_id", "unnamed_asset")),
        "asset_category": str(spec.get("asset_category", "general")),
        "component_count": len(decisions),
        "backend_distribution": counts,
        "hybrid_recommended": len(counts) > 1,
        "decisions": decisions,
        "note": "Strategy recommendations are advisory based on visible characteristics; verify with clay renders before committing expensive detail.",
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_backend_runs(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Compare receipts from multiple modeling backends on the same target visual specification."""
    target_hash = cfg.get("target_sha256")
    if not target_hash and cfg.get("target_file"):
        target_hash = _sha256_file(Path(cfg["target_file"]))

    rows: List[Dict[str, Any]] = []
    for run in cfg.get("runs", []):
        rpath = Path(run["receipt"])
        rec = json.loads(rpath.read_text(encoding="utf-8-sig"))
        rec_target = rec.get("target_sha256")
        if target_hash and rec_target and rec_target != target_hash:
            raise ValueError(f"Target hash mismatch for candidate '{run['name']}': {rec_target} != {target_hash}")

        row = {
            "name": run["name"],
            "backend": run.get("backend", rec.get("backend", "unknown")),
            "passed": bool(rec.get("pass_", False)),
            "elapsed_s": float(rec.get("elapsed_s", 0.0)),
            "triangles": int(rec.get("total_triangles", rec.get("triangles", 0))),
            "silhouette_iou": float(rec.get("mean_iou", rec.get("silhouette_iou", 0.0))),
            "uv_distortion_mean": float(rec.get("uv_distortion_mean", 1.0)),
            "shading_defects": int(rec.get("shading_defects", 0)),
            "receipt": str(rpath),
        }
        rows.append(row)

    valid = [r for r in rows if r["passed"]]

    def _dominates(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
        better_or_eq = (
            a["silhouette_iou"] >= b["silhouette_iou"]
            and a["triangles"] <= b["triangles"]
            and a["elapsed_s"] <= b["elapsed_s"]
            and a["shading_defects"] <= b["shading_defects"]
        )
        strictly_better = (
            a["silhouette_iou"] > b["silhouette_iou"]
            or a["triangles"] < b["triangles"]
            or a["elapsed_s"] < b["elapsed_s"]
            or a["shading_defects"] < b["shading_defects"]
        )
        return better_or_eq and strictly_better

    pareto = [a["name"] for a in valid if not any(_dominates(b, a) for b in valid if b is not a)]
    return {
        "contract": CONTRACT_COMPARE,
        "target_sha256": target_hash,
        "candidate_count": len(rows),
        "rows": rows,
        "pareto_front": pareto,
        "artistic_approval": "PENDING_VISUAL_REVIEW",
        "limitations": "Multi-objective Pareto comparison across backends; never substitutes for human/agent visual inspection of clay and textured views.",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Visual-Characteristics Modeling Strategy Selector & Cross-Backend Comparator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Select modeling strategies for each component in a JSON spec")
    p_plan.add_argument("spec", type=Path)
    p_plan.add_argument("--out", type=Path, required=True)

    p_cmp = sub.add_parser("compare", help="Compare receipts across heterogeneous modeling backends")
    p_cmp.add_argument("config", type=Path)
    p_cmp.add_argument("--out", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "plan":
        res = plan_assembly_strategies(json.loads(args.spec.read_text(encoding="utf-8-sig")))
    else:
        res = compare_backend_runs(json.loads(args.config.read_text(encoding="utf-8-sig")))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({"contract": res["contract"], "out": str(args.out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
