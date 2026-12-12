"""Automated Defect-Driven Revision Workflow (RUN-001 Section 8).

Implements a repeatable, bounded revision loop driven by an explicit visual Defect Ledger:
  1. Reads a Defect Ledger JSON (`D001..Dnnn`: observation, evidence image, suspected root cause,
     and bounded component-level nondestructive edits).
  2. Applies ONLY the targeted component edits via `cad_component_library.apply_nondestructive_edit`
     (respecting `locked: true` guards so unrelated approved components are never altered!).
  3. Incrementally rebuilds via `cad_hybrid_interop.build_hybrid_assembly(..., cache_dir=...)`,
     proving cache hits on untouched CAD/SDF siblings.
  4. Runs `cad_unreal_prepare.prepare_for_unreal` + `cad_quality_validator.validate_blend` as a
     regression guard.
  5. Renders identical-camera Before vs. After + 4x Amplified Diff comparison sheets via
     `cad_visual_compare`, updates the Defect Ledger status (`FIXED` / `REGRESSION_REJECTED`),
     and writes `revision_receipt.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cad_component_library as comp_lib
import cad_hybrid_interop as interop
import cad_quality_validator as qval
import cad_unreal_prepare as ueprep
import cad_visual_compare as vcmp

CONTRACT = "peri.cad.defect_revision.v1"


def run_defect_revision(
    baseline_spec_path: Path,
    baseline_dir: Path,
    defect_ledger_path: Path,
    out_dir: Path,
    *,
    cache_dir: Path,
    render_samples: int = 24,
) -> Dict[str, Any]:
    """Execute one bounded defect-driven revision cycle and verify Before vs. After."""
    t0 = time.perf_counter()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    base_spec = json.loads(baseline_spec_path.read_text(encoding="utf-8-sig"))
    ledger = json.loads(defect_ledger_path.read_text(encoding="utf-8-sig"))
    open_defects = [d for d in ledger.get("defects", []) if d.get("status", "OPEN") == "OPEN"]
    if not open_defects:
        raise ValueError("No OPEN defects in ledger to revise")

    # Collect bounded nondestructive edits from all OPEN defects
    edits = []
    for d in open_defects:
        edits.extend(d.get("edits") or [])

    # 1. Apply nondestructive edit (enforces locked-component guard!)
    edit_res = comp_lib.apply_nondestructive_edit(base_spec, edits)
    revised_spec_path = out_dir / "revised_spec.json"
    revised_spec_path.write_text(json.dumps(edit_res["updated_spec"], indent=2), encoding="utf-8")

    # 2. Incrementally rebuild with shared component cache (untouched CAD/SDF parts hit cache!)
    build_dir = out_dir / "build"
    build_rec = interop.build_hybrid_assembly(revised_spec_path, build_dir, cache_dir=cache_dir)

    # 3. Prepare for Unreal & run 5-Gate Quality Validator regression guard
    ue_dir = out_dir / "unreal_prep"
    ue_rec = ueprep.prepare_for_unreal(Path(build_rec["outputs"]["blend"]["path"]), ue_dir, asset_id=base_spec["asset_id"])
    qa_rec = qval.validate_blend(
        Path(ue_rec["outputs"]["prepared_blend"]["path"]),
        out_dir / "quality_after.json",
        unreal_manifest=ue_dir / "unreal_prepare_manifest.json",
    )

    # 4. Render identical locked-camera views (Before vs After) WITHOUT mutating `--baseline-dir`!
    existing_before = baseline_dir / "views"
    if (existing_before / "view_clay.png").is_file() and (existing_before / "view_daylight.png").is_file():
        before_views_dir = existing_before
    else:
        before_blend = (baseline_dir / "build" / "assembly.blend") if (baseline_dir / "build" / "assembly.blend").is_file() else (baseline_dir / "assembly.blend")
        if not before_blend.is_file():
            raise FileNotFoundError(f"Could not locate baseline assembly.blend under '{baseline_dir}' (checked both direct and 'build/' layout)")
        before_views_dir = out_dir / "before_views"
        vcmp.render_standardized_views(before_blend, before_views_dir, modes=["clay", "daylight"], samples=render_samples)
    after_views_dir = out_dir / "views"
    vcmp.render_standardized_views(
        Path(build_rec["outputs"]["blend"]["path"]),
        after_views_dir,
        modes=["clay", "daylight"],
        samples=render_samples,
    )

    clay_diff = vcmp.make_before_after_diff(
        before_views_dir / "view_clay.png",
        after_views_dir / "view_clay.png",
        out_dir / "revision_before_after_clay.png",
        f"Defect Revision — {base_spec['asset_id']} (Clay Silhouette & Form Diff)",
    )
    day_diff = vcmp.make_before_after_diff(
        before_views_dir / "view_daylight.png",
        after_views_dir / "view_daylight.png",
        out_dir / "revision_before_after_daylight.png",
        f"Defect Revision — {base_spec['asset_id']} (Daylight Material & Proportion Diff)",
    )

    # 5. Update Defect Ledger statuses honestly — NEVER stamp FIXED without human/agent visual sign-off!
    gates_ok = bool(build_rec["pass_"] and ue_rec["pass_"] and qa_rec["pass_"])
    visible_change = clay_diff["pct_pixels_changed"] > 0.05 or day_diff["pct_pixels_changed"] > 0.05
    updated_defects = []
    for d in ledger.get("defects", []):
        dc = dict(d)
        if dc.get("status", "OPEN") == "OPEN":
            if gates_ok and visible_change:
                dc["status"] = "PENDING_VISUAL_REVIEW"
                dc["verification"] = {
                    "clay_diff_sheet": clay_diff["sheet"],
                    "daylight_diff_sheet": day_diff["sheet"],
                    "pct_pixels_changed_clay": clay_diff["pct_pixels_changed"],
                    "quality_gates_passed": True,
                }
            elif not gates_ok:
                dc["status"] = "REGRESSION_REJECTED"
            else:
                dc["status"] = "PARTIAL"
        updated_defects.append(dc)

    updated_ledger = dict(ledger)
    updated_ledger["defects"] = updated_defects
    updated_ledger_path = out_dir / "defect_ledger_updated.json"
    updated_ledger_path.write_text(json.dumps(updated_ledger, indent=2), encoding="utf-8")

    receipt = {
        "contract": CONTRACT,
        "asset_id": base_spec["asset_id"],
        "changed_components": edit_res["changed_components"],
        "preserved_components": edit_res["preserved_components"],
        "cache_hits": build_rec["cache_hits"],
        "cache_misses": build_rec["cache_misses"],
        "quality_gates_passed": gates_ok,
        "clay_diff": clay_diff,
        "daylight_diff": day_diff,
        "updated_ledger": str(updated_ledger_path),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "pass_": bool(gates_ok and visible_change),
        "artistic_approval": "PENDING_VISUAL_REVIEW",
    }
    (out_dir / "revision_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="Automated Defect-Driven Revision Workflow")
    ap.add_argument("--baseline-spec", type=Path, required=True)
    ap.add_argument("--baseline-dir", type=Path, required=True)
    ap.add_argument("--ledger", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=24)
    args = ap.parse_args()
    rec = run_defect_revision(
        args.baseline_spec,
        args.baseline_dir,
        args.ledger,
        args.out,
        cache_dir=args.cache_dir,
        render_samples=args.samples,
    )
    print(json.dumps({"asset_id": rec["asset_id"], "changed": rec["changed_components"], "preserved": rec["preserved_components"], "cache_hits": rec["cache_hits"], "pass_": rec["pass_"]}, indent=2))
    return 0 if rec["pass_"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
