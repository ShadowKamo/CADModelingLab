"""Reusable Parameterized Component Library & Nondestructive Assembly Overrides.

Provides a shared catalog of reusable, nonfunctional game-art sub-components across
architectural, industrial, furniture, and environmental categories. Components can be:
  - Instanced with parameter overrides (`resolve_component`)
  - Swapped nondestructively (`apply_nondestructive_edit`) while preserving locked siblings
  - Content-hashed (`component_content_hash`) for incremental caching so untouched parts
    are never unnecessarily rebuilt.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

CONTRACT = "peri.cad.component_library.v1"

# Parameterized reusable component templates spanning all 4 nonfunctional asset domains
COMPONENT_CATALOG: Dict[str, Dict[str, Any]] = {
    # --- Industrial ---
    "ind_flanged_enclosure": {
        "category": "industrial",
        "backend": "cad_occt",
        "material_tag": "painted_metal",
        "description": "Decorative weatherproof industrial enclosure shell with rounded corners, mounting flanges, and recessed front lid.",
        "defaults": {
            "width_mm": 220.0,
            "depth_mm": 110.0,
            "height_mm": 280.0,
            "corner_fillet_mm": 12.0,
            "lid_recess_mm": 6.0,
            "flange_width_mm": 24.0,
        },
    },
    "ind_cooling_fins": {
        "category": "industrial",
        "backend": "cad_occt",
        "material_tag": "cast_aluminum",
        "description": "Array of decorative cast aluminum heat-dissipation cooling ribs with chamfered tips.",
        "defaults": {
            "fin_count": 7,
            "fin_length_mm": 180.0,
            "fin_height_mm": 16.0,
            "fin_thickness_mm": 5.0,
            "fin_pitch_mm": 16.0,
            "base_thickness_mm": 6.0,
        },
    },
    "ind_cast_pull_handle": {
        "category": "industrial",
        "backend": "blender_subdiv",
        "material_tag": "dark_cast_iron",
        "description": "Smooth cast-metal grab handle with arched grip bar and beveled mounting pads.",
        "defaults": {
            "span_m": 0.14,
            "projection_m": 0.042,
            "bar_radius_m": 0.0085,
            "subdiv_levels": 2,
        },
    },
    "ind_hex_fastener": {
        "category": "industrial",
        "backend": "blender_procedural",
        "material_tag": "brushed_steel",
        "description": "Reusable decorative hex-head bolt and washer collar.",
        "defaults": {
            "head_radius_m": 0.009,
            "head_height_m": 0.006,
            "washer_radius_m": 0.013,
            "washer_height_m": 0.002,
        },
    },
    # --- Architectural ---
    "arch_cast_iron_bracket": {
        "category": "architectural",
        "backend": "cad_occt",
        "material_tag": "dark_cast_iron",
        "description": "Architectural Nordic L-bracket with curved structural gusset web and chamfered mounting plates.",
        "defaults": {
            "arm_length_mm": 240.0,
            "wall_drop_mm": 260.0,
            "plate_width_mm": 54.0,
            "plate_thickness_mm": 10.0,
            "gusset_thickness_mm": 10.0,
            "fillet_mm": 4.0,
        },
    },
    "arch_chamfered_timber_beam": {
        "category": "architectural",
        "backend": "blender_procedural",
        "material_tag": "nordic_timber",
        "description": "Beveled architectural timber beam/corbel with crisp end-chamfers and clean long-axis UVs.",
        "defaults": {
            "length_m": 0.42,
            "width_m": 0.11,
            "height_m": 0.13,
            "bevel_m": 0.007,
        },
    },
    # --- Furniture ---
    "furn_contoured_seat": {
        "category": "furniture",
        "backend": "blender_subdiv",
        "material_tag": "finished_walnut",
        "description": "Ergonomically dished smooth wooden chair/stool seat shell via subdivision surface.",
        "defaults": {
            "width_m": 0.44,
            "depth_m": 0.42,
            "thickness_m": 0.036,
            "dish_depth_m": 0.014,
            "subdiv_levels": 2,
        },
    },
    "furn_turned_leg": {
        "category": "furniture",
        "backend": "blender_procedural",
        "material_tag": "finished_walnut",
        "description": "Lathe-turned tapered wooden furniture leg with decorative neck ring.",
        "defaults": {
            "height_m": 0.45,
            "top_radius_m": 0.022,
            "bottom_radius_m": 0.013,
            "segments": 24,
        },
    },
    "furn_backrest_rail": {
        "category": "furniture",
        "backend": "blender_subdiv",
        "material_tag": "finished_walnut",
        "description": "Gently curved horizontal wooden backrest rail.",
        "defaults": {
            "width_m": 0.42,
            "height_m": 0.11,
            "thickness_m": 0.024,
            "curve_depth_m": 0.038,
            "subdiv_levels": 2,
        },
    },
    # --- Environmental ---
    "env_eroded_stone_planter": {
        "category": "environmental",
        "backend": "sdf_voxel",
        "material_tag": "coastal_basalt",
        "description": "Volumetric SDF weathered coastal stone planter/bollard body with smooth tapered waist, hollowed top cavity, and organic mineral erosion.",
        "defaults": {
            "radius_m": 0.24,
            "height_m": 0.44,
            "cavity_depth_m": 0.14,
            "erosion_amp_m": 0.011,
            "voxel_res": 48,
            "seed": 42,
        },
    },
    "env_bronze_rim_collar": {
        "category": "environmental",
        "backend": "cad_occt",
        "material_tag": "weathered_bronze",
        "description": "Precision revolved decorative bronze collar ring with stepped outer lip.",
        "defaults": {
            "outer_radius_mm": 248.0,
            "inner_radius_mm": 208.0,
            "height_mm": 32.0,
            "bevel_mm": 3.5,
        },
    },
}


def component_content_hash(resolved_comp: Dict[str, Any]) -> str:
    """Deterministic SHA-256 over component backend, params, material_tag, and local transform."""
    payload = {
        "id": resolved_comp.get("id"),
        "library_ref": resolved_comp.get("library_ref"),
        "backend": resolved_comp.get("backend"),
        "params": resolved_comp.get("params", {}),
        "material_tag": resolved_comp.get("material_tag"),
        "location_m": resolved_comp.get("location_m", [0.0, 0.0, 0.0]),
        "rotation_deg": resolved_comp.get("rotation_deg", [0.0, 0.0, 0.0]),
        "scale": resolved_comp.get("scale", [1.0, 1.0, 1.0]),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


ALLOWED_COMPONENT_KEYS = frozenset({
    "id", "library_ref", "primitive_kind", "backend", "params",
    "material_tag", "category", "location_m", "rotation_deg", "scale",
    "locked", "content_hash",
})


def resolve_component(comp_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Expand a component entry (merging `library_ref` defaults with nondestructive overrides).
    Fails closed on unknown schema keys so typos never silently fall back to dummy primitives!"""
    unknown = set(comp_spec.keys()) - ALLOWED_COMPONENT_KEYS
    if unknown:
        raise ValueError(
            f"Unknown component key(s) {sorted(unknown)} on component '{comp_spec.get('id', '?')}'. "
            f"Allowed keys: {sorted(ALLOWED_COMPONENT_KEYS)} (use 'library_ref' and 'location_m')."
        )
    if "id" not in comp_spec or not str(comp_spec["id"]).strip():
        raise ValueError("Every component requires a non-empty 'id'")
    out = copy.deepcopy(comp_spec)
    ref = out.get("library_ref")
    if ref:
        if ref not in COMPONENT_CATALOG:
            raise KeyError(f"Unknown component library_ref '{ref}'. Available: {sorted(COMPONENT_CATALOG)}")
        tpl = COMPONENT_CATALOG[ref]
        merged_params = copy.deepcopy(tpl["defaults"])
        merged_params.update(out.get("params") or {})
        out["params"] = merged_params
        out.setdefault("backend", tpl["backend"])
        out.setdefault("material_tag", tpl["material_tag"])
        out.setdefault("category", tpl["category"])
    elif not out.get("backend"):
        raise ValueError(f"Component '{out['id']}' must specify either 'library_ref' or explicit 'backend'.")
    out.setdefault("location_m", [0.0, 0.0, 0.0])
    out.setdefault("rotation_deg", [0.0, 0.0, 0.0])
    out.setdefault("scale", [1.0, 1.0, 1.0])
    out.setdefault("locked", False)
    out["content_hash"] = component_content_hash(out)
    return out


def apply_nondestructive_edit(
    assembly_spec: Dict[str, Any],
    edits: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Apply bounded parameter overrides or library swaps to target components while enforcing `locked` guards.

    Returns a new assembly spec + diff receipt listing changed vs preserved component hashes.
    """
    updated = copy.deepcopy(assembly_spec)
    comps = updated.get("components") or []
    by_id = {c["id"]: c for c in comps}

    before_hashes = {c["id"]: resolve_component(c)["content_hash"] for c in comps}
    applied: List[Dict[str, Any]] = []

    for ed in edits:
        cid = ed["component_id"]
        if cid not in by_id:
            raise KeyError(f"Component '{cid}' not found in assembly '{updated.get('asset_id')}'")
        target = by_id[cid]
        if target.get("locked", False):
            raise PermissionError(f"Refusing to modify locked component '{cid}'")

        action = ed.get("action", "override_params")
        if action == "override_params":
            target.setdefault("params", {}).update(ed.get("params") or {})
        elif action == "swap_library_ref":
            new_ref = ed["new_library_ref"]
            if new_ref not in COMPONENT_CATALOG:
                raise KeyError(f"Unknown swap target '{new_ref}'")
            target["library_ref"] = new_ref
            target["backend"] = COMPONENT_CATALOG[new_ref]["backend"]
            if "params" in ed:
                target["params"] = copy.deepcopy(ed["params"])
        elif action == "set_transform":
            for k in ("location_m", "rotation_deg", "scale"):
                if k in ed:
                    target[k] = list(ed[k])
        elif action == "set_material_tag":
            target["material_tag"] = str(ed["material_tag"])
        else:
            raise ValueError(f"Unsupported edit action '{action}'")

        applied.append({"component_id": cid, "action": action})

    after_hashes = {c["id"]: resolve_component(c)["content_hash"] for c in comps}
    changed = sorted(cid for cid in before_hashes if before_hashes[cid] != after_hashes[cid])
    preserved = sorted(cid for cid in before_hashes if before_hashes[cid] == after_hashes[cid])

    return {
        "contract": "peri.cad.nondestructive_edit.v1",
        "asset_id": updated.get("asset_id"),
        "applied_edits": applied,
        "changed_components": changed,
        "preserved_components": preserved,
        "before_hashes": before_hashes,
        "after_hashes": after_hashes,
        "updated_spec": updated,
    }


def list_catalog(category: Optional[str] = None) -> Dict[str, Any]:
    items = {
        k: v for k, v in COMPONENT_CATALOG.items()
        if category is None or v["category"] == category
    }
    return {"contract": CONTRACT, "count": len(items), "components": items}


def main() -> int:
    ap = argparse.ArgumentParser(description="Reusable Component Library & Nondestructive Assembly Editor")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ls = sub.add_parser("list")
    p_ls.add_argument("--category", default=None)

    p_ed = sub.add_parser("edit")
    p_ed.add_argument("spec", type=Path)
    p_ed.add_argument("edits", type=Path)
    p_ed.add_argument("--out-spec", type=Path, required=True)
    p_ed.add_argument("--out-receipt", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "list":
        print(json.dumps(list_catalog(args.category), indent=2))
        return 0
    raw_edits = json.loads(args.edits.read_text(encoding="utf-8-sig"))
    edits_list = raw_edits["edits"] if isinstance(raw_edits, dict) and "edits" in raw_edits else raw_edits
    res = apply_nondestructive_edit(
        json.loads(args.spec.read_text(encoding="utf-8-sig")),
        edits_list,
    )
    args.out_spec.parent.mkdir(parents=True, exist_ok=True)
    args.out_spec.write_text(json.dumps(res["updated_spec"], indent=2), encoding="utf-8")
    receipt = {k: v for k, v in res.items() if k != "updated_spec"}
    args.out_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.out_receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
