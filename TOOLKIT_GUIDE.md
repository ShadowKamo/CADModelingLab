# CAD & Asset Tools â€” Reusable Agent Toolkit Guide (v1.1)

Authoritative quick-reference (with exact JSON schemas) for agents exercising the reusable hybrid modeling, validation, Unreal preparation, and defect-revision capabilities in `.`.

**Runtime:**
- Python venv (CadQuery/OCCT + NumPy + Pillow): `.\.venv\Scripts\python.exe`
- Blender 5.2.2 LTS: `C:\Program Files\Blender Foundation\Blender 5.2\blender.exe`
- Unreal Engine 5.9 (optional import verify): `C:\Program Files\Epic Games\UE_5.9\Engine\Binaries\Win64\UnrealEditor-Cmd.exe`

---

## 1. Visual-Characteristics Strategy Selector (`cad_strategy_selector.py`)

Allowed `form_class` values (strictly validated): `prismatic`, `cylindrical_turned`, `cast_organic`, `contoured_shell`, `eroded_volumetric`, `repeated_ornament`, `micro_relief`, `timber_framing`, `fabric_soft`.

```json
{
  "asset_id": "MyProp",
  "asset_category": "industrial",
  "components": [
    {"name": "shell", "form_class": "prismatic", "precision_edges": true, "viewing_distance_m": 1.0, "silhouette_impact": "high"}
  ]
}
```
```powershell
.\.venv\Scripts\python.exe cad_strategy_selector.py plan <strategy_spec.json> --out <out/strategy_plan.json>
.\.venv\Scripts\python.exe cad_strategy_selector.py compare <compare_cfg.json> --out <out/compare.json>
```

---

## 2. Reusable Component Library & Nondestructive Edits (`cad_component_library.py`)

Parameterized nonfunctional game-art components (`backend` is inferred automatically from `library_ref`):
- **Industrial:** `ind_flanged_enclosure` (`cad_occt`, params in `*_mm`), `ind_cooling_fins` (`cad_occt`, `*_mm`), `ind_cast_pull_handle` (`blender_subdiv`, `*_m`), `ind_hex_fastener` (`blender_procedural`, `*_m`)
- **Architectural:** `arch_cast_iron_bracket` (`cad_occt`, `*_mm`), `arch_chamfered_timber_beam` (`blender_procedural`, `*_m`)
- **Furniture:** `furn_contoured_seat` (`blender_subdiv`, `*_m`), `furn_turned_leg` (`blender_procedural`, `*_m`), `furn_backrest_rail` (`blender_subdiv`, `*_m`)
- **Environmental:** `env_eroded_stone_planter` (`sdf_voxel`, `*_m`), `env_bronze_rim_collar` (`cad_occt`, `*_mm`)

**Exact `edits.json` schema** (accepts either top-level array or `{"edits": [...]}`):
```json
{
  "edits": [
    {"component_id": "cooling_fins", "action": "override_params", "params": {"fin_count": 11}},
    {"component_id": "pull_handle", "action": "set_transform", "location_m": [0.0, -0.055, 0.14]}
  ]
}
```
```powershell
.\.venv\Scripts\python.exe cad_component_library.py list [--category industrial|architectural|furniture|environmental]
.\.venv\Scripts\python.exe cad_component_library.py edit <assembly_spec.json> <edits.json> --out-spec <revised.json> --out-receipt <edit_receipt.json>
```

---

## 3. Multi-Backend Hybrid Interop Engine (`cad_hybrid_interop.py`)

**Exact `assembly_spec.json` schema** (unknown keys fail closed with `ValueError` â€” no silent placeholder fallback):
```json
{
  "asset_id": "MyHybridProp",
  "asset_category": "industrial",
  "components": [
    {"id": "shell", "library_ref": "ind_flanged_enclosure", "locked": true, "location_m": [0.0, 0.0, 0.0], "rotation_deg": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]},
    {"id": "handle", "library_ref": "ind_cast_pull_handle", "location_m": [0.0, -0.052, 0.14], "params": {"projection_m": 0.045}}
  ],
  "sockets": [
    {"name": "SOCKET_Mount", "location_m": [0.0, 0.0, 0.0], "rotation_deg": [0.0, 0.0, 0.0]}
  ]
}
```
```powershell
.\.venv\Scripts\python.exe cad_hybrid_interop.py <assembly_spec.json> --out <out_dir> [--cache-dir <cache_dir>]
```

---

## 4. Blender-to-Unreal 5.9 Asset Preparation (`cad_unreal_prepare.py`)

Prepares any hybrid `.blend` without modifying the source `.blend`: applies modifiers on an export copy, guarantees Smart-UV + `1.5%` border inset (`~30 px` mip-bleed margin at 2K), generates up to 12 `UCX_SM_<AssetId>_##` convex hulls, parents `SOCKET_*` empties to a combined `SM_<AssetId>` FBX root for native UE 5.9 socket + collision import, and exports `LOD0`, `LOD1` (50%), and `LOD2` (25%).

```powershell
.\.venv\Scripts\python.exe cad_unreal_prepare.py <assembly.blend> --asset-id <AssetId> --out <out_dir> [--preserve-uvs] [--verify-ue59]
```

---

## 5. 5-Gate Asset Quality Validator (`cad_quality_validator.py`)

Strict gates: fails on `non_manifold_edges > 0`, `border_margin_px < 1.0` (at >=512px), missing materials, or triangle budget overflow; emits explicit `warnings[]` for high sliver ratios or cross-part texel density disparity; always stamps `artistic_approval: "PENDING_VISUAL_REVIEW"`.

```powershell
.\.venv\Scripts\python.exe cad_quality_validator.py <prepared_ue59.blend> --out <quality.json> [--tex-res 2048] [--allow-shared-uv] [--unreal-manifest <unreal_prepare_manifest.json>]
```

---

## 6. Reference Manifest & Multi-Environment Visual Comparison (`cad_visual_compare.py`)

**Exact `ref_cfg.json` schema:**
```json
{
  "asset_id": "MyProp",
  "references": [
    {"ref_id": "REF_01", "path": "C:/path/to/photo.png", "projection": "perspective", "view": "three_quarter"}
  ],
  "coverage_matrix": [
    {"view_or_feature": "Front face", "reference_ids": ["REF_01"], "status": "OBSERVED", "notes": "Clear angle"},
    {"view_or_feature": "Underside", "reference_ids": [], "status": "INFERRED", "notes": "Not photographed"}
  ]
}
```
```powershell
.\.venv\Scripts\python.exe cad_visual_compare.py manifest <ref_cfg.json> --out <reference_manifest.json>
.\.venv\Scripts\python.exe cad_visual_compare.py render <assembly.blend> --out <views_dir> --modes clay,wireframe,daylight,overcast,grazing --samples 24
```

---

## 7. Automated Defect-Driven Revision Workflow (`cad_defect_revision.py`)

Accepts either `<baseline_dir>/assembly.blend` or `<baseline_dir>/build/assembly.blend`, never mutates `--baseline-dir`, and stamps revised defects `"status": "PENDING_VISUAL_REVIEW"` (never prematurely `"FIXED"`).

**Exact `defect_ledger.json` schema:**
```json
{
  "contract": "peri.cad.defect_ledger.v1",
  "asset_id": "MyProp",
  "defects": [
    {
      "id": "D001",
      "observation": "Cooling fins too sparse in clay 3/4 view",
      "evidence": "views/view_clay.png",
      "suspected_cause": "geometry",
      "status": "OPEN",
      "edits": [
        {"component_id": "cooling_fins", "action": "override_params", "params": {"fin_count": 11}}
      ]
    }
  ]
}
```
```powershell
.\.venv\Scripts\python.exe cad_defect_revision.py --baseline-spec <spec.json> --baseline-dir <base_dir> --ledger <defect_ledger.json> --cache-dir <cache_dir> --out <rev_dir>
```
