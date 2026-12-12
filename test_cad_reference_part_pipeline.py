"""Regression tests for fixed Blender 5.2 A/B renderer, phenolic_composite finish,
optional texture resolution, and dual-mode cad_reference_part_pipeline.py.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent
BLENDER = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")


def run_cmd(args, timeout=300):
    proc = subprocess.run(
        [str(x) for x in args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Command failed ({proc.returncode}): {' '.join(map(str, args))}\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    return proc


class ReferencePartPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not BLENDER.is_file():
            raise unittest.SkipTest("Blender 5.2 not installed")
        cls.tmp = tempfile.TemporaryDirectory(prefix="cad_ref_pipe_test_")
        cls.tmp_root = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_01_ab_render_fixed_blender52(self):
        out = self.tmp_root / "ab_render_test"
        run_cmd([
            BLENDER, "-b", "--factory-startup", "--python-exit-code", "1",
            "--python", ROOT / "cad_material_ab_render.py", "--",
            ROOT / "runs/gameprep_03/atlas.blend",
            ROOT / "runs/material_bake_01",
            ROOT / "runs/material_finish_verified_20261126",
            out,
        ])
        r = json.loads((out / "result.json").read_text(encoding="utf-8-sig"))
        self.assertTrue(r["pass_"])
        self.assertEqual(r["engine_used"], "BLENDER_EEVEE")
        self.assertGreater(r["baseline_std"], 5.0)
        self.assertGreater(r["finished_std"], 5.0)
        for fn, expected_size in [("baseline.png", (1200, 900)), ("finished.png", (1200, 900)), ("comparison.png", (2400, 944))]:
            with Image.open(out / fn) as im:
                self.assertEqual(im.size, expected_size)
                im.verify()

    def test_02_hybrid_pack_with_phenolic_and_512_resolution(self):
        # Create a small deterministic two-part beveled Blender test scene in meters
        blend = self.tmp_root / "hybrid_smoke.blend"
        mk_script = self.tmp_root / "make_hybrid_smoke.py"
        mk_script.write_text(
            "import bpy, bmesh\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "bpy.context.scene.unit_settings.system='METRIC'\n"
            "bpy.context.scene.unit_settings.scale_length=1.0\n"
            "for name, size, loc in [('wood_block',(0.12,0.032,0.048),(0.0,0.0,0.0)),('steel_collar',(0.04,0.038,0.052),(0.08,0.0,0.0))]:\n"
            "    bm=bmesh.new(); bmesh.ops.create_cube(bm,size=1.0)\n"
            "    for v in bm.verts:\n"
            "        v.co.x=v.co.x*size[0]+loc[0]; v.co.y=v.co.y*size[1]+loc[1]; v.co.z=v.co.z*size[2]+loc[2]\n"
            "    bmesh.ops.bevel(bm,geom=list(bm.edges),offset=0.0025,segments=2,affect='EDGES',clamp_overlap=True)\n"
            "    m=bpy.data.meshes.new(name+'_mesh'); bm.to_mesh(m); bm.free()\n"
            "    o=bpy.data.objects.new(name,m); bpy.context.collection.objects.link(o)\n"
            "emp=bpy.data.objects.new('SOCKET_Collar',None); bpy.context.collection.objects.link(emp); emp.location=(0.06,0.0,0.0)\n"
            f"bpy.ops.wm.save_as_mainfile(filepath=r'{blend}')\n",
            encoding="utf-8",
        )
        run_cmd([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python", mk_script])

        cfg = self.tmp_root / "hybrid_cfg.json"
        cfg.write_text(json.dumps({
            "materials": {
                "wood_block": "phenolic_composite",
                "steel_collar": "painted_metal",
            },
            "lod_ratios": [0.65, 0.35],
            "lod_max_bounds_error_m": 0.003,
        }, indent=2), encoding="utf-8")

        out = self.tmp_root / "hybrid_run"
        run_cmd([
            sys.executable, ROOT / "cad_reference_part_pipeline.py",
            "--mode", "hybrid-pack",
            "--blend", blend,
            "--config", cfg,
            "--resolution", "512",
            "--multiview-modes", "clay,textured",
            "--out", out,
            "--blender", BLENDER,
        ], timeout=420)

        pr = json.loads((out / "pipeline_result.json").read_text(encoding="utf-8-sig"))
        self.assertTrue(pr["pass_"])
        self.assertEqual(pr["mode"], "hybrid-pack")
        self.assertEqual(pr["visual_review"], "PENDING_MANUAL_INSPECTION")

        fin = json.loads((out / "09_finish/result.json").read_text(encoding="utf-8-sig"))
        self.assertTrue(fin["pass_"])
        self.assertEqual(fin["resolution"], 512)
        wood_row = next(r for r in fin["parts"] if r["name"] == "wood_block")
        self.assertEqual(wood_row["tag"], "phenolic_composite")
        self.assertGreater(wood_row["microstructure_range"][1] - wood_row["microstructure_range"][0], 0.2)

        qr = json.loads((out / "13_quality_report.json").read_text(encoding="utf-8-sig"))
        self.assertTrue(qr["pass_"])
        self.assertEqual(qr["passed_checks"], 5)

        mv = json.loads((out / "14_multiview/multiview_result.json").read_text(encoding="utf-8-sig"))
        self.assertTrue(mv["pass_"])
        self.assertTrue((out / "14_multiview/clay_sheet.png").is_file())
        self.assertTrue((out / "14_multiview/textured_sheet.png").is_file())

    def test_03_cad_prop_mode_smoke(self):
        out = self.tmp_root / "cad_prop_run"
        run_cmd([
            sys.executable, ROOT / "cad_reference_part_pipeline.py",
            "--mode", "cad-prop",
            "--recipe", ROOT / "industrial_features_validated.json",
            "--config", ROOT / "gameprep_fixture.json",
            "--resolution", "512",
            "--multiview-modes", "clay",
            "--out", out,
            "--blender", BLENDER,
        ], timeout=480)
        pr = json.loads((out / "pipeline_result.json").read_text(encoding="utf-8-sig"))
        self.assertTrue(pr["pass_"])
        self.assertEqual(pr["mode"], "cad-prop")
        qr = json.loads((out / "13_quality_report.json").read_text(encoding="utf-8-sig"))
        self.assertTrue(qr["pass_"])
        self.assertEqual(qr["passed_checks"], 5)


if __name__ == "__main__":
    unittest.main()
