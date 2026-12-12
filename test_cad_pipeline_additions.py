import json,unittest
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).parent
def read(p):return json.loads((ROOT/p).read_text(encoding="utf-8-sig"))
class RecentTests(unittest.TestCase):
    def test_perspective(self):
        r=read("runs/perspective_01/result.json");self.assertTrue(r["pass"]);self.assertEqual(r["holdout_views"],["validation"]);self.assertGreater(r["final"]["validation"],.98);self.assertTrue(all(x["pass_"] for x in r["camera_validation"].values()))
    def test_boxes(self):
        r=read("runs/box_decomp_01/result.json");self.assertTrue(r["pass_"])
        p={x["part"]:x for x in r["parts"]};self.assertGreater(p["curved_handle"]["box_volume_reduction"],.75);self.assertEqual(p["open_tray"]["box_count"],1)
        for x in p.values():self.assertLess(x["partition_volume_relative_error"],1e-6)
    def test_bake(self):
        r=read("runs/material_bake_01/result.json");self.assertTrue(r["pass_"]);self.assertTrue(r["geometry_unchanged"]);self.assertEqual(r["overlap_samples"],0)
        for name in ("basecolor","orm","normal","height"):
            with Image.open(ROOT/"runs/material_bake_01"/(name+".png")) as im:self.assertEqual(im.size,(1024,1024));im.verify()
    def test_relief(self):
        r=read("runs/relief_01/result.json");self.assertTrue(r["pass_"]);self.assertEqual(len(r["details"]),5);self.assertIn("protected_marker",r["unchanged_outputs"]);self.assertAlmostEqual(r["actual_added_volume_mm3"],r["expected_added_volume_mm3"],places=5)
if __name__=="__main__":unittest.main()
