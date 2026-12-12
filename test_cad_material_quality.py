import json,unittest
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).parent
def read(p):return json.loads((ROOT/p).read_text(encoding="utf-8-sig"))
class MaterialQualityTests(unittest.TestCase):
 def test_geometry_fields(self):
  r=read("runs/geometry_maps_verified_20261126/result.json");self.assertTrue(r["pass_"]);self.assertEqual(r["overlap_samples"],0);self.assertGreater(r["ao_pixels"],0);self.assertGreater(r["convex_pixels"],0);self.assertGreater(r["concave_pixels"],0)
 def test_manufacturing_finish(self):
  r=read("runs/material_finish_verified_20261126/result.json");self.assertTrue(r["pass_"]);self.assertGreater(r["wear_pixels"],0);self.assertGreater(r["wear_coverage"],.001);self.assertLess(r["wear_coverage"],.2)
  for n in ("basecolor","orm","normal","height","wear","microstructure"):
   with Image.open(ROOT/"runs/material_finish_verified_20261126"/(n+".png")) as im:self.assertEqual(im.size,(1024,1024));im.verify()
 def test_quality_report(self):
  r=read("runs/asset_quality_verified_20261126.json");self.assertTrue(r["pass_"]);self.assertEqual(r["passed_checks"],5);self.assertEqual(r["visual_review"],"NOT PERFORMED")
if __name__=="__main__":unittest.main()
