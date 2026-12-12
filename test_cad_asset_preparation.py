import json,unittest
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).parent
def read(p):return json.loads((ROOT/p).read_text(encoding="utf-8-sig"))
class AssetPreparationTests(unittest.TestCase):
    def test_lod(self):
        r=read("runs/lod_select_01/result.json");self.assertTrue(r["pass_"]);self.assertEqual(r["selected_triangles"],2538);self.assertTrue(all(p["min_iou"]>=.95 for p in r["parts"]))
    def test_bake(self):
        r=read("runs/high_low_01/result.json");self.assertTrue(r["pass_"]);self.assertEqual(r["hit_fraction"],1)
        for n in ("normal","height","coverage"):
            with Image.open(ROOT/"runs/high_low_01"/(n+".png")) as im:self.assertEqual(im.size,(512,512));im.verify()
    def test_preparation(self):
        r=read("runs/asset_prepare_01/result.json");self.assertTrue(r["pass_"]);self.assertEqual(len(r["stages"]),5);self.assertTrue(all(x["pass_"] for x in r["stages"]))
    def test_reference_color(self):
        r=read("runs/reference_bake_01/result.json");self.assertTrue(r["pass_"]);self.assertIn("painted_metal",r["reference_color_overrides"])
    def test_budget(self):
        r=read("runs/detail_budget_01.json");p={x["name"]:x["recommendation"] for x in r["features"]};self.assertEqual(p["unknown feature"],"retain_geometry");self.assertEqual(p["cast grain"],"candidate_for_material_detail")
    def test_presets(self):
        for n in ("parallel_relief","rounded_badge","short_decorative_bands"):self.assertTrue(read("runs/preset_"+n+"/result.json")["pass_"])
if __name__=="__main__":unittest.main()
