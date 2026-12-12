import json,unittest
from pathlib import Path
import numpy as np
import cad_reference_fit as fit
import cad_features as cf

ROOT=Path(__file__).parent
def read(name):return json.loads((ROOT/name).read_text(encoding="utf-8-sig"))
class ReferenceFitTests(unittest.TestCase):
    def test_target_matches_saved_masks(self):
        cfg=read("reference_fit_fixture.json"); target=read("reference_fit_target.json")
        masks=fit.masks(cfg,target)
        from PIL import Image
        for name,a in masks.items():
            b=np.asarray(Image.open(ROOT/"runs/reference_target_01"/(name+".png")))>127
            np.testing.assert_array_equal(a,b)
    def test_candidate_uses_absolute_scale(self):
        cfg=read("reference_fit_fixture.json")
        a=fit.masks(cfg,cfg["recipe"]);b=fit.masks(cfg,read("reference_fit_target.json"))
        self.assertTrue(all(np.count_nonzero(a[v]&b[v])/np.count_nonzero(a[v]|b[v])<.8 for v in a))
    def test_invalid_calibration(self):
        c=read("reference_fit_fixture.json");c["pixels_per_mm"]=0
        with self.assertRaises(ValueError):fit.check_config(c)
    def test_curved_sketch(self):
        parts=cf.evaluate(read("curved_sketch_fixture.json"))
        self.assertEqual(len(parts),2)
        for p in parts.values():self.assertTrue(p.val().isValid());self.assertGreater(p.val().Volume(),0)
    def test_invalid_sketch(self):
        with self.assertRaises(ValueError):cf.profile(__import__("cadquery").Workplane("XY"),{"kind":"path","start":[0,0],"segments":[{"kind":"line","to":[1,0]}]})
    def test_winner_saved(self):
        r=read("runs/reference_fit_01/result.json")
        self.assertTrue(r["pass"]);self.assertTrue(r["geometry_pass"])
        self.assertEqual(r["winner"]["values"],[112,76,24,8,12.5])
if __name__=="__main__":unittest.main()
