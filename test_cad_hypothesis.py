import json, unittest
from pathlib import Path
import numpy as np
from PIL import Image
from cad_hypothesis import variants,score
from cad_reference_prep import segment
ROOT=Path(__file__).parent
class Tests(unittest.TestCase):
    def test_budget(self):
        c=json.loads((ROOT/"feature_hypothesis_fixture.json").read_text()); self.assertEqual(len(list(variants(c))),12);c["max_candidates"]=11
        with self.assertRaises(ValueError):list(variants(c))
    @unittest.skipUnless((ROOT/"runs/hypothesis_01/result.json").is_file(), "Historical run fixture not distributed")
    def test_uncertainty(self):
        r=json.loads((ROOT/"runs/hypothesis_01/result.json").read_text())
        self.assertTrue(r["pass"]); self.assertEqual(r["winner"]["holdout_iou"],1)
        self.assertEqual(set(r["feature_evidence"]["underside_detail"]["indistinguishable_options"]),{"plain","blind_recess"})
    def test_mask_noise(self):
        a=np.zeros((64,64,3),dtype=np.uint8);a[12:48,16:44]=180;a[4,4]=200
        m,r=segment(a,[0,0,0],40,10);self.assertEqual(m.sum(),36*28);self.assertEqual(r["removed_pixels"],1)
    def test_frame_rejection(self):
        a=np.zeros((64,64,3),dtype=np.uint8);a[:20,:20]=180
        with self.assertRaises(ValueError):segment(a,[0,0,0],40,10)
    @unittest.skipUnless(all((ROOT/"runs"/d/(v+".png")).is_file() for d in ("reference_target_01","reference_prep_01") for v in ("front","side","top")), "Historical image fixtures not distributed")
    def test_prepared_masks(self):
        for v in ("front","side","top"):
            a=np.asarray(Image.open(ROOT/"runs/reference_target_01"/(v+".png")));b=np.asarray(Image.open(ROOT/"runs/reference_prep_01"/(v+".png")));np.testing.assert_array_equal(a,b)
if __name__=="__main__":unittest.main()
