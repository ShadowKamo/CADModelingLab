import json,unittest
from pathlib import Path
import numpy as np
from cad_camera_calibration import fit,evaluate
from cad_transition_audit import audit
from cad_surface_audit import load_stl
ROOT=Path(__file__).parent
def read(p):return json.loads((ROOT/p).read_text(encoding="utf-8-sig"))
class ExtensionTests(unittest.TestCase):
    def test_calibration(self):
        r=evaluate(read("camera_calibration_fixture.json"));self.assertTrue(r["pass_"]);self.assertLess(r["holdout_max_px"],1)
    def test_coplanar_reject(self):
        x=np.array([[i,j,0] for i in range(3) for j in range(3)],float)
        with self.assertRaises(ValueError):fit(x,x[:,:2])
    def test_cache_receipt(self):
        r=read("runs/cache_01/result.json");self.assertTrue(r["pass_"]);self.assertEqual(r["hits"],44)
    def test_atlas_and_collision(self):
        r=read("runs/gameprep_03/result.json");self.assertTrue(r["pass_"]);self.assertEqual(r["atlas"]["overlap_sample_pixels"],0);self.assertTrue(all(x["pass_"] and x["triangles"]<=128 for x in r["collision"]))
    def test_surface(self):
        r=audit(load_stl(ROOT/"runs/tessellation_01/profile_sample.stl"));self.assertEqual(r["boundary_edges"],0);self.assertGreater(r["angle_bands"]["60_plus"],0)
    def test_strategy(self):
        r=read("runs/strategy_compare_01.json");self.assertEqual(r["pareto"],["scoped_width_revision"]);self.assertFalse(r["rows"][1]["passed"])
if __name__=="__main__":unittest.main()
