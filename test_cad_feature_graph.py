import copy,json,unittest
from pathlib import Path
from cad_feature_graph import graph,impact
ROOT=Path(__file__).parent
def read(p):return json.loads((ROOT/p).read_text(encoding="utf-8-sig"))
class FeatureGraphTests(unittest.TestCase):
    def test_local_change(self):
        a=read("industrial_features_validated.json");b=copy.deepcopy(a)
        part=next(s for s in b["steps"] if s["id"]=="profile");part["height"]=14
        r=impact(a,b)
        self.assertEqual(r["direct_changes"],["profile"])
        self.assertEqual(r["changed_outputs"],["profile_sample"])
        self.assertEqual(len(r["unchanged_outputs"]),4)
    def test_transitive_dependency(self):
        a=read("reference_fit_target.json");b=copy.deepcopy(a);b["steps"][0]["size"][0]=113
        r=impact(a,b)
        self.assertEqual(set(r["affected_features"]),{"panel","finished"})
        self.assertEqual(set(r["unchanged_features"]),{"label","label_pos"})
    def test_forward_dependency(self):
        a=read("reference_fit_target.json");a["steps"].reverse()
        with self.assertRaises(ValueError):graph(a)
    @unittest.skipUnless(all((ROOT/p).is_file() for p in ("runs/discrepancy_01/result.json", "runs/discrepancy_winner_01/result.json")), "Historical run fixtures not distributed")
    def test_mismatch_regions(self):
        a=read("runs/discrepancy_01/result.json");b=read("runs/discrepancy_winner_01/result.json")
        self.assertEqual(sum(len(v["regions"]) for v in a["views"].values()),9)
        self.assertTrue(all(v["iou"]==1 and not v["regions"] for v in b["views"].values()))
    def test_rename_output(self):
        a=read("reference_fit_target.json");b=copy.deepcopy(a);b["outputs"]["renamed"]=b["outputs"].pop("decorative_control_panel")
        self.assertEqual(set(impact(a,b)["changed_outputs"]),{"decorative_control_panel","renamed"})
if __name__=="__main__":unittest.main()
