"""Conservative in-process cache of independent CAD output solids.
Keys include transitive recipe definitions. BREP bytes are copied on retrieval.
No persistent cache, no automatic promotion, no change to legacy evaluator.
"""
import argparse,copy,io,json,time
from pathlib import Path
import cadquery as cq
import cad_sketch
from cad_features import evaluate,precise_volume
from cad_feature_graph import graph

class Cache:
    def __init__(self,budget=128):
        self.data={};self.budget=budget;self.hits=0;self.misses=0
    def evaluate(self,recipe):
        g=graph(recipe);steps={s["id"]:s for s in recipe["steps"]};result={}
        for name,node in recipe["outputs"].items():
            key=g["feature_hashes"][node]
            if key in self.data:
                self.hits+=1;raw=self.data[key]
            else:
                self.misses+=1;need={node};todo=[node]
                while todo:
                    for p in g["dependencies"][todo.pop()]:
                        if p not in need:need.add(p);todo.append(p)
                sub={**recipe,"steps":[s for s in recipe["steps"] if s["id"] in need],"outputs":{name:node}}
                shape=evaluate(sub)[name].val()
                if not shape.isValid() or len(shape.Solids())!=1:raise ValueError("cache accepts single valid solid only")
                stream=io.BytesIO()
                if not shape.exportBrep(stream):raise RuntimeError("BREP export failed")
                raw=stream.getvalue()
                if len(self.data)>=self.budget:self.data.pop(next(iter(self.data)))
                self.data[key]=raw
            shape=cq.Shape.importBrep(io.BytesIO(raw))
            if not shape.isValid() or len(shape.Solids())!=1:raise ValueError("cache BREP invalid")
            result[name]=cq.Workplane("XY").newObject([shape])
        return result

def metrics(parts):
    return {k:(precise_volume(p.val())[0],p.val().BoundingBox().xlen,p.val().BoundingBox().ylen,p.val().BoundingBox().zlen,len(p.val().Faces())) for k,p in parts.items()}
def main():
    p=argparse.ArgumentParser();p.add_argument("recipe",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    base=json.loads(a.recipe.read_text(encoding="utf-8-sig"));recipes=[]
    for i in range(12):
        r=copy.deepcopy(base);next(s for s in r["steps"] if s["id"]=="profile")["height"]=12+i*.25;recipes.append(r)
    t=time.perf_counter();reference=[metrics(evaluate(r)) for r in recipes];uncached=time.perf_counter()-t
    cache=Cache();t=time.perf_counter();got=[metrics(cache.evaluate(r)) for r in recipes];cached=time.perf_counter()-t
    maxerr=max(abs(x-y) for a1,b1 in zip(reference,got) for k in a1 for x,y in zip(a1[k],b1[k]))
    result=dict(contract="peri.cad.output_cache.v0.1",candidates=len(recipes),hits=cache.hits,misses=cache.misses,uncached_s=uncached,cached_s=cached,max_metric_error=maxerr,pass_=maxerr<1e-6 and cache.hits==44,limitations="in-process output-level cache only; BREP round-trip metrics not full geometry equivalence; no persistent cache or intermediate feature reuse")
    a.out.mkdir(parents=True,exist_ok=False);(a.out/"result.json").write_text(json.dumps(result,indent=2));print(json.dumps(result));return 0 if result["pass_"] else 1
if __name__=="__main__":raise SystemExit(main())
