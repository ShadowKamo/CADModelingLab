import cadquery as cq
from pathlib import Path
import json, time
out=Path(__file__).parent/'evidence'; out.mkdir(exist_ok=True)
t=time.perf_counter()
# Fictional solid decorative electrical enclosure; exterior only.
body=cq.Workplane('XY').box(120,80,36).edges('|Z').fillet(7).edges('not |Z').fillet(2)
cap=cq.Workplane('XY').box(115,75,5).edges('|Z').fillet(6).translate((0,0,19))
shape=body.union(cap)
assert shape.val().isValid()
shape.export(str(out/'enclosure.stl'),tolerance=0.1,angularTolerance=0.15)
shape.export(str(out/'enclosure.step'))
info={'cadquery':cq.__version__,'valid':shape.val().isValid(),'solids':len(shape.solids().vals()),'elapsed_s':round(time.perf_counter()-t,3),'scope':'synthetic exterior-only prop smoke test'}
(out/'cad_result.json').write_text(json.dumps(info,indent=2)); print(json.dumps(info))
