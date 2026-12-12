"""Reusable CAD prop toolkit: CadQuery 2.8 / OCCT. Millimeters throughout.
Templates are decorative industrial game props, not functional engineering designs.
"""
import argparse,json,time,hashlib,struct
from pathlib import Path
import cadquery as cq
import numpy as np

def box(x,y,z,r=0):
    s=cq.Workplane("XY").box(x,y,z)
    return s.edges("|Z").fillet(r) if r else s

def round_plate(radius,height,z=0):
    return cq.Workplane("XY").circle(radius).extrude(height).translate((0,0,z))

def enclosure(scale):
    x,y,z=120*scale,80*scale,36*scale
    outer=box(x,y,z,7*scale)
    # Recess is deliberately shallow: exterior prop, not a working assembly.
    recess=box(x-12*scale,y-12*scale,4*scale,4*scale).translate((0,0,z/2))
    body=outer.cut(recess)
    lid=box(x-14*scale,y-14*scale,3*scale,4*scale).translate((0,0,z/2+.75*scale))
    # Four visual screw bosses are integral to the lid.
    for px in (-42,42):
        for py in (-24,24):
            boss=round_plate(3*scale,1.5*scale,z/2+1.9*scale).translate((px*scale,py*scale,0))
            lid=lid.union(boss)
    return {"body":body,"lid":lid}

def gearbox(scale):
    body=box(112*scale,78*scale,50*scale,9*scale)
    base=box(136*scale,92*scale,7*scale,5*scale).translate((0,0,-25*scale))
    body=body.union(base)
    for py in (-24,0,24):
        rib=box(105*scale,4*scale,4*scale,1*scale).translate((0,py*scale,25*scale))
        body=body.union(rib)
    cover=round_plate(31*scale,5*scale,25*scale)
    cover=cover.union(round_plate(17*scale,3*scale,30*scale))
    for i in range(8):
        a=i*np.pi/4
        cover=cover.union(round_plate(2.8*scale,1.5*scale,29.5*scale).translate((26*scale*np.cos(a),26*scale*np.sin(a),0)))
    return {"housing":body,"cover":cover}

def handwheel(scale):
    # Solid ornamental control wheel, no functional axle or thread.
    rim=cq.Workplane("XY").circle(47*scale).circle(39*scale).extrude(9*scale)
    hub=round_plate(16*scale,11*scale)
    wheel=rim.union(hub)
    for a in (0,120,240):
        spoke=box(36*scale,12*scale,8*scale,3*scale).translate((27*scale,0,4.5*scale)).rotate((0,0,0),(0,0,1),a)
        wheel=wheel.union(spoke)
    return {"wheel":wheel}

TEMPLATES={"enclosure":enclosure,"gearbox":gearbox,"handwheel":handwheel}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def stl_metrics(path):
    raw=path.read_bytes()
    count=struct.unpack_from("<I",raw,80)[0]
    if len(raw)!=84+50*count:raise ValueError("expected binary STL")
    dtype=np.dtype([("normal","<f4",(3,)),("verts","<f4",(3,3)),("attr","<u2")])
    tri=np.frombuffer(raw,dtype=dtype,offset=84,count=count)["verts"].astype(np.float64)
    # Weld only for topology audit, not to change exported geometry.
    _,ids=np.unique(np.rint(tri.reshape(-1,3)/1e-4).astype(np.int64),axis=0,return_inverse=True)
    ids=ids.reshape(-1,3)
    edges=np.sort(np.concatenate([ids[:,[0,1]],ids[:,[1,2]],ids[:,[2,0]]]),axis=1)
    _,counts=np.unique(edges,axis=0,return_counts=True)
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    area=np.linalg.norm(cross,axis=1)*.5
    volume=float(np.sum(np.einsum("ij,ij->i",tri[:,0],np.cross(tri[:,1],tri[:,2])))/6)
    return {"triangles":count,"vertices_welded":int(ids.max()+1),"degenerate":int((area<1e-10).sum()),"boundary_edges":int((counts==1).sum()),"nonmanifold_edges":int((counts>2).sum()),"signed_volume_mm3":volume,"area_mm2":float(area.sum())}

def build(template,scale,tol,angle,out):
    if not (.25<=scale<=4 and .01<=tol<=1 and .03<=angle<=.5):raise ValueError("scale .25-4, tolerance .01-1 mm, angle .03-.5 rad")
    out.mkdir(parents=True,exist_ok=False);t=time.perf_counter(); parts=TEMPLATES[template](scale)
    reports=[]
    for name,wp in parts.items():
        s=wp.val(); box3=s.BoundingBox(); vol=s.Volume()
        step=out/(name+".step"); stl=out/(name+".stl")
        cq.exporters.export(wp,str(step))
        s.exportStl(str(stl),tolerance=tol,angularTolerance=angle,ascii=False,relative=False)
        imported=cq.importers.importStep(str(step)).val()
        vm=stl_metrics(stl); step_error=abs(imported.Volume()-vol)/max(vol,1e-9)
        mesh_error=abs(vm["signed_volume_mm3"]-vol)/max(vol,1e-9)
        passed=bool(s.isValid() and imported.isValid() and len(s.Solids())==1 and vol>0 and step_error<1e-6 and mesh_error<.02 and vm["degenerate"]==vm["boundary_edges"]==vm["nonmanifold_edges"]==0)
        reports.append({"part":name,"bbox_mm":[box3.xlen,box3.ylen,box3.zlen],"solid_valid":s.isValid(),"solids":len(s.Solids()),"volume_mm3":vol,"faces":len(s.Faces()),"step_relative_volume_error":step_error,"mesh_relative_volume_error":mesh_error,"mesh":vm,"step":step.name,"stl":stl.name,"step_sha256":sha(step),"stl_sha256":sha(stl),"pass":passed})
    manifest={"contract":"peri.geometry.cad.props.v0.2","template":template,"scale":scale,"units":"mm","cadquery":cq.__version__,"linear_tolerance_mm":tol,"angular_tolerance_rad":angle,"elapsed_s":time.perf_counter()-t,"parts":reports,"pass":all(r["pass"] for r in reports),"limitations":"decorative templates; per-part closed solid only; assembly interference, UVs, collision, engine import and visual acceptance not tested"}
    (out/"result.json").write_text(json.dumps(manifest,indent=2));return manifest

def main():
    p=argparse.ArgumentParser();p.add_argument("--list",action="store_true");p.add_argument("--template",choices=TEMPLATES,default="enclosure");p.add_argument("--scale",type=float,default=1);p.add_argument("--tolerance",type=float,default=.1);p.add_argument("--angle",type=float,default=.15);p.add_argument("--out",type=Path);a=p.parse_args()
    if a.list:print(json.dumps(list(TEMPLATES)));return 0
    if a.out is None:p.error("--out required")
    m=build(a.template,a.scale,a.tolerance,a.angle,a.out)
    for r in m["parts"]:print(r["part"],"valid",r["pass"],"faces",r["faces"],"triangles",r["mesh"]["triangles"],"mesh volume error",r["mesh_relative_volume_error"])
    print("PASS",m["pass"],"seconds",m["elapsed_s"]);return 0 if m["pass"] else 1
if __name__=="__main__":raise SystemExit(main())
