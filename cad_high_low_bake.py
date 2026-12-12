"""Bake actual high-detail mesh onto a low UV mesh with bounded normal-direction rays.
Decorative industrial geometry only. CPU BVH; normal + signed height maps.
"""
import bpy,sys,json,math,struct,zlib
from pathlib import Path
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
args=sys.argv[sys.argv.index("--")+1:];source,high,out=map(Path,args[:3]);name=args[3]
out.mkdir(parents=True,exist_ok=False)
bpy.ops.wm.open_mainfile(filepath=str(source.resolve()))
low=bpy.data.objects[name];assert low.type=="MESH" and low.data.uv_layers.active
before=set(bpy.data.objects);bpy.ops.wm.stl_import(filepath=str(high.resolve()))
obj=next(o for o in bpy.data.objects if o not in before and o.type=="MESH")
# CAD STL uses mm; low blend uses meters.
hv=[Vector(tuple(x*.001 for x in v.co)) for v in obj.data.vertices]
hf=[tuple(p.vertices) for p in obj.data.polygons]
tree=BVHTree.FromPolygons(hv,hf,all_triangles=True)
N=512;reach=.003
normal=np.zeros((N,N,3),np.float32);normal[:]=[.5,.5,1.]
height=np.full((N,N),.5,np.float32);occupied=np.zeros((N,N),bool);hitmask=np.zeros_like(occupied)
m=low.data;m.calc_loop_triangles();uv=m.uv_layers.active.data
for t in m.loop_triangles:
    a=np.array([tuple(uv[i].uv) for i in t.loops]);q=np.array([tuple(low.matrix_world@m.vertices[i].co) for i in t.vertices])
    e=a[1]-a[0];f=a[2]-a[0];det=e[0]*f[1]-e[1]*f[0]
    if abs(det)<1e-12:continue
    p=q[1]-q[0];r=q[2]-q[0];n=np.cross(p,r);n/=max(np.linalg.norm(n),1e-20)
    tangent=(p*f[1]-r*e[1])/det;tangent/=max(np.linalg.norm(tangent),1e-20)
    bit=np.cross(n,tangent)
    if bit@((r*e[0]-p*f[0])/det)<0:bit=-bit
    lo=np.clip(np.floor(a.min(0)*N).astype(int),0,N-1);hi=np.clip(np.ceil(a.max(0)*N).astype(int),0,N-1)
    Y,X=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1];dx=(X+.5)/N-a[0,0];dy=(Y+.5)/N-a[0,1]
    u=(dx*f[1]-dy*f[0])/det;v=(e[0]*dy-e[1]*dx)/det
    inside=(u>=0)&(v>=0)&(u+v<=1)
    for y,x,U,V in zip(Y[inside],X[inside],u[inside],v[inside]):
        if occupied[y,x]:continue
        occupied[y,x]=True;point=q[0]+U*p+V*r
        # Cast from outside the low surface toward the high surface.
        loc,hn,idx,dist=tree.ray_cast(Vector(point+reach*n),Vector(-n),2*reach)
        if loc is None or np.dot(hn,n)<0.1:continue
        hitmask[y,x]=True;h=float(np.dot(np.array(loc)-point,n))
        xyz=np.array([np.dot(hn,tangent),np.dot(hn,bit),np.dot(hn,n)])
        xyz/=max(np.linalg.norm(xyz),1e-20)
        normal[y,x]=xyz*.5+.5;height[y,x]=np.clip(.5+h/(2*reach),0,1)
# Save ordinary RGB and grayscale PNGs. PNG rows run from top to bottom.
def png(path,a):
    a=np.flip(np.uint8(np.clip(np.rint(a*255),0,255)),axis=0)
    def chunk(k,b):return struct.pack(">I",len(b))+k+b+struct.pack(">I",zlib.crc32(k+b)&0xffffffff)
    data=b"".join(b"\x00"+row.tobytes() for row in a)
    path.write_bytes(b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",N,N,8,2 if a.ndim==3 else 0,0,0,0))+chunk(b"IDAT",zlib.compress(data,6))+chunk(b"IEND",b""))
png(out/"normal.png",normal);png(out/"height.png",height);png(out/"coverage.png",hitmask.astype(float))
covered=int(occupied.sum());hits=int(hitmask.sum());detail=int(((abs(height-.5)*2*reach>.0002)&hitmask).sum())
r=dict(contract="peri.cad.high_low_bake.v0.1",part=name,resolution=N,low_triangles=len(m.loop_triangles),high_triangles=len(hf),covered_pixels=covered,hit_pixels=hits,hit_fraction=hits/max(1,covered),raised_or_recessed_pixels=detail,max_abs_height_mm=float(np.max(abs(height[hitmask]-.5))*2*reach*1000) if hits else 0,pass_=bool(covered and hits/covered>.95 and detail>0),limitations="Single selected part, matching coordinate system, bounded ray projection, no cage optimization, padding or normal seam certification; height encodes +/-3mm; misses marked in coverage map.")
(out/"result.json").write_text(json.dumps(r,indent=2));print(json.dumps(r));assert r["pass_"]

