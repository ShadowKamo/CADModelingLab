"""CPU-only orthographic inspection sheets for exported binary STL parts."""
import argparse,json,struct
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
def read(path):
    raw=path.read_bytes(); count=struct.unpack_from('<I',raw,80)[0]
    if len(raw)!=84+50*count:raise ValueError('binary STL required')
    dt=np.dtype([('normal','<f4',(3,)),('verts','<f4',(3,3)),('attr','<u2')])
    return np.frombuffer(raw,dtype=dt,offset=84,count=count)['verts'].astype(float)
def render(run):
    m=json.loads((run/'result.json').read_text()); tris=[]; colors=[]
    palette=np.array([[142,163,180],[192,155,108],[139,175,158],[178,143,173]])
    for i,p in enumerate(m['parts']):
        t=read(run/p['stl']);tris.append(t);colors.append(np.tile(palette[i%len(palette)],(len(t),1)))
    tri=np.concatenate(tris); col=np.concatenate(colors)
    center=(tri.reshape(-1,3).min(0)+tri.reshape(-1,3).max(0))/2;tri-=center
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
    im=Image.new('RGB',(1200,940),(24,29,35)); draw=ImageDraw.Draw(im)
    draw.text((28,18),m['template'].upper()+' | CAD INSPECTION | mm | per-part colors',fill=(231,234,239))
    views=[('ISOMETRIC',(1,-1,.85),(0,0,1)),('FRONT',(0,-1,0),(0,0,1)),('TOP',(0,0,1),(0,1,0)),('SIDE',(1,0,0),(0,0,1))]
    for k,(label,d,u) in enumerate(views):
        d=np.array(d,float);d/=np.linalg.norm(d);right=np.cross(u,d);right/=np.linalg.norm(right);up=np.cross(d,right)
        x=tri@right;y=tri@up;z=tri@d
        scale= min(525/max(np.ptp(x),1e-9),380/max(np.ptp(y),1e-9))
        cx=300+600*(k%2);cy=275+440*(k//2)
        points=np.stack([cx+(x-(x.max()+x.min())/2)*scale,cy-(y-(y.max()+y.min())/2)*scale],-1)
        light=d*.65+up*.55-right*.25;light/=np.linalg.norm(light)
        shade=np.clip(.36+.64*np.maximum(normal@light,0),0,1)
        for i in np.argsort(z.mean(1)):
            if normal[i]@d<=0:continue
            draw.polygon([tuple(q) for q in points[i]],fill=tuple(np.uint8(np.clip(col[i]*shade[i],0,255))))
        draw.text((22+600*(k%2),50+440*(k//2)),label,fill=(205,214,226))
    dst=run/'inspection.png'
    if dst.exists():raise FileExistsError(dst)
    im.save(dst);print(dst)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();render(a.run)
