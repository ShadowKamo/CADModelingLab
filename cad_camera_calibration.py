"""Perspective camera calibration from supplied known 3D/2D landmark correspondences.
Normalized DLT with independent held-out reprojection validation; no automatic photo matching.
"""
import argparse,json
from pathlib import Path
import numpy as np
def norm(p):
    center=p.mean(0);d=np.linalg.norm(p-center,axis=1).mean()
    if d<1e-12:raise ValueError("degenerate landmarks")
    scale=np.sqrt(p.shape[1])/d;T=np.eye(p.shape[1]+1);T[:-1,:-1]*=scale;T[:-1,-1]=-center*scale
    h=np.c_[p,np.ones(len(p))]
    return (h@T.T)[:,:-1],T
def project(P,X):
    p=np.c_[X,np.ones(len(X))]@P.T
    if np.any(abs(p[:,2])<1e-10):raise ValueError("projection at infinity")
    return p[:,:2]/p[:,2,None]
def fit(X,x):
    if len(X)<6 or X.shape!=(len(X),3) or x.shape!=(len(X),2) or not np.isfinite(X).all() or not np.isfinite(x).all():raise ValueError("need >=6 finite 3D/2D pairs")
    if np.linalg.matrix_rank(X-X.mean(0))<3:raise ValueError("noncoplanar landmarks required")
    a,T=norm(X);b,U=norm(x);h=np.c_[a,np.ones(len(a))];A=[]
    for H,(u,v) in zip(h,b):
        A.extend([np.r_[H,np.zeros(4),-u*H],np.r_[np.zeros(4),H,-v*H]])
    _,s,V=np.linalg.svd(A,full_matrices=True)
    if np.linalg.matrix_rank(A)<11:raise ValueError("underdetermined camera")
    P=np.linalg.inv(U)@V[-1].reshape(3,4)@T
    P/=np.linalg.norm(P[2,:3])
    if np.median(np.c_[X,np.ones(len(X))]@P[2])<0:P=-P
    return P
def evaluate(c):
    X=np.asarray(c["world_points_mm"],float);x=np.asarray(c["image_points_px"],float)
    if len(X)!=len(x):raise ValueError("correspondence mismatch")
    train=np.asarray(c["train_indices"],int);test=np.asarray(c["holdout_indices"],int)
    if len(set(train))!=len(train) or len(set(test))!=len(test) or set(train)&set(test) or not len(test) or not set(np.r_[train,test])<=set(range(len(X))):raise ValueError("invalid independent split")
    P=fit(X[train],x[train]);pred=project(P,X);err=np.linalg.norm(pred-x,axis=1);depth=np.c_[X,np.ones(len(X))]@P[2]
    return dict(contract="peri.cad.camera_dlt.v0.1",projection_matrix=P.tolist(),train_rmse_px=float(np.sqrt(np.mean(err[train]**2))),holdout_rmse_px=float(np.sqrt(np.mean(err[test]**2))),holdout_max_px=float(err[test].max()),positive_depth=bool((depth>0).all()),pass_=bool(err[test].max()<=c["max_holdout_px"] and (depth>0).all()),limitations="Known noncoplanar 3D and manually matched 2D landmarks; pinhole camera, no lens distortion or automatic matching; not wired into orthographic CAD scoring.")
def main():
    p=argparse.ArgumentParser();p.add_argument("config",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    c=json.loads(a.config.read_text(encoding="utf-8-sig"));r=evaluate(c)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/"result.json").write_text(json.dumps(r,indent=2));print(json.dumps(r));return 0 if r["pass_"] else 1
if __name__=="__main__":raise SystemExit(main())
