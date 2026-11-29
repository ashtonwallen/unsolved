"""Register by boulder constellations (lighting-robust for same-side sun). Detect small shadow-casting objects
(thin-shadow detector, H=1.5 m) in source around a point and in target around a coarse guess; find rotation+shift
maximizing matched points. usage: bpreg.py SRC STAG row x TGT TTAG grow gx [Rs=200] [Rt=450] [tol=3]
Prints matched count, rotation, the target raw strip coords of the source point."""
import sys, json, numpy as np, cv2
from softlib import *
sf,st,sy,sx,tf,tt,gy,gx=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5],sys.argv[6],int(sys.argv[7]),int(sys.argv[8])
Rs=float(sys.argv[9]) if len(sys.argv)>9 else 200; Rt=float(sys.argv[10]) if len(sys.argv)>10 else 450; tol=float(sys.argv[11]) if len(sys.argv)>11 else 3
def pts(fid,tag,y,x,R,n):
    I,m=load_raw(fid,tag); res,inc=m['res'],m['inc']; h=int(R/res)+60
    y0,x0=max(0,y-h),max(0,x-h); sub=I[y0:y+h,x0:x+h]
    z,zs,zb,L=lander_score(sub,res,inc,H=1.5)
    z[np.isnan(sub)]=-9; mx=cv2.dilate(z,np.ones((7,7),np.uint8)); pk=np.argwhere((z==mx)&(z>2.5))
    pk=pk[(np.abs(pk[:,0]+y0-y)<R/res)&(np.abs(pk[:,1]+x0-x)<R/res)]
    v=z[pk[:,0],pk[:,1]]; pk=pk[np.argsort(-v)][:n]
    ry,rx=pk[:,0]+y0,pk[:,1]+x0
    # raw -> oriented meters (north-up, east-right), relative to the reference point
    if m['northup']: oy,ox=ry-y,-(rx-x)
    else: oy,ox=-(ry-y),rx-x
    return np.c_[oy,ox]*res,m
P,ma=pts(sf,st,sy,sx,Rs,120); Q,mb=pts(tf,tt,gy,gx,Rt,500)
print(f'source pts {len(P)}, target pts {len(Q)}')
best=(0,)
for sc in (0.97,1.0,1.03):
  for th in np.arange(-8,8.01,0.25):
    t=np.radians(th); Rm=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    Pr=P@Rm.T*sc; D=(Q[None,:,:]-Pr[:,None,:]).reshape(-1,2)
    D=D[(np.abs(D[:,0])<Rt)&(np.abs(D[:,1])<Rt)]
    H,ey,ex=np.histogram2d(D[:,0],D[:,1],bins=int(2*Rt/tol),range=[[-Rt,Rt],[-Rt,Rt]])
    H=cv2.blur(H.astype(np.float32),(2,2))*4
    k=np.unravel_index(np.argmax(H),H.shape)
    if H[k]>best[0]: best=(H[k],th,sc,(ey[k[0]]+ey[k[0]+1])/2,(ex[k[1]]+ex[k[1]+1])/2)
cnt,th,sc,dy,dx=best
t=np.radians(th); Rm=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]); Pr=P@Rm.T*sc+[dy,dx]
d=np.sqrt(((Pr[:,None,:]-Q[None,:,:])**2).sum(-1)); j=d.argmin(1); ok=d[np.arange(len(P)),j]<tol*1.5
sh=(Q[j[ok]]-Pr[ok]).mean(0); dy,dx=dy+sh[0],dx+sh[1]
res_=np.sqrt(((Q[j[ok]]-Pr[ok]-sh)**2).sum(1)).mean()
# chance level: same procedure with target points randomly shifted is approximated by expected matches
dens=len(Q)/(2*Rt)**2; exp=len(P)*dens*np.pi*(1.5*tol)**2
print(f'best rot {th:+.2f} deg scale {sc:.2f}: matched {ok.sum()} of {len(P)} (chance ~{exp:.1f}), mean resid {res_:.2f} m')
print(f'source point -> target offset from guess: {dy:+.1f} m S, {dx:+.1f} m E')
r=dy/mb['res']; c=dx/mb['res']
if mb['northup']: ty,tx=gy+r,gx-c
else: ty,tx=gy-r,gx+c
print(f'RESULT {tf} raw strip row {int(round(ty))} sample {int(round(tx))}')
