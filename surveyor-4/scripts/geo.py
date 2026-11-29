"""Approximate geometry for NAC M1537000357LC in 'Lf_b8' coords (col east, row north, 8x binned)."""
import numpy as np
UL=(-0.01,358.64); UR=(0.01,358.51); LR=(1.31,358.65); LL=(1.30,358.77)  # (lat,lon) for (line0,s0),(line0,smax),(lmax,smax),(lmax,s0)
NL,NS=49152,5064
def raw_to_ll(line,samp):
    u=samp/(NS-1); v=line/(NL-1)
    lat=(1-u)*(1-v)*UL[0]+u*(1-v)*UR[0]+u*v*LR[0]+(1-u)*v*LL[0]
    lon=(1-u)*(1-v)*UL[1]+u*(1-v)*UR[1]+u*v*LR[1]+(1-u)*v*LL[1]
    return lat,lon
def lf_to_ll(c,r): return raw_to_ll(8*r,(NS-1)-8*c)
def ll_to_lf(lat,lon):
    # Newton inversion
    c,r=300.0,3000.0
    for _ in range(30):
        f=np.array(lf_to_ll(c,r))-np.array([lat,lon])
        J=np.array([[ (lf_to_ll(c+1,r)[i]-lf_to_ll(c,r)[i]) for i in range(2)],[ (lf_to_ll(c,r+1)[i]-lf_to_ll(c,r)[i]) for i in range(2)]]).T
        d=np.linalg.solve(J,f); c-=d[0]; r-=d[1]
    return c,r
KM_PER_DEG=1737.4*np.pi/180
