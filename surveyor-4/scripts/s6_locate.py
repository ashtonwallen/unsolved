"""Locate Surveyor 6 in M117501284LC by matching LROC's published crop."""
import numpy as np, cv2, json
from softlib import *
a,m=load('M117501284LC','s6')
png=cv2.imread('../notes/lroc_S6_M117501284.png',0).astype(np.float32)
T=png[260:740,0:740]
img=hp(a,40)
best=None
for s in np.arange(0.85,1.16,0.025):
    t=cv2.resize(T,None,fx=1/s,fy=1/s,interpolation=cv2.INTER_AREA)
    t=t-cv2.GaussianBlur(t,(0,0),40/s)
    r=cv2.matchTemplate(img.astype(np.float32),t.astype(np.float32),cv2.TM_CCOEFF_NORMED)
    _,mx,_,loc=cv2.minMaxLoc(r)
    if best is None or mx>best[0]: best=(mx,s,loc)
    print(f'scale {s:.3f} ncc {mx:.3f} loc {loc}')
mx,s,(x0,y0)=best
# S6 in png at about (300,383) -> template coords (300,123)
sx,sy=x0+300/s, y0+(383-260)/s
print('best',best,'S6 approx oriented (row,col)',sy,sx,'raw',to_raw(m,sy,sx))
