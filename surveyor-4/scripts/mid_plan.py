"""Dark-spot search planning: frames with 20-60 deg sun and res <= 1 m; line range over the padded union ellipse
(corrected geometry), ellipse grid fraction, and Surveyor 6 raw position if inside the frame."""
import json, sys, re, os, urllib.request, numpy as np
from matplotlib.path import Path
from softlib import rawgeo
exec(open('soft_fetch2.py').read().split('for fid in sys.argv')[0].split('from softlib import rawgeo')[1])
S6=(0.4742,358.5725)
fr=[d for d in json.load(open('../data/nac_index.json')) if 20<=d['inc']<=60 and d['res']<=1.0]
for d in sorted(fr,key=lambda d:(d['inc'])):
    off,nl,ns,sc=label(d); m=dict(line0=0,nl=nl,ns=ns,northup=d['naz']>180)
    gy,gx=np.mgrid[0:nl:50,0:ns:50]; la,lo=rawgeo(d,m,gy,gx); pts=np.c_[la.ravel(),lo.ravel()]
    ins=(E1.contains_points(pts)|E2.contains_points(pts)).reshape(gy.shape); rows=np.where(ins.any(1))[0]
    k=np.argmin((la-S6[0])**2+(lo-S6[1])**2); dd=np.sqrt((la.ravel()[k]-S6[0])**2+(lo.ravel()[k]-S6[1])**2)*30323
    s6=f'S6 line {gy.ravel()[k]} samp {gx.ravel()[k]}' if dd<60 else 'S6 outside'
    rng=f'lines {max(0,gy[rows[0],0]-400)}-{min(nl,gy[rows[-1],0]+450)} ({(min(nl,gy[rows[-1],0]+450)-max(0,gy[rows[0],0]-400))*ns*2/1e6:.0f} MB) ell-pts {ins.sum()*2500*d["res"]**2/1e6:.1f} km2' if len(rows) else 'no overlap'
    print(d['id'],d['date'].strip(),f"res {d['res']} inc {d['inc']:.0f}",'AM' if d['morning'] else 'PM',d['flight'],rng,'|',s6,flush=True)
