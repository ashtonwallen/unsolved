"""Which morning frames (res <= 1.0 m, inc 20-75) cover the far-west single-image evening candidates and Surveyor 6."""
import json, re, os, urllib.request, numpy as np
from matplotlib.path import Path
from softlib import rawgeo
exec(open('soft_fetch2.py').read().split('for fid in sys.argv')[0].split('from softlib import rawgeo')[1])
U={x['i']:x for x in json.load(open('../out/soft/dark_evening_single.json'))}
W=[0,3,11,15,16,40,52,61,71,105,132,133,147,187,200]; P=[(U[k]['lat'],U[k]['lon']) for k in W]; S6=(0.4742,358.5725)
fr=[d for d in json.load(open('../data/nac_index.json')) if 20<=d['inc']<=75 and d['res']<=1.0 and d['morning']]
for d in sorted(fr,key=lambda d:d['inc']):
    off,nl,ns,sc=label(d); m=dict(line0=0,nl=nl,ns=ns,northup=d['naz']>180); gy,gx=np.mgrid[0:nl:40,60:ns-60:40]; la,lo=rawgeo(d,m,gy,gx)
    hit=[]; lines=[]
    for k,(a,b) in zip(W+['S6'],P+[S6]):
        dd=np.hypot(la-a,(lo-b))*30323; i=np.argmin(dd)
        if dd.ravel()[i]<40: hit.append(k); lines.append(int(gy.ravel()[i]))
    if hit: print(d['id'],d['date'].strip(),f"res {d['res']} inc {d['inc']:.0f}",d['flight'],'covers',hit,'lines',min(lines),'-',max(lines))
