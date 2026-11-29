
"""Initial spatially controlled verification of candidate TESS cutouts."""
from pathlib import Path
from io import BytesIO
from datetime import datetime, timezone
import json
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'deps'))
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter

def utc(t):
    return datetime.fromtimestamp((t-2440587.5)*86400,timezone.utc).strftime("%m-%d")

def coords(n, r):
    y,x=np.indices(n)
    return x-r[0],y-r[1]

def transform(cube, ref, xy):
    n = ref.shape
    x,y = coords(n,xy)
    gy,gx = np.gradient(ref)
    col = np.column_stack([np.ones(n).ravel(), x.ravel(), y.ravel(), ref.ravel(), gx.ravel(), gy.ravel()])
    kept=((x*x+y*y>3*3)&(abs(x)<6.9)&(abs(y)<6.9)&np.isfinite(ref)).ravel()
    z=cube.reshape(len(cube),-1)
    weight=1/np.sqrt(np.maximum(ref,100).ravel())
    m=col[kept]*weight[kept,None]
    beta=np.linalg.lstsq(m,z[:,kept].T*weight[kept,None],rcond=None)[0]
    return cube-(col@beta).T.reshape(cube.shape)

def diff(p, e):
    with zipfile.ZipFile(p) as z:
        n=next(q for q in z.namelist() if q.endswith('.fits'))
        with fits.open(BytesIO(z.read(n)), memmap=False) as h:
            d=h[1].data
            xy=WCS(h[2].header).all_world2pix([[e['ra'],e['dec']]],0)[0]
            t=np.array(d['TIME'],float) + 2457000
            quality=d['QUALITY']
            image=np.array(d['FLUX'],float)
    g=(quality==0)&np.isfinite(t)&np.all(np.isfinite(image),axis=(1,2))
    if g.sum()<100:
        raise ValueError("not enough usable cadences")
    t,image = t[g],image[g]
    ref=np.median(image,axis=0)
    subtract=transform(image,ref,xy)
    x,y=coords(ref.shape,xy)
    def metric(offsets,width=.9):
        rr=(x-offsets[0])**2+(y-offsets[1])**2
        w=np.exp(-rr/(2*width**2))
        w[rr>(width*3)**2]=0
        return np.einsum('tyx,yx->t',subtract,w/w.sum()) / np.sum((w/w.sum())**2)
    offsets=[(0,0),(4,0),(-4,0),(0,4),(0,-4),(4,4),(-4,-4)]
    flux=np.column_stack([metric(q) for q in offsets])
    print(e['name'],str(p.name),len(t),'xy',xy,'peak',e['modeled_peak_jd'],"range",utc(min(t)),utc(max(t)),flush=True)
    results=[]
    bins=np.unique(np.floor(t-0.5)+0.5)
    for j in bins:
        sel=(t>=j)&(t<j+1)
        if sel.sum()<20:continue
        avg=np.median(flux[sel],axis=0)
        results.append([j,*avg.tolist()])
        print(utc(j),sel.sum(),' '.join(f'{a:6.2f}' for a in avg),flush=True)
    sample=e["modeled_peak_jd"]
    on=np.abs(t-sample)<1.5
    away=(abs(t-sample)>8)&(abs(t-sample)<17)
    if on.sum()>30 and away.sum()>30:
        d=np.median(subtract[on],axis=0)-np.median(subtract[away],axis=0)
        peak_y,peak_x=np.unravel_index(np.argmax(gaussian_filter(d,0.8)),d.shape)
        print('ON-OFF peak pix:',(peak_x,peak_y),'target dev px',np.hypot(peak_x-xy[0],peak_y-xy[1]),'pixels center',d[6:11,6:11].round(3),flush=True)
    np.savez_compressed(ROOT/f"{e['name']}_diff_evidence.npz",t=t,coordinates=xy,flux=flux,bins=results,ref=ref)
if __name__=='__main__':
    events={e['name']:e for e in json.loads((ROOT/'ranked_s56.json').read_text())}
    for path in sorted(ROOT.glob('*cut15.zip')):
        try:
            diff(path,events[path.name.split('_')[0]])
        except Exception as err:
            print(path.name,err,flush=True)

