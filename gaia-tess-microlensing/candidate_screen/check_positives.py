
"""Check narrow time-window differences against the published Gaia23bra features."""
from pathlib import Path
from io import BytesIO
from datetime import datetime,timezone
import sys,zipfile,json
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'deps'))
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter
from quickdiff import transform,coords
e={x['name']:x for x in json.loads((root/'ranked_s56.json').read_text())}
def dt(t):return datetime.fromtimestamp((t-2440587.5)*86400,timezone.utc).strftime('%m-%d %H:%M')
def med(c,s):
 return np.median(c[s],axis=0)
for name in ['Gaia23bra','Gaia24bnd']:
 p=next(root.glob(f'{name}*cut15.zip'))
 with zipfile.ZipFile(p) as z:
  n=next(k for k in z.namelist() if k.endswith('.fits'))
  with fits.open(BytesIO(z.read(n)),memmap=False) as h:
   d=h[1].data
   t=d['TIME']+2457000
   q=d['QUALITY']
   c=np.array(d['FLUX'],float)
   xy=WCS(h[2].header).all_world2pix([[e[name]['ra'],e[name]['dec']]],0)[0]
 for omit in [0,2048]:
  good=((q&~omit)==0)&np.isfinite(t)&np.all(np.isfinite(c),axis=(1,2))
  tt,cc=t[good],c[good]
  ref=np.median(cc,axis=0)
  dc=transform(cc,ref,xy)
  x,y=coords(ref.shape,xy)
  w0=np.exp(-(x*x+y*y)/(2*.8**2))
  w=w0/w0.sum()
  amp=np.einsum('tyx,yx->t',dc,w)/np.sum(w**2)
  peaks=[2460050.88,2460059.22] if name=='Gaia23bra' else [2460483.6297,2460485.02204]
  print(name,'omit flag mask',omit,'n',len(tt),'sky',np.median(ref),'target pos',xy,flush=True)
  for peak in peaks:
   for wide in [.04,.12,.4]:
    r=np.abs(tt-peak)
    mar=(r>.30)&(r<1.3)
    on=r<wide
    if min(on.sum(),mar.sum())<8:print(dt(peak),wide,on.sum(),mar.sum(),flush=True);continue
    cn=med(dc,on)-med(dc,mar)
    sigmap=gaussian_filter(cn,.7)
    close=(abs(x)<5)&(abs(y)<5)
    peak_y,peak_x=np.unravel_index(np.argmax(np.where(close,sigmap,-np.inf)),sigmap.shape)
    print(dt(peak),wide,'on/off',on.sum(),mar.sum(),'amp',round(np.median(amp[on])-np.median(amp[mar]),2),'other max center',round(np.hypot(peak_x-xy[0],peak_y-xy[1]),2),'pixel',cn[np.rint(xy[1]).astype(int),np.rint(xy[0]).astype(int)].round(2),flush=True)
   on0=t[np.argmin(abs(t-peak))]
   print(dt(peak),'quality counts +/-12h',np.unique(q[abs(t-peak)<.5],return_counts=True),'nearest quality',q[np.argmin(abs(t-peak))],flush=True)

