"""multizoom.py CANDS.json k1,k2,... OUT.png FID:TAG ...: register each candidate into each frame (as crosscheck.py)
and show 24 m close-ups side by side, first row Surveyor 6 in the S6 frames for reference."""
import sys, json, numpy as np, cv2
from xlib import *
C=json.load(open(sys.argv[1])); ks=[int(k) for k in sys.argv[2].split(',')]; OUTP=sys.argv[3]; TG=[a.split(':') for a in sys.argv[4:]]
S6POS={'M1376461005LC':(6589,1385),'M1463249421RC':(6302,1433),'M1521794428LC':(6474,1447)}
T=150
def tile(S,r,c,half=12,lab=''):
    A,m,mj,d,ls=S; res=m['res']; w=crop1m(S,r,c,40)
    if w is None: return np.zeros((T,T,3),np.uint8)
    w=w/np.median(w); ch=w[40-half:40+half+1,40-half:40+half+1]
    t=cv2.cvtColor(cv2.resize(np.clip((ch-0.4)/1.2*255,0,255).astype(np.uint8),(T,T),interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
    cv2.putText(t,lab,(2,12),0,0.36,(0,255,255),1); return t
FR={f'{f}:{t}':setup(f,t) for f,t in TG}
for x in C:
    if x['k'] in ks: S=FR.get(f"{x['fid']}:{x['tag']}") or setup(x['fid'],x['tag']); x['tmpl']=prep(crop1m(S,x['r'],x['c'],100))
rows=[]; top=[]
for key,S in FR.items():
    f=key.split(':')[0]
    if f in S6POS: r,c=orient_rc(S[1],*S6POS[f]); top.append(tile(S,r,c,lab=f'S6 {S[1]["inc"]:.0f}'))
    else: top.append(np.zeros((T,T,3),np.uint8))
rows.append(np.hstack(top))
for x in C:
    if x['k'] not in ks: continue
    row=[]
    for key,S in FR.items():
        A,m,mj,d,ls=S; res=m['res']
        if key==f"{x['fid']}:{x['tag']}": row.append(tile(S,x['r'],x['c'],lab=f"#{x['k']} {m['inc']:.0f} src")); continue
        pr,pc=inv(S,np.array([x['lat']]),np.array([x['lon']])); W=crop1m(S,pr[0],pc[0],250)
        if W is None or W.shape[0]<501 or W.shape[1]<501: row.append(np.zeros((T,T,3),np.uint8)); continue
        Rm=cv2.matchTemplate(prep(W),x['tmpl'],cv2.TM_CCOEFF_NORMED); _,mx,_,(px,py)=cv2.minMaxLoc(Rm)
        tr,tc=pr[0]+(py-150)/ls,pc[0]+(px-150)/res; row.append(tile(S,int(round(tr)),int(round(tc)),lab=f"#{x['k']} {m['inc']:.0f} ncc{mx:.2f}"))
    rows.append(np.hstack(row))
cv2.imwrite(OUTP,np.vstack(rows))
