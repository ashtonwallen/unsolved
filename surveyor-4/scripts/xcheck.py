"""Cross-frame check of a candidate: fetch small strips around (lat,lon) from every NAC frame covering it,
show north-up chips. usage: xcheck.py NAME LAT LON [meters=120] [mininc=0]"""
import sys, os, json, re, numpy as np, cv2, urllib.request
from matplotlib.path import Path
sys.path.insert(0,os.path.dirname(__file__))
from softlib import to8, hp
name,lat,lon=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]); M=float(sys.argv[4]) if len(sys.argv)>4 else 120; mininc=float(sys.argv[5]) if len(sys.argv)>5 else 0
BASE='https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/'
DD='../data/nac_soft'; CD=f'{DD}/chips'; os.makedirs(CD,exist_ok=True)
idx=json.load(open('../data/nac_index.json'))
def label(d):
    fn=f'{DD}/{d["id"]}.xml'
    if not os.path.exists(fn): urllib.request.urlretrieve(BASE+d['path'].split('/',1)[1].replace('.IMG','.xml'),fn)
    x=open(fn,encoding='utf8').read(); a=x[x.index('<Array_2D_Image>'):]
    off=int(re.search(r'<offset unit="byte">(\d+)',a).group(1)); el=[int(v) for v in re.findall(r'<elements>(\d+)',a)[:2]]
    return off,el[0],el[1],float(re.search(r'<scaling_factor>([^<]+)',a).group(1))
def corners(d,northup):
    c=np.array(d['corners']); top=c[np.argsort(-c[:,0])[:2]]; bot=c[np.argsort(c[:,0])[:2]]
    NE,NW=top[np.argsort(-top[:,1])]; SE,SW=bot[np.argsort(-bot[:,1])]
    return (NE,NW,SE,SW) if northup else (SW,SE,NW,NE)
def inv(d,northup,lat,lon):
    A,B,C,D=corners(d,northup); u,v=0.5,0.5; t=np.array([lat,lon])
    f=lambda u,v:(1-u)*(1-v)*A+(1-u)*v*B+u*(1-v)*C+u*v*D
    for _ in range(30):
        r=f(u,v)-t; e=1e-4
        J=np.c_[(f(u+e,v)-f(u,v))/e,(f(u,v+e)-f(u,v))/e]
        du,dv=np.linalg.solve(J,r); u-=du; v-=dv
    return u,v
tiles=[]
for d in sorted(idx,key=lambda d:d['date']):
    c=np.array(d['corners']); cc=c.mean(0); ang=np.arctan2(c[:,0]-cc[0],c[:,1]-cc[1])
    if not Path(c[np.argsort(ang)]).contains_point((lat,lon)) or d['inc']<mininc or d['inc']>88 or d['res']>1.3: continue
    nu=d['naz']>180; u,v=inv(d,nu,lat,lon)
    off,nl,ns,sc=label(d); L=int(u*nl); S=int(v*ns)
    h=int((M/2+250)/d['res'])
    a0,a1=max(0,L-h),min(nl,L+h); fn=f'{CD}/{d["id"]}_{name}.npy'
    if not os.path.exists(fn):
        req=urllib.request.Request(BASE+d['path'].split('/',1)[1],headers={'Range':f'bytes={off+a0*ns*2}-{off+a1*ns*2-1}'})
        np.save(fn,np.frombuffer(urllib.request.urlopen(req,timeout=300).read(),'<i2').reshape(a1-a0,ns))
    a=np.load(fn).astype(np.float32)*sc; a[a<-1]=np.nan
    r,cx=L-a0,S
    if nu: a=np.fliplr(a); cx=ns-1-S
    else: a=np.flipud(a); r=(a1-a0)-1-r
    w=int(M/2/d['res']); ch=np.full((2*w,2*w),np.nan,np.float32)
    ys,xs=max(0,r-w),max(0,cx-w); ye,xe=min(a.shape[0],r+w),min(a.shape[1],cx+w)
    if ye<=ys or xe<=xs: continue
    ch[ys-(r-w):ye-(r-w),xs-(cx-w):xe-(cx-w)]=a[ys:ye,xs:xe]
    t=cv2.resize(to8(ch,0.5,99.5),(300,300),interpolation=cv2.INTER_AREA); t=cv2.cvtColor(t,cv2.COLOR_GRAY2BGR)
    cv2.putText(t,f"{d['id'][:11]} {d['date'][:4]} i{d['inc']:.0f} {'E' if d['morning'] else 'W'}sun {d['res']:.2f}m",(2,12),0,0.38,(0,255,255),1)
    tiles.append(t); print(d['id'],d['date'].strip(),'inc',d['inc'],'res',d['res'],'raw line,sample',L,S)
cols=4; rows=(len(tiles)+cols-1)//cols
while len(tiles)<rows*cols: tiles.append(np.zeros((300,300,3),np.uint8))
cv2.imwrite(f'../out/soft/xcheck_{name}.png',np.vstack([np.hstack(tiles[r*cols:(r+1)*cols]) for r in range(rows)]))
