"""Side-by-side: Surveyor 6 | A | B in each image (north-up, 50 m chips, same stretch within a row)."""
import json, numpy as np, cv2
from softlib import *
idx={d['id']:d for d in json.load(open('../data/nac_index.json'))}
def locate(d,m,la,lo):
    gy,gx=np.mgrid[0:m['line1']-m['line0']:40,0:m['ns']:40]; L,O=rawgeo(d,m,gy,gx); k=np.argmin((L-la)**2+(O-lo)**2); y,x=int(gy.ravel()[k]),int(gx.ravel()[k])
    gy,gx=np.mgrid[max(0,y-60):y+60,max(0,x-60):min(m['ns'],x+60)]; L,O=rawgeo(d,m,gy,gx); k=np.argmin((L-la)**2+(O-lo)**2); return int(gy.ravel()[k]),int(gx.ravel()[k])
# evening frame: geo + Surveyor-6 offset
m=json.load(open('../data/nac_soft/M1456219989RC_ab6.json')); d=idx['M1456219989RC']; s6p=locate(d,m,0.4742,358.5725); off=(5802-s6p[0],2954-s6p[1])
ev={k:tuple(np.add(locate(d,m,*ll),off)) for k,ll in (('A',(0.3664,358.5278)),('B',(0.3439,358.5225)))}
print('evening S6 offset px',off,ev)
ROWS=[('81 am 2010',('M131657295LC','s6m',2474,3463),('M131657295RC','ell',13354,2115),('M131657295RC','ell',12119,2543)),
      ('74 am 2020',None,('M1350627996LC','ell',9870,1386),('M1350627996LC','ell',10656,1649)),
      ('44 am 2025',('M1521794428LC','ab6',992,1447),('M1521794428LC','ab6',5162,3843),('M1521794428LC','ab6',6025,4168)),
      ('31 am 2021',('M1376461005LC','ab6',1183,1385),('M1376461005LC','ab6',5633,3752),('M1376461005LC','ab6',6548,4063)),
      ('26 am 2024',('M1463249421RC','ab6',1050,1433),('M1463249421RC','ab6',5036,3658),('M1463249421RC','ab6',5859,3957))]
M=50; S=220; cache={}; out=[]
def cut(fid,tag,y,x):
    if (fid,tag) not in cache: cache[fid,tag]=load(fid,tag)
    A,m=cache[fid,tag]; r,c=orient_rc(m,y,x); h=int(M/2/m['res']); ch=A[max(0,r-h):r+h,max(0,c-h):c+h]
    return ch/np.nanmedian(ch)
for lab,*cells in ROWS:
    chs=[cut(*c) if c else None for c in cells]; allv=np.concatenate([c.ravel() for c in chs if c is not None]); lo,hi=np.nanpercentile(allv,[0.5,99.7])
    tiles=[]
    for c,name in zip(chs,('Surveyor 6','A','B')):
        if c is None: t=np.zeros((S,S,3),np.uint8); cv2.putText(t,'S6 not in frame',(30,110),0,0.45,(120,120,120),1)
        else:
            t=np.clip((np.nan_to_num(c,nan=1)-lo)/(hi-lo)*255,0,255).astype(np.uint8); t=cv2.cvtColor(cv2.resize(t,(S,S),interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
            cv2.circle(t,(S//2,S//2),16,(0,0,255),1)
        cv2.putText(t,f'{name}  {lab}',(3,13),0,0.4,(0,255,255),1); tiles.append(t)
    out.append(np.hstack(tiles))
cv2.imwrite('../out/soft/s6_A_B_allframes.png',np.vstack(out))
