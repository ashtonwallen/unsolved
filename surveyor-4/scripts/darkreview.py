"""darkreview.py q DV FID:TAG ...: spots passing the injection-based rule inside the padded ellipse, montage
(30 m crop | 150 m context) and list -> ../out/soft/darkrev_{n}.png, darkcands.json. Known S6 spots are excluded."""
import sys, json, numpy as np, cv2
from softlib import *
q,DV=float(sys.argv[1]),float(sys.argv[2]); S6=(0.4742,358.5725)
cands=[]; tiles=[]
def tile(A,r,c,half,res,T,lo,hi):
    h=int(half/res); ch=A[max(0,r-h):r+h,max(0,c-h):c+h]; ch=np.nan_to_num(ch/np.nanmedian(A[max(0,r-int(40/res)):r+int(40/res),max(0,c-int(40/res)):c+int(40/res)]),nan=1)
    t=np.clip((ch-lo)/(hi-lo)*255,0,255).astype(np.uint8); return cv2.cvtColor(cv2.resize(t,(T,T),interpolation=cv2.INTER_NEAREST if h*2<T else cv2.INTER_AREA),cv2.COLOR_GRAY2BGR)
for a in sys.argv[3:]:
    fid,tag=a.split(':'); z=np.load(f'../out/soft/dark_{fid}_{tag}.npz'); j=np.load(f'../out/soft/darkinj_{fid}.npz')
    t=[np.nanquantile(j['v'],q)+DV,np.nanquantile(j['br'],q),np.nanquantile(j['tex'],q)]
    p=(z['v']<=t[0])&(z['br']<=t[1])&(z['tex']<=t[2])&(z['ann']>=0.92)&(z['area']<=30)&z['inp']
    s6d=np.hypot(z['lat']-S6[0],(z['lon']-S6[1]))*30323; p&=s6d>300
    idx=np.where(p)[0]; A,m=load(fid,tag); res=float(z['res'])
    for i in idx[np.argsort(z['v'][idx])]:
        r,c=int(z['r'][i]),int(z['c'][i]); k=len(cands)
        cands.append(dict(k=k,fid=fid,tag=tag,r=r,c=c,v=round(float(z['v'][i]),3),br=round(float(z['br'][i]),3),tex=round(float(z['tex'][i]),3),lat=round(float(z['lat'][i]),4),lon=round(float(z['lon'][i]),4),in3=bool(z['in3'][i]),inc=float(z['inc'])))
        x=tile(A,r,c,15,res,150,0.4,1.6); y=tile(A,r,c,75,res,150,0.6,1.4)
        cv2.putText(x,f"{k} {fid[:-2][-6:]}{fid[-2:]} {z['inc']:.0f}",(2,11),0,0.35,(0,255,255),1); cv2.putText(x,f"v{z['v'][i]:.2f} {'3s' if z['in3'][i] else 'pad'}",(2,146),0,0.35,(0,255,255),1)
        tiles.append(np.hstack([x,y]))
    print(f'{fid} {z["inc"]:.0f} deg: thresholds v<={t[0]:.3f} br<={t[1]:.3f} tex<={t[2]:.3f}; {len(idx)} spots in padded ellipse ({int(z["in3"][idx].sum())} in 3 sigma)')
json.dump(cands,open('../out/soft/darkcands.json','w'),indent=0)
while len(tiles)%5: tiles.append(np.zeros((150,300,3),np.uint8))
for n in range(0,len(tiles),40):
    cv2.imwrite(f'../out/soft/darkrev_{n//40}.png',np.vstack([np.hstack(tiles[i:i+5]) for i in range(n,min(n+40,len(tiles)),5)]))
print('total',len(cands),'pages',(len(tiles)+39)//40)
