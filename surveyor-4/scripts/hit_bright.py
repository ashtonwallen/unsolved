"""Brightness test for lander-like hits: register from the 81 deg source into 44/31 deg +X images (preg.py),
peak brightness (3x3 mean / 61 px local mean) within 20 m, percentile among bright spots; figure with S6 reference."""
import json, subprocess, re, numpy as np, cv2, sys
from softlib import *
HITS={'#0':(6633,65,0.4136),'#1':(17108,4485,0.6041),'#2':(5534,1186,0.3936),'#5':(2529,2143,0.3389),'#14':(6242,3229,0.4065)}
TG=[('M1521794428LC',44),('M1376461005LC',31)]
S6={'M1521794428LC':('ab6',992,1447),'M1376461005LC':('ab6',1183,1385)}
def reg(sy,sx,tf,tt):
    out=subprocess.run(['uv','run','python','preg.py','M131657295RC','ell2',str(sy),str(sx),tf,tt,'1','hit','0.25'],capture_output=True,text=True).stdout
    r=re.search(r'RESULT \S+ raw strip row (-?\d+) sample (-?\d+)\s+final ncc ([-\d.]+)',out); lv=re.findall(r'ncc ([-\d.]+) 2nd',out)
    return int(r.group(1)),int(r.group(2)),float(r.group(3)),lv
def bright(fid,tag,y,x):
    I,m=load_raw(fid,tag); res=m['res']; V=np.nan_to_num(I,nan=np.nanmedian(I)); y0,x0=max(0,y-800),max(0,x-800)
    S=V[y0:y+800,x0:x+800]; R=cv2.blur(S,(3,3))/np.maximum(cv2.blur(S,(61,61)),1e-6); yy,xx=y-y0,x-x0
    w=int(20/res); sub=R[yy-w:yy+w,xx-w:xx+w]; pk=float(sub.max())
    mx=cv2.dilate(R,np.ones((9,9),np.uint8)); vals=R[(R==mx)&(R>1.05)]; dens=(vals>=pk).sum()/(R.size*res*res/1e6)
    return pk,dens
res={}; rows=[]
for k,(sy,sx,lat) in HITS.items():
    rec=[]
    for tf,inc in TG:
        tt='n' if lat>0.5 else 'ab6'
        ty,tx,nf,lv=reg(sy,sx,tf,tt); pk,dens=bright(tf,tt,ty,tx)
        rec.append(dict(tf=tf,tt=tt,inc=inc,y=ty,x=tx,ncc=nf,levels=lv,peak=pk,dens=dens))
        print(f'{k} -> {tf} ({inc} deg): row {ty} sample {tx}, ncc levels {lv} final {nf:.2f}; peak {pk:.2f}, {dens:.0f}/km2 at least as bright',flush=True)
    res[k]=rec
json.dump(res,open('../out/soft/hit_bright_ell2.json','w'),indent=1)
# figure: rows = S6, hits; cols = 81 source, 44, 31 (50 m chips)
M=50; T=200; cache={}
def chip(fid,tag,y,x):
    if (fid,tag) not in cache: cache[fid,tag]=load(fid,tag)
    A,m=cache[fid,tag]; r,c=orient_rc(m,y,x); h=int(M/2/m['res']); ch=A[max(0,r-h):r+h,max(0,c-h):c+h]; ch=ch/np.nanmedian(ch)
    t=np.clip((np.nan_to_num(ch,nan=1)-0.6)/(1.6-0.6)*255,0,255).astype(np.uint8)
    t=cv2.cvtColor(cv2.resize(t,(T,T),interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR); cv2.circle(t,(T//2,T//2),18,(0,0,255),1); return t
def lab(t,s): cv2.putText(t,s,(3,13),0,0.38,(0,255,255),1); return t
rows.append(np.hstack([lab(chip('M131657295LC','s6m',2474,3463),'Surveyor 6  81 am'),lab(chip('M1521794428LC','ab6',992,1447),'S6 44 am  pk 1.15'),lab(chip('M1376461005LC','ab6',1183,1385),'S6 31 am  pk 1.12')]))
for k,(sy,sx,lat) in HITS.items():
    r=res[k]; rows.append(np.hstack([lab(chip('M131657295RC','ell2',sy,sx),f'{k}  81 am'),*[lab(chip(e['tf'],e['tt'],e['y'],e['x']),f"{k} {e['inc']} am pk {e['peak']:.2f}") for e in r]]))
cv2.imwrite('../out/soft/hits_ell2_bright.png',np.vstack(rows))
