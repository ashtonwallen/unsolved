"""Enlarged pre | LO5 | NAC chips (b2, north up) for selected candidates. usage: zoom_cands.py cands.json idx,idx out.png"""
import sys, json, numpy as np, cv2
C=json.load(open(sys.argv[1])); idx=[int(i) for i in sys.argv[2].split(',')]; R=28; Z=5; rows=[]
for i in idx:
    c=C[i]; d=np.load(c['tile']); y0,x0=map(int,c['tile'].split('t_')[1][:-4].split('_')); y,x=c['y']-y0,c['x']-x0
    ims=[]
    for k in [c['pre'],'5114_H3','nac']:
        a=np.pad(d[k],R,mode='edge')[y:y+2*R,x:x+2*R] if k in d.files else np.zeros((2*R,2*R))
        lo,hi=np.percentile(a,[1,99]); ims.append((np.clip((a-lo)/(hi-lo+1e-6),0,1)*255).astype(np.uint8)[::-1])
    row=np.concatenate([np.pad(im,((0,0),(0,2)),constant_values=255) for im in ims],1)
    row=cv2.resize(row,None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC); cv2.putText(row,str(i),(5,20),0,0.6,255,1); rows.append(row)
cv2.imwrite(sys.argv[3],np.concatenate(rows,0)); print('ok')
