"""fetch_lines.py ID TAG L0 L1 -> data/nac_soft/{ID}_{TAG}.npy/json (raw CDR lines L0..L1 via HTTP range request)"""
import sys, json, os, re, numpy as np, urllib.request
exec(open('soft_fetch2.py').read().split('def ellipse')[0].split('from softlib import rawgeo')[1].replace('from matplotlib.path import Path',''))
exec('def label'+open('soft_fetch2.py').read().split('def label')[1].split('for fid in sys.argv')[0])
fid,tag,a,b=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); d=IDX[fid]; off,nl,ns,sc=label(d); a=max(0,a); b=min(nl,b)
fn=f'{OUT}/{fid}_{tag}.npy'
req=urllib.request.Request(BASE+d['path'].split('/',1)[1],headers={'Range':f'bytes={off+a*ns*2}-{off+b*ns*2-1}'})
arr=np.frombuffer(urllib.request.urlopen(req,timeout=900).read(),'<i2').reshape(b-a,ns); np.save(fn,arr)
json.dump(dict(id=fid,line0=a,line1=b,nl=nl,ns=ns,scale=sc,northup=bool(d['naz']>180),res=d['res'],inc=d['inc'],morning=d['morning']),open(fn.replace('.npy','.json'),'w'))
print(fid,tag,a,b,f'{arr.nbytes/1e6:.0f} MB')
