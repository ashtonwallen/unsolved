"""print review-list entries (same order as soft_review2) with corrected positions. usage: TAG=ell2 shortlist.py FID FA HQ i,j,k"""
import sys, os, json
TAG=os.environ.get('TAG','ell'); MS='' if TAG=='ell' else '_'+TAG
fid,fa,hq,sel=sys.argv[1],sys.argv[2],sys.argv[3],[int(v) for v in sys.argv[4].split(',')]
o=json.load(open(f'../out/soft/{fid}{MS}_measure.json')); t=o['table'][f'{hq}_{fa}']
sv=[c for c in o['cands'] if c['z']>=t['thr'] and c['H']>=t['hcut']]
for i in sel:
    c=sv[i]; print(f"{fid} #{i}: z {c['z']:.1f} H {c['H']:.1f} w {c['w']:.1f} core {c['core']:.2f} ncc {c['ncc']:.2f}  strip row {c['y']} sample {c['x']}  {c['lat']:.4f}N {c['lon']:.4f}E")
