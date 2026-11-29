"""List NAC frames covering candidate objects A-D (with a buffer for corner-geometry error)."""
import json, numpy as np
from matplotlib.path import Path
idx=json.load(open('../data/nac_index.json'))
C={'A':(0.3636,358.5279),'B':(0.3861,358.5222),'C':(0.6055,358.4638),'D':(0.5895,358.4986)}
buf=float(__import__('sys').argv[1]) if len(__import__('sys').argv)>1 else 0.0
for k,(la,lo) in C.items():
    print('==',k,la,lo)
    for d in sorted(idx,key=lambda d:d['date']):
        c=np.array(d['corners']); cc=c.mean(0); ang=np.arctan2(c[:,0]-cc[0],c[:,1]-cc[1]); p=Path(c[np.argsort(ang)])
        if not p.contains_point((la,lo),radius=buf) and not p.contains_point((la,lo),radius=-buf): continue
        if d['res']>1.5: continue
        print(f"  {d['id']:16s} {d['date'][:10]} inc {d['inc']:5.1f} res {d['res']:.2f} naz {d['naz']:5.1f} {'morn' if d['morning'] else 'eve '} keys {[x for x in d if x not in ('corners','path')]}" if k=='A' and d is idx[0] else f"  {d['id']:16s} {d['date'][:10]} inc {d['inc']:5.1f} res {d['res']:.2f} naz {d['naz']:5.1f} {'morn' if d['morning'] else 'eve '}")
