"""Visual sanity check: injected craters (4, 8, 12 m) and smudges in a real NAC b2 tile."""
import sys, numpy as np, cv2
sys.path.insert(0,'scripts')
from synth import crater_factor, smudge_factor, paste, sel
f=next(f for f,k in sel if np.load(f)["nac"].shape==(768,768)); d=np.load(f); nac=d['nac'].astype(np.float32)
img=nac.copy()
for i,D in enumerate([4,8,12]): img=paste(img,crater_factor(D),150,150+120*i)
for i,(D,a) in enumerate([(20,-0.1),(20,0.1),(40,-0.1)]): img=paste(img,smudge_factor(D,a),300,150+120*i)
c=img[90:360,90:450]; lo,hi=np.percentile(c,[0.5,99.5]); c=np.clip((c-lo)/(hi-lo)*255,0,255).astype(np.uint8)
cv2.imwrite('out/inject_look.png',cv2.resize(c,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)[::-1])  # flip so north is up
print(f)
