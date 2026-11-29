import sys, numpy as np
from PIL import Image
def load(p, w=None):
    a=np.array(Image.open(p)).astype(np.float32)
    lo,hi=np.percentile(a[a>0],[1,99.5]) if (a>0).any() else (0,1)
    a=np.clip((a-lo)/(hi-lo+1e-6),0,1)*255
    im=Image.fromarray(a.astype(np.uint8))
    if w: im=im.resize((w,int(im.height*w/im.width)))
    return im
if __name__=='__main__':
    out=sys.argv[1]; w=int(sys.argv[2]); files=sys.argv[3:]
    ims=[load(f,w) for f in files]
    H=max(i.height for i in ims); W=Image.new('L',(sum(i.width+8 for i in ims),H),255)
    x=0
    for i in ims: W.paste(i,(x,0)); x+=i.width+8
    W.save(out)
