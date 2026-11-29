import numpy as np, re, os
def dims(path):
    t=open(path.replace('.IMG','.LBL'),encoding='latin1').read()
    L=int(re.search(r'^\s*LINES\s*=\s*(\d+)',t,re.M).group(1)); S=int(re.search(r'^\s*LINE_SAMPLES\s*=\s*(\d+)',t,re.M).group(1))
    return L,S
def lo_array(path):
    L,S=dims(path); n=os.path.getsize(path)//2
    if n!=L*S: L=n//S
    return np.memmap(path,dtype='<u2',mode='r',shape=(L,S))
def bin_lo(path,f=4):
    a=lo_array(path); h,w=a.shape[0]//f*f,a.shape[1]//f*f
    out=np.empty((h//f,w//f),np.float32)
    for i in range(0,h,4096):
        blk=a[i:i+4096,:w].astype(np.float32); hh=blk.shape[0]//f*f
        out[i//f:(i+hh)//f]=blk[:hh].reshape(hh//f,f,w//f,f).mean(axis=(1,3))
    return out
