import numpy as np
SCALE=3.05185094759972e-05
def load_nac(path, lines=None, samples=5064):
    n=(np.fromfile(path,dtype='<i2',count=0) if False else None)
    import os
    size=os.path.getsize(path); nl=(size-samples)//(samples*2) if lines is None else lines
    m=np.memmap(path,dtype='<i2',mode='r',offset=samples*2 if False else 0)
    return m
def nac_array(path, samples=5064):
    import os
    size=os.path.getsize(path)
    # header offset: label says image object offset; find by size
    nl=size//(samples*2)
    off=size-nl*samples*2
    a=np.memmap(path,dtype='<i2',mode='r',offset=off,shape=(nl,samples))
    return a
def block(a,f):
    h,w=a.shape[0]//f*f,a.shape[1]//f*f
    return a[:h,:w].reshape(h//f,f,w//f,f).astype(np.float32).mean(axis=(1,3))
