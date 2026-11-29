"""Full-res (0.78 m) NAC chip around a Lf/Rf b2 coordinate, north up, east right. usage: half y x out.png [R]"""
import sys, numpy as np, cv2
sys.path.insert(0,'scripts'); from nac import nac_array
half,y,x,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; R=int(sys.argv[5]) if len(sys.argv)>5 else 70
a=nac_array(f"data/nac/M1537000357{'LC' if half=='Lf' else 'RC'}.IMG"); NS=a.shape[1]
L=2*y; S=NS-1-2*x
c=np.asarray(a[L-R:L+R,S-R:S+R],np.float32)[:, ::-1][::-1]   # flip LR (east right) and UD (north up)
c[c<-30000]=np.nan; lo,hi=np.nanpercentile(c,[1,99.5]); im=(np.clip((np.nan_to_num(c,nan=lo)-lo)/(hi-lo),0,1)*255).astype(np.uint8)
im=cv2.resize(im,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC); cv2.drawMarker(im,(2*R*4//2,2*R*4//2),255,cv2.MARKER_CROSS,20,1)
cv2.imwrite(out,im); print(a.shape, 'chip m', 2*R*0.78)
