"""Search original low-resolution 2014 volunteer frames for IKI Figure 2."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import math
import tempfile

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window

history = Path(__file__).resolve().parent
image_color = cv2.imread(str(history / "iki-konkov-original.png"))
image = cv2.cvtColor(image_color,cv2.COLOR_BGR2GRAY)
red = ((image_color[:,:,2].astype(int)-image_color[:,:,1])>60).astype(np.uint8)
image = cv2.inpaint(image,cv2.dilate(red,np.ones((3,3),np.uint8)),2,cv2.INPAINT_TELEA)
template_center = np.array((image.shape[1]/2,image.shape[0]/2))
feature_centers = np.array(((148.,132.),(462.,394.)))
candidates = ("ESP_026943_1560", "ESP_031822_1560", "ESP_026376_1555")

def highpass(a, sigma):
    f=a.astype(np.float32)
    return f-cv2.GaussianBlur(f,(0,0),sigma)

def pattern(scale, angle, extent):
    m=cv2.getRotationMatrix2D(tuple(template_center),angle,scale)
    w,h=np.maximum((np.array((image.shape[1],image.shape[0]))*scale*extent).astype(int),10)
    m[:,2] += np.array((w/2,h/2))-template_center
    patch=cv2.warpAffine(image,m,(w,h),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REFLECT101)
    return patch,m

def ranked_maxima(data, coeff, angles, scales, extent):
    if np.std(data)<0.1: return []
    hp=highpass(data,max(1.35,20/coeff))
    validity=cv2.integral((data>2).astype(np.uint8),sdepth=cv2.CV_32S)
    results=[]
    for angle in angles:
        for scale in scales:
            pat,m=pattern(float(scale)/coeff,float(angle),extent)
            h,w=pat.shape
            ncc=cv2.matchTemplate(hp,highpass(pat,max(1.35,20/coeff)),cv2.TM_CCOEFF_NORMED)
            c=validity[h:,w:]+validity[:-h,:-w]-validity[h:,:-w]-validity[:-h,w:]
            ncc[c<.97*(w*h)]=-1
            ncc[~np.isfinite(ncc)]=-1
            _,top,_,(x,y)=cv2.minMaxLoc(ncc)
            results.append((float(top),(x,y),float(scale),float(angle),m))
    return sorted(results,key=lambda r:r[0],reverse=True)

def observation_url(obs):
    p=obs+"_RED"
    return f"https://astrogeo-ard.s3-us-west-2.amazonaws.com/mars/mro/hirise/uncontrolled/{p}/{p}.tif"

def scan(obs):
    path=Path(tempfile.gettempdir())/(obs+"_konkov_overview.npz")
    url=observation_url(obs)
    factor=8
    if path.exists():
        archive=np.load(path)
        data = archive["data"]
    else:
        with rasterio.open(url) as ds:
            data=ds.read(1,out_shape=(math.ceil(ds.height/factor),math.ceil(ds.width/factor)),resampling=Resampling.average)
        np.savez_compressed(path,data=data)
    print(obs, data.shape, flush=True)
    angles=(0.,-7.,7.,180.,173.,187.)
    scales=(.25,.30,.35,.40,.45,.50,.55,.60,.65,.70,.75,.80,.85,.90,1.0,1.1)
    ranked=ranked_maxima(data,factor,angles,scales,.75)
    print(obs,[(round(v,4),xy,s,t) for v,xy,s,t,_ in ranked[:5]],flush=True)
    chosen=[]
    for score, (x,y), scale, angle, _ in ranked:
        x0,y0=x*factor,y*factor
        if any(math.hypot(x0-r[0],y0-r[1])<400 for r in chosen):
            continue
        chosen.append((x0,y0,scale,angle))
        if len(chosen)==3: break
    max_result=None
    with rasterio.open(url) as ds:
        for x,y,scale,angle in chosen:
            corner=(max(0,x-310),max(0,y-310))
            roi=ds.read(1,window=Window(*corner,min(1080,ds.width-corner[0]),min(1080,ds.height-corner[1])))
            local=ranked_maxima(roi,1,np.arange(angle-7,angle+7.1,1),np.arange(scale-.045,scale+.0451,.01),.73)
            ncc,xy,scale,angle,m=local[0]
            points=feature_centers @ m[:,:2].T + m[:,2] + np.array(corner) + np.array(xy)
            print(obs, "fine", ncc, points.tolist(), scale,angle,flush=True)
            if max_result is None or ncc>max_result[0]: max_result=(ncc,points,scale,angle)
        ncc,points,scale,angle=max_result
        projected=[ds.transform*(float(x)+.5,float(y)+.5) for x,y in points]
        lon_lat=np.degrees(np.array(projected)/3396190)
        lon_lat[:,0]%=360
    result = {"observation":obs,"ncc":ncc,"url":url,"match_accepted":ncc>=.6}
    if result["match_accepted"]:
        result.update(points_xy_cog=points.tolist(),points_lon_lat=lon_lat.tolist(),scale=scale,angle=angle)
    return result

def main():
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=3) as pool:
        output=list(pool.map(scan,candidates))
    print(json.dumps(output,indent=2),flush=True)
    (history/"konkov_search_diagnostics.json").write_text(json.dumps(output,indent=2)+"\n")

if __name__=="__main__":
    main()
