"""Compare the bright Gromov feature with red-brightness-matched local samples."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

import cv2
import numpy as np
import rasterio
from rasterio.windows import Window

history=Path(__file__).resolve().parent
info=json.loads((history/"gromov_repeat_alignment.json").read_text())
targets=np.array(info["COG_comparison_feature_xy"])

def assess(observation):
    entry=info["color"][observation]
    matrix=np.array(entry["source_to_repeat_matrix"])
    points=np.array(entry["initial_COG_pixel_xy"])+(targets @ matrix[:,:2].T+matrix[:,2]-520)*.25/entry["native_pixel_scale"]
    center=200
    size=center*2
    x0,y0=np.floor(points[2]-center).astype(int)
    with rasterio.open(entry["url"]) as ds:
        array=ds.read(window=Window(x0,y0,size,size)).astype(np.float64)
        scales=np.array(ds.scales)
        offsets=np.array(ds.offsets)
    valid=np.all(array>3,axis=0)
    samples=array*scales[:,None,None]+offsets[:,None,None]
    samples[:,~valid]=0
    filtered=np.array([cv2.blur(band,(5,5)) for band in samples])
    mask=cv2.blur(valid.astype(np.float32),(5,5))>.999
    x,y=np.meshgrid(np.arange(size),np.arange(size))
    spot=np.sqrt((x-center)**2+(y-center)**2)
    surroundings=(spot>20)&mask&(x%5==2)&(y%5==2)
    reference=surroundings&(spot<93)
    shine=filtered[1,center,center]
    brightness_matched = reference & (np.abs(filtered[1]/shine-1)<.04)
    if brightness_matched.sum()<24:
        raise RuntimeError(f"{observation} has too few reference patches")
    comparator=filtered[:,brightness_matched]
    ratios=comparator[[0,2],:]/comparator[1,:]
    percentiles=np.percentile(ratios,[5,50,95],axis=1).T

    # Match the local red-image gradient at the same 5x5 photometry scale,
    # including its direction. Use the bandwise-valid 9x9 stencils only.
    red=filtered[1]
    gx=cv2.Sobel(red,cv2.CV_64F,1,0)
    gy=cv2.Sobel(red,cv2.CV_64F,0,1)
    strength=np.hypot(gx,gy)
    tx,ty=gx[center,center],gy[center,center]
    target_strength=np.hypot(tx,ty)
    directional=gx*tx+gy*ty > np.cos(np.deg2rad(45))*strength*target_strength
    grad_valid=cv2.blur(valid.astype(np.float32),(9,9))>.999
    gradient_control=surroundings & (spot<193) & grad_valid & directional & (strength>.5*target_strength) & (strength<2*target_strength)
    context_comparator={}
    for tolerance in (.04,.08,.12):
        control=gradient_control & (np.abs(red/shine-1)<tolerance)
        cmp=filtered[:,control]
        if cmp.shape[1]:
            quotient=cmp[[0,2],:]/cmp[1,:]
            center_ratio=filtered[[0,2],center,center]/shine
            context_comparator[str(tolerance)]={"samples": int(control.sum()),
               "quantile": (quotient<center_ratio[:,None]).mean(axis=1).tolist(),
               "local_median": np.median(quotient,axis=1).tolist()}
        else:
            context_comparator[str(tolerance)]={"samples":0}
    captures=[]
    for shift_y in (-2,0,2):
        for shift_x in (-2,0,2):
            v=filtered[:,center+shift_y,center+shift_x]
            ratio=v[[0,2]]/v[1]
            quant=(ratios<ratio[:,None]).mean(axis=1)
            captures.append({"dx":shift_x,"dy":shift_y,"ratios_I_R_and_BG_R":ratio.tolist(),"local_quantile":quant.tolist()})
    return {"observation":observation,"spot_native_pixel_xy":points[2].tolist(),"samples":int(brightness_matched.sum()), "red_gradient_matched":context_comparator,
            "band_scales":scales.tolist(),"band_offsets":offsets.tolist(),"comparison_ratio_q05_q50_q95":percentiles.tolist(),
            "measurements":captures}

if __name__=="__main__":
    with ThreadPoolExecutor() as pool:
        output=list(pool.map(assess,[obs for obs in info["color"] if info["color"][obs]["valid_all_bands"]]))
    (history/"gromov_color_comparison.json").write_text(json.dumps(output,indent=2)+"\n")
    for entry in output:
        print(entry["observation"],"n",entry["samples"],"range",entry["comparison_ratio_q05_q50_q95"],"center",entry["measurements"][4])
        print("brightness and gradient controls", entry["red_gradient_matched"])
        ranks=np.array([p["local_quantile"] for p in entry["measurements"]])
        print("registration sensitivity min/max quantile",ranks.min(axis=0),ranks.max(axis=0))
