"""Measure screening sensitivity to a synthetic exact terrain template on real backgrounds."""

import json
import math

import cv2
import numpy as np

from crater_scan import FRAMES, ROOT, align_to, load
from regional_scan import clip
from terrain_match import projection, score_map, terrain_interpolator


def main():
    products = ("M114362299LC","M1471857800RC")
    frames = [load(next(FRAMES.glob(f"{n}*62.081366-18.840320.npz"))) for n in products]
    frames[1]=align_to(frames[0],frames[1])
    model=terrain_interpolator()
    kernels=[projection(frame,model,1,0) for frame in frames]
    sensitivity={}
    padding, threshold, count = 42, .48, 300
    contact=frames[0].valid & frames[1].valid
    margin = padding+4
    allowed = cv2.erode(contact.astype(np.uint8),np.ones((2*margin+1,2*margin+1),np.uint8))
    allowed[:margin,:]=allowed[-margin:,:]=allowed[:,:margin]=allowed[:,-margin:]=0
    permitted=np.flatnonzero(allowed.ravel())
    rng = np.random.default_rng(19661224)
    indices=rng.choice(permitted,size=count,replace=False)
    gains=(0.,.6,1.,1.5,2.)
    observed={g:[] for g in gains}
    difference={g:[] for g in gains}
    impulse=[]
    for f,k in zip(frames,kernels):
        angle=math.radians(f.feature["properties"]["incidence_angle"])
        impulse.append(k*(math.tan(angle)/(1+math.cos(angle))))
    difference_template=impulse[0]-impulse[1]
    dh,dw=np.array(difference_template.shape)//2
    for index in indices:
        y,x=np.unravel_index(index,contact.shape)
        bounds=x-padding,y-padding,x+padding+1,y+padding+1
        patches=[clip(f,bounds) for f in frames]
        for gain,results in observed.items():
            maps,normalized=[],[]
            for p,k,template in zip(patches,kernels,impulse):
                copy=clip(p,(0,0,p.image.shape[1],p.image.shape[0]))
                hy,hx = (np.array(k.shape)//2).tolist()
                crop=np.s_[padding-hy:padding+hy+1,padding-hx:padding+hx+1]
                lm=copy.image[padding-26:padding+27,padding-26:padding+27]
                copy.image[crop] += gain*float(np.median(lm))*template
                maps.append(score_map(copy,k,True))
                background=cv2.GaussianBlur(copy.image,(0,0),13)
                normalized.append(copy.image/np.maximum(background,1))
            a,b = (score[padding-2:padding+3,padding-2:padding+3] for score in maps)
            recovered=float(np.sqrt(np.maximum(0,a)*cv2.dilate(np.maximum(0,b),np.ones((5,5),np.uint8))).max())
            results.append(recovered)
            v=cv2.matchTemplate(normalized[0]-normalized[1],difference_template,cv2.TM_CCOEFF_NORMED)
            difference[gain].append(float(v[padding-dh-2:padding-dh+3,padding-dw-2:padding-dw+3].max()))
    for gain,values in observed.items():
        sensitivity[gain]={"count":sum(v>=threshold for v in values),"median_score":float(np.median(values))}
    # The two methods are compared at their own empirical 99th-percentile null cutoffs.
    null_threshold = [float(np.quantile(item[0.],.99)) for item in (observed,difference)]
    comparison={name:{"threshold":cut,"count_at_or_above":{g:sum(v>=cut for v in vals) for g,vals in source.items()}}
                for name,source,cut in zip(("two_frame_shape","albedo_subtracted"),(observed,difference),null_threshold)}
    result={"synthetic_injection_positions":count,"geometry_threshold":threshold,
            "known_xy_tolerance_px":2,"exact_model_scale":1,"score_by_relative_contrast":sensitivity}
    result["empirical_null_comparison"]=comparison
    print(json.dumps(result,indent=2),flush=True)
    (ROOT/"results"/"sensitivity.json").write_text(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
