from datetime import date,timedelta
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import requests

base=Path('work/caspian')
k=(39.5616,49.5938)
lat,lon=k
scale=1.125/512
x=(lon+180)/scale; y=(90-lat)/scale
col,row=int(x//512),int(y//512)
px,py=int(x%512),int(y%512)
print(col,row,px,py,flush=True)
layers=['MODIS_Terra_CorrectedReflectance_TrueColor','MODIS_Terra_CorrectedReflectance_Bands721','MODIS_Terra_SurfaceReflectance_Bands121']
first=date(2001,3,4)
days=[first+timedelta(days=i) for i in range(25)]
tasks=[(d,layer) for d in days for layer in layers]
def fetch(pair):
    d,layer=pair
    url=f'https://gibs.earthdata.nasa.gov/wmts/epsg4326/best/{layer}/default/{d}/250m/8/{row}/{col}.jpeg'
    file=base/f'prior-modis-{d}-{layer.split("_")[-1]}.jpg'
    try:
        if not file.exists():
            r=requests.get(url,timeout=18)
            r.raise_for_status()
            file.write_bytes(r.content)
        im=np.asarray(Image.open(file))
        return im[py-13:py+14,px-13:px+14]
    except Exception as e:
        print(d,layer.split('_')[-1],str(e)[:90],flush=True)
        return np.full((27,27,3),0,dtype=np.uint8)
with ThreadPoolExecutor(max_workers=6) as pool: 
    images=list(pool.map(fetch,tasks))
for idx,layer in enumerate(layers):
    fig,ax=plt.subplots(5,5,figsize=(10,10))
    for i,d in enumerate(days):
        a=ax.flat[i]
        a.imshow(images[i*3+idx],interpolation='none')
        a.add_patch(plt.Circle((13.5,13.5),2.1,color='orange',fill=False,linestyle=':',lw=.8))
        a.set_title(str(d),fontsize=9)
        a.axis('off')
    fig.tight_layout()
    fig.savefig(base/f'prior-modis-{layer.split("_")[-1]}-comparison.jpg',dpi=145)
    plt.close(fig)
