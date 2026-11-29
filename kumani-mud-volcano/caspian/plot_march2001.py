import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from pyproj import Transformer
from scipy.ndimage import label

folder = Path(__file__).parent
scene_ids = [
    'LT05_L2SP_166033_20010305_02_T1',
    'LT05_L2SP_166033_20010321_02_T1',
    'LE07_L2SP_166033_20010414_02_T1',
    'LE07_L2SP_166033_20010430_02_T1',
    'LT05_L2SP_166033_20010524_02_T1',
    'LE07_L2SP_166033_20010601_02_T1',
]
catalog = {f['id']: f for f in json.loads((folder/'prior-landsat-kumani.json').read_text())['features']}
dates = ['5 March', '21 March', '14 April', '30 April', '24 May', '1 June']
region_x = slice(79,164)
region_y = slice(102,187)
target_crs = 32639
geographic = Transformer.from_crs(target_crs,4326,always_xy=True)
results = []
fig = plt.figure(figsize=(14,6.6),facecolor='white')
grid = fig.add_gridspec(2,6,wspace=.05,hspace=.105,left=.055,right=.98,top=.79,bottom=.15)
for col,(date,identifier) in enumerate(zip(dates,scene_ids,strict=True)):
    with np.load(folder/f'prior-landsat-kumani-{identifier}.npz') as scene:
        blue,green,red,swir = [scene[b]*0.0000275-0.2 for b in ('blue','green','red','swir16')]
        rows,cols = np.indices(swir.shape)
        distance = np.hypot(rows-126, cols-123)
        small_box = swir[118:135,115:132]
        dy,dx = np.unravel_index(np.argmax(small_box),small_box.shape)
        row,column = 118+dy,115+dx
        floor = float(np.median(swir[(distance>10)&(distance<18)]))
        peak = swir[row,column]
        compound, _ = label((swir>floor+0.5*(peak-floor))&(distance<12), np.ones((3,3)))
        footprint = int(np.sum(compound==compound[row,column])) if peak-floor>.06 else 0
        t = scene['transform']
        lon,lat = geographic.transform(t[2]+(column+.5)*t[0],t[5]+(row+.5)*t[4])
        source_id = catalog[identifier]['assets']['nir08']['href'].split('/')[-2]
        results.append((date,source_id,*([round(lat,6),round(lon,6)] if footprint else ['','']),
                        round(float(peak),4),round(floor,4),footprint))
    rgb = np.clip((np.stack((red,green,blue),axis=-1)-0.013)/.125,0,1)**.85
    for band,data in enumerate((rgb,swir)):
        ax=fig.add_subplot(grid[band,col])
        ax.imshow(data[region_y,region_x],cmap='gray',vmin=0,vmax=.15,interpolation='none')
        ax.set_xticks([]); ax.set_yticks([])
        for edge in ax.spines.values():
            edge.set_visible(False)
        if band==0:
            ax.set_title(date,size=13,fontweight='bold',pad=9,loc='left',color='#182230')
        if band==1 and col==0:
            ax.plot([6,23],[73,73],lw=2,color='white',solid_capstyle='butt')
            ax.text(14,70,'510 m',color='white',fontsize=9,ha='center',va='bottom')
    if col==0:
        fig.text(.012,.624,'Visible',rotation=90,fontsize=11,color='#344052',ha='left',va='center')
        fig.text(.012,.315,'Short-wave infrared',rotation=90,fontsize=11,color='#344052',ha='left',va='center')

fig.suptitle('Kumani Island was visible 70 days before the recorded eruption',x=.053,y=.96,
             ha='left',fontsize=24,fontweight='bold',color='#182230')
fig.text(.055,.875,'Caspian Sea, Azerbaijan  |  Landsat 5 and 7  |  2001',fontsize=12,color='#344052')
fig.text(.055,.076,'The pale core appears in the same location through spring. Dark water in the infrared images isolates the core from much of the plume.',
         fontsize=11,color='#344052')
fig.text(.055,.042,'The Azerbaijan ecology ministry records the eruption on 30 May, between the last two views. Panels share a 30 m pixel scale and orientation.',
         fontsize=11,color='#344052')
fig.savefig(folder/'kumani-2001-timeline.png',dpi=170)
with (folder/'kumani-2001-core.csv').open('w',encoding='utf-8',newline='') as output:
    writer=csv.writer(output)
    writer.writerow(['date_2001','usgs_product_id','peak_lat','peak_lon','peak_swir_reflectance','local_background_swir','half_contrast_core_pixels_30m'])
    writer.writerows(results)

