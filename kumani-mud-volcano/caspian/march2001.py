import concurrent.futures
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from pyproj import Transformer
import requests
from scipy import ndimage

base = Path('work/caspian')
sites = {'kumani': (39.5666672, 49.5898615, 110), 'buzovna': (40.56335, 50.12325, 225)}
bands = ('blue','green','red','nir08','swir16','qa_pixel')
signing = 'https://planetarycomputer.microsoft.com/api/sas/v1/sign'
selection = {
    'kumani': ('166033_20010305', '166033_20010321', '166032_20010321',
               '166033_20010329', '166033_20010414', '166033_20010422',
               '167032_20010429', '166033_20010430', '166033_20010524',
               '166033_20010601'),
    'buzovna': ('166032_20010305', '166032_20010321', '166032_20010329',
                '166032_20010406', '166032_20010414', '166032_20010422',
                '166032_20010430', '166032_20010524', '166032_20010601'),
}

def get_band(feature, band, site):
    lat, lon, size = sites[site]
    uri = feature['assets'][band]['href']
    token = (base / '.prior-landsat-token').read_text().lstrip('?')
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',
                     GDAL_HTTP_CONNECTTIMEOUT='8', GDAL_HTTP_TIMEOUT='25'):
        with rasterio.open(uri + '?' + token) as source:
            xy = Transformer.from_crs('EPSG:4326',source.crs,always_xy=True).transform(lon,lat)
            row,col = source.index(*xy)
            window = rasterio.windows.Window(col-size,row-size,2*size+1,2*size+1)
            chip = source.read(1,window=window,boundless=True)
            return chip, source.window_transform(window)

def load(feature, site):
    identifier = feature['id']
    cache = base / f'prior-landsat-{site}-{identifier}.npz'
    if cache.exists():
        with np.load(cache) as data:
            return [data[band] for band in bands], data['transform']
    arrays = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        futures = {pool.submit(get_band,feature,band,site): band for band in bands}
        for future in concurrent.futures.as_completed(futures):
            try:
                chip, transform = future.result()
                arrays[futures[future]] = chip
            except Exception as error:
                print('Asset error',identifier,futures[future],str(error)[:140],flush=True)
                raise
    np.savez_compressed(cache, **arrays, transform=tuple(transform))
    print('Saved',site,identifier,flush=True)
    return [arrays[band] for band in bands], transform

def analyze(site, items):
    fig, axes = plt.subplots(3,len(items),figsize=(2.5*len(items),7.9))
    for index,f in enumerate(items):
        identifier = f['id']
        (blue,green,red,nir,swir,qa),_ = load(f,site)
        blue,green,red,nir,swir = [a.astype(float)*0.0000275-0.2 for a in (blue,green,red,nir,swir)]
        rgb = (np.clip((np.stack((red,green,blue), axis=-1)-0.01)/0.15,0,1))**.7
        labels,count = ndimage.label((swir > 0.026)&(nir > 0.055)&((qa & 3)==0),np.ones((3,3)))
        sizes = np.bincount(labels.ravel())
        print(site,identifier, 'qa center',int(qa[qa.shape[0]//2,qa.shape[1]//2]),
              'center nir and swir patch maxima',float(nir[nir.shape[0]//2-30:nir.shape[0]//2+30,nir.shape[1]//2-30:nir.shape[1]//2+30].max()),
              float(swir[swir.shape[0]//2-30:swir.shape[0]//2+30,swir.shape[1]//2-30:swir.shape[1]//2+30].max()),
              sorted(sizes[1:])[-8:],flush=True)
        axes[0,index].set_title(identifier[:4]+' '+f['properties']['datetime'][:10]+ ' '+identifier[12:15],fontsize=9)
        for r,image in enumerate((rgb,nir,swir)):
            axes[r,index].imshow(image,vmin=0.0,vmax=0.13,cmap='gray')
            h = image.shape[0]//2
            axes[r,index].plot(h,h,marker='+',color='red',ms=5)
            axes[r,index].axis('off')
    fig.subplots_adjust(left=0.01,right=0.995,top=0.96,bottom=0.01,wspace=0.03,hspace=0.05)
    fig.savefig(base / f'prior-landsat-{site}-comparison.jpg',dpi=145)
    plt.close(fig)

if __name__=='__main__':
    for site in selection:
        items = json.loads((base/f'prior-landsat-{site}.json').read_text())['features']
        items = [next(item for item in items if match in item['id']) for match in selection[site]]
        analyze(site,items)

