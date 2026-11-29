from pathlib import Path
import requests
import rasterio
from rasterio.windows import Window
from rasterio.warp import transform
from urllib.parse import urlparse
base="https://planetarycomputer.microsoft.com"
q=requests.get(base+"/api/stac/v1/search", params={"collections":"landsat-c2-l2","bbox":"49.583,39.56,49.599,39.575","datetime":"2023-02-14T00:00:00Z/2023-02-14T23:59:59Z"}, timeout=15).json()
f=q["features"][1]
print(f["id"],f["assets"]["nir08"]["href"], f["assets"]["nir08"].get("raster:bands"))
href=f["assets"]["nir08"]["href"]
p=urlparse(href)
san=p.hostname.split(".")[0]
container=p.path.split("/")[1]
token=requests.get(base+f"/api/sas/v1/token/{san}/{container}",timeout=15).json()["token"]
v=href+"?"+token
resp = requests.get(v,headers={"Range":"bytes=0-100"}, stream=True, timeout=15)
print(resp.status_code,resp.headers.get("Content-Range"),resp.headers.get("Content-Length"));resp.close()
with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY=2, GDAL_HTTP_TIMEOUT=12):
    with rasterio.open(v) as ds:
        x,y=transform("EPSG:4326", ds.crs, [49.58986], [39.56667])
        row,col=ds.index(x[0],y[0]); w=Window(col-25,row-25,51,51)
        ar=ds.read(1,window=w,boundless=True)
        print(row,col,ds.width,ds.height,ar.shape,ar.min(),ar.max(),ar[25,25])
