from pathlib import Path
from io import StringIO
import math
import requests
import numpy as np
from pyproj import Geod
url='https://oceanwatch.pifsc.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s.csv?z[(42.30):1:(42.95)][(-71.00):1:(-69.90)]'
p=Path("etopo-cape-ann.csv")
if not p.exists():
    r=requests.get(url,timeout=28)
    print(r.status_code,len(r.content),flush=True)
    r.raise_for_status()
    p.write_bytes(r.content)
data = np.genfromtxt(p, delimiter=',',skip_header=2)
lat,lon,height=data.T
g=Geod(ellps='WGS84')
for title, origin in (('Cape Ann Light',(-70-34/60-29.763/3600, 42+38/60+12.479/3600)),
                      ('Straitsmouth Island Light',(-70.5890,42.6624)),
                      ('Cape Ann Lighted Whistle Buoy',(-70-31.2/60,42+37.9/60))):
    dist=g.inv(np.full(lon.shape,origin[0]),np.full(lat.shape,origin[1]),lon,lat)[2]/1852
    hits=height<=-121.92
    print(title,'minimum distance to >=400 ft',float(np.min(dist[hits])),'nm')
    for low,high in [(4*1609.344/1852,6*1609.344/1852),(4,6),(0,7)]:
        mask=(dist>=low)&(dist<=high)
        print(low,high,'range nm, max depth m',float(-height[mask].min()),'cells',int(mask.sum()))
