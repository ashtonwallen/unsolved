"""Compare broad historical loss distance with the published wreck depth."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from pyproj import Transformer, Geod
import rasterio
from rasterio.windows import from_bounds, Window
import json

root=Path("usgs_bathy")
with ZipFile("mb_bathy10m.zip") as z:
    for member in z.namelist():
        if member.startswith("mb_bathy10m/") and not member.endswith("/"):
            z.extract(member,root)
origins = {"Cape Ann Light": (-70-34/60-29.763/3600, 42+38/60+12.479/3600),
           "Straitsmouth Island Light": (-70.5890,42.6624),
           "Cape Ann Lighted Whistle Buoy (modern sensitivity check)":(-70-31.2/60,42+37.9/60)}
slices=(("4-6 statute miles", 4*1609.344, 6*1609.344),
        ("4-6 nautical miles", 4*1852., 6*1852.),
        ("within 7 nautical miles",0,7*1852.))
depths=[121.92,120,130]
out={}
geod=Geod(ellps="WGS84")
with rasterio.open(root/"mb_bathy10m"/"hdr.adf") as grid:
    print(grid.crs,grid.shape,grid.res, grid.nodata,flush=True)
    to_coords=Transformer.from_crs(grid.crs,4326,always_xy=True)
    to_grid=Transformer.from_crs(4326,grid.crs,always_xy=True)
    for name,(lon,lat) in origins.items():
        xl,yl=to_grid.transform(lon-.42,lat-.3)
        xr,yr=to_grid.transform(lon+.42,lat+.3)
        cover=from_bounds(xl,yl,xr,yr,grid.transform).round_offsets().round_lengths()
        cover=cover.intersection(Window(0,0,grid.width,grid.height))
        counts = [dict(all=0, survey=0, deepest_m=None) for _ in slices]
        closest=np.full(len(depths),np.inf)
        for row in range(int(cover.row_off),int(cover.row_off+cover.height),192):
            w=Window(cover.col_off,row,cover.width,min(192,int(cover.row_off+cover.height)-row))
            data=grid.read(1,window=w,masked=True)
            extract=grid.window_transform(w)
            col,row_local=np.meshgrid(np.arange(data.shape[1])+.5,np.arange(data.shape[0])+.5)
            x,y=extract*(col,row_local)
            lons,lats=to_coords.transform(x,y)
            _,_,distance=geod.inv(np.full(x.shape,lon),np.full(x.shape,lat),lons,lats)
            good=(~np.ma.getmaskarray(data)) & np.isfinite(data.data)
            for d, value in enumerate(depths):
                matches=good & (data.data>=value)
                if matches.any():
                    closest[d]=min(closest[d],float(distance[matches].min()))
            for slot,(_,lo,hi) in zip(counts,slices):
                ring=(distance>=lo)&(distance<=hi)
                slot['all']+=int(ring.sum())
                selected=ring & good
                slot['survey']+=int(selected.sum())
                if selected.any():
                    current=float(data.data[selected].max())
                    if slot['deepest_m'] is None or current>slot['deepest_m']:
                        slot['deepest_m']=current
        out[name] = {"nearest_distance_nm_by_depth_m":{str(d):round(float(c)/1852,3) for d,c in zip(depths,closest)},
                     "bands":{slot_name: stats for (slot_name,_,_),stats in zip(slices,counts)}}
        print(name,out[name],flush=True)
Path("bathy_check.json").write_text(json.dumps(out,indent=2),encoding="utf-8")

