"""Which LO H frames contain the TR 32-1210 impact estimates (index footprints; lon sign as in index)."""
import json
from shapely.geometry import Polygon, Point
d=json.load(open('data/lo_frames.json'))
for sgn in [1,-1]:
    P=Point(sgn*1.44,0.47); Q=Point(sgn*1.62,0.43); print('lon sign',sgn)
    for f in d:
        poly=Polygon(list(zip(f['flon'],f['flat'])))
        if not poly.is_valid: poly=poly.buffer(0)
        db=poly.exterior.distance(P)*(-1 if poly.contains(P) else 1)
        ds=poly.exterior.distance(Q)*(-1 if poly.contains(Q) else 1)
        if min(db,ds)<0.08: print(' ',f['id'],f['time'][:10],f['inc'][:5],'bal %.3f soft %.3f'%(db,ds))
