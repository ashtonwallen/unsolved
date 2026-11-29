"""Fetch PDS labels for Lunar Orbiter frames near Sinus Medii and summarize footprints."""
import csv, re, json, urllib.request, concurrent.futures as cf, sys
B="https://planetarydata.jpl.nasa.gov/img/data/lo/LO_1001/"
rows=list(csv.reader(open('data/LO_INDEX.TAB'),skipinitialspace=True))
sel=[]
for r in rows:
    lat,lon=float(r[7]),float(r[8]); lon=lon-360 if lon>180 else lon
    if abs(lat-0.45)<1.5 and abs(lon+1.5)<2.5 and r[4]=='24INCHFLC': sel.append(r)
def fetch(r):
    for name in (r[6].strip(), r[6].strip().upper(), r[6].strip().upper().replace('.LBL','.lbl')):
        try: return name, urllib.request.urlopen(B+r[5]+name,timeout=60).read().decode('latin1')
        except Exception: pass
    return None, None
def get(r):
    name,t=fetch(r)
    if t is None: print('MISSING',r[2],r[5],r[6],file=sys.stderr); return None
    def f(k):
        m=re.search(r'^\s*'+k+r'\s*=\s*(.+?)\s*$',t,re.M); return m.group(1) if m else None
    def tup(k):
        m=re.search(k+r'\s*=\s*\(([^)]*)\)',t); return [float(x) for x in m.group(1).split(',')] if m else None
    return dict(id=r[2].strip(),path=r[5]+name.replace('.LBL','.IMG').replace('.lbl','.img'),time=f('START_TIME'),
        lines=int(re.search(r'LINES\s*=\s*(\d+)',t).group(1)),samples=int(re.search(r'LINE_SAMPLES\s*=\s*(\d+)',t).group(1)),
        alt=f('SPACECRAFT_ALTITUDE'),inc=f('INCIDENCE_ANGLE'),saz=f('SOLAR_AZIMUTH'),tilt=f('LO:SC_ORIENTATION_TILT_ANGLE'),
        flat=tup('FOOTPRINT_POINT_LATITUDE'),flon=tup('FOOTPRINT_POINT_LONGITUDE'),note=f('NOTE'))
with cf.ThreadPoolExecutor(8) as ex: out=[o for o in ex.map(get,sel) if o]
json.dump(out,open('data/lo_frames.json','w'),indent=1)
for o in out:
    print(o['id'],o['time'][:10],'inc',o['inc'],'tilt',o['tilt'],o['lines'],'x',o['samples'],'lat',o['flat'],'lonW',o['flon'])
