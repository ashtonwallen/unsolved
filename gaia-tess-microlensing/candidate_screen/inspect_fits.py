
from pathlib import Path
import sys
import zipfile
from io import BytesIO
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'deps'))
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
import json
for p in sorted(root.glob('*.zip')):
 try:
  with zipfile.ZipFile(p) as z:
   print(p,z.namelist())
   names=[n for n in z.namelist() if n.endswith('.fits')]
   for n in names:
    with fits.open(BytesIO(z.read(n)),memmap=False) as i:
     print(i.info())
     print(i[1].columns.names)
     print([(k,i[0].header.get(k),i[1].header.get(k),i[2].header.get(k)) for k in ('SECTOR','CAMERA','CCD','TSTART','TSTOP','BJDREFI','BJDREFF','CRPIX1','CRPIX2','CRVAL1','CRVAL2')])
     dt=i[1].data
     print(dt['FLUX'].shape,len(dt['TIME']),np.nanmin(dt['TIME']),np.nanmax(dt['TIME']),np.unique(dt['QUALITY'],return_counts=True))
     print('corrections',np.nanmin(dt['POS_CORR1']),np.nanmax(dt['POS_CORR1']),np.nanmin(dt['POS_CORR2']),np.nanmax(dt['POS_CORR2']))
 except Exception as e: print(type(e).__name__,str(e))

