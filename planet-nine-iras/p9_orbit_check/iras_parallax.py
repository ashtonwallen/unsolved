"""Check the within-IRAS parallax signal of the Table 2 hypothesis."""

from astropy.time import Time
import numpy as np

from orbit_footprint import (IRAS_DIRECTION, MJD_YEAR_DAYS, direction, observer,
                             orbit_family, propagate)


def limits(x):
    return f'[{x.min():+.3f}, {x.max():+.3f}]'


def main():
    july = '1983-07-09T22:07:15.4'
    sept = '1983-09-01T02:27:29.1'
    scans = [('June 26', '1983-06-26T16:22:29.4', 321),
             ('July 9', july, 332),
             ('July 10', '1983-07-10T01:33:44.6', 333),
             ('August 28', '1983-08-28T00:34:45.9', 17),
             ('September 1', sept, 21)]
    center = direction(*IRAS_DIRECTION)
    ra, dec = np.deg2rad(IRAS_DIRECTION)
    east = np.array([-np.sin(ra), np.cos(ra), 0.])
    north = np.array([-np.cos(ra) * np.sin(dec), -np.sin(ra) * np.sin(dec), np.cos(dec)])
    for anchor in (july, sept):
        r, v, epochs = orbit_family(Time([anchor]))
        print(f'Anchor {anchor} at FSC center. All offsets in arcmin.')
        for label, date, pa in scans:
            time = Time(date)
            sky = propagate(r, v, (time.tdb.jd - epochs) / MJD_YEAR_DAYS) - observer(time)
            offsets = 60 * np.rad2deg(np.arctan2(sky @ np.array([east,north]).T, (sky @ center)[:, None]))
            se, sn = offsets.T
            pa = np.deg2rad(pa)
            along = se * np.sin(pa) + sn * np.cos(pa)
            across = se * np.cos(pa) - sn * np.sin(pa)
            print(f'{label}: east={limits(se)} north={limits(sn)} alongPA={limits(along)} '
                  f'acrossPA={limits(across)} distance={limits(np.hypot(se, sn))}')


if __name__ == '__main__':
    main()
