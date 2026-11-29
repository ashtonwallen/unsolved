"""Audit SPT-3G D1 2019–20 binary survey and bright-object masks.

Run: uv run --python 3.13 --with astropy --with astropy-healpix python spt3g_mask.py
These masks are for a separate SPT-3G analysis from the Guns (2023) search.
"""

from pathlib import Path
import sys

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy_healpix import HEALPix
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "p9_orbit_check"))
import orbit_footprint as orbit


def window():
    positions, velocities, epochs = orbit.orbit_family()
    grid = np.linspace(0, len(positions) - 1, 5000, dtype=int)
    pos, vel, eras = positions[grid], velocities[grid], epochs[grid]
    tspan = Time(["2019-03-21", "2020-11-25"])
    days = np.linspace(*tspan.jd, 310)
    planets = []
    for jd in days:
        t = Time(jd, format="jd")
        dt = (t.tdb.jd - eras) / 365.25
        planets.append(orbit.coordinates(orbit.propagate(pos, vel, dt) - orbit.observer(t)))
    coords = np.asarray(planets)
    low = coords.min(axis=(0, 2)) - np.array([.053, .034])
    high = coords.max(axis=(0, 2)) + np.array([.053, .034])
    print("2019/20 predicted coordinate bounds with padding:", low, high)
    return low, high, coords


def main():
    low, high, candidates = window()
    ra, dec = np.meshgrid(*(np.arange(a, b + .001, .0015) for a, b in zip(low, high)))
    sky = SkyCoord(ra.ravel() * u.deg, dec.ravel() * u.deg, frame="icrs")
    for name in ("pixel_mask_binary_borders_only", "pixel_mask_binary_borders_objects"):
        filename = next(ROOT.glob(f"**/{name}.fits"))
        with fits.open(filename, memmap=True) as ff:
            hdr, table = ff[1].header, ff[1].data
            print("Mask:", name, dict((key, hdr.get(key)) for key in
                                           ("NSIDE", "ORDERING", "COORDSYS", "INDXSCHM")), table.names)
            frame = {"C": "icrs", "G": "galactic", "E": "barycentrictrueecliptic"}[hdr.get("COORDSYS", "C")]
            hp = HEALPix(nside=hdr["NSIDE"], order=hdr["ORDERING"].lower(), frame=frame)
            pixels = np.unique(hp.skycoord_to_healpix(sky))
            ids = table.field(0).ravel()
            values = table.field(1).ravel()
            assert np.all(np.diff(ids) > 0)
            order = np.searchsorted(ids, pixels)
            matched = (order < len(ids)) & (ids[np.minimum(order, len(ids) - 1)] == pixels)
            print("Pixels sampled", len(pixels), "available", matched.sum(),
                  "values", np.unique(values[order[matched]], return_counts=True))
            empty = pixels[~matched | (values[np.minimum(order, len(ids) - 1)] != 1)]
            print("Non-unit pixel coordinates (up to 20)", hp.healpix_to_skycoord(empty[:20]))
            if not len(empty):
                continue
            for name, dlon, dlat in [
                ("nominal", 0., 0.), ("east 2'", .051, 0.), ("west 2'", -.051, 0.),
                ("north 2'", 0., .0333), ("south 2'", 0., -.0333),
            ]:
                ras, decs = candidates.transpose((1, 0, 2))
                orbit_pixels = hp.lonlat_to_healpix((ras + dlon) * u.deg, (decs + dlat) * u.deg)
                order = np.searchsorted(ids, orbit_pixels)
                matches = (order < len(ids)) & (ids[np.minimum(order, len(ids) - 1)] == orbit_pixels)
                values_orbit = np.where(matches, values[np.minimum(order, len(ids) - 1)], 0)
                trajectory_fraction_missing = np.mean(values_orbit != 1, axis=0)
                print("Trajectory range", name, "masked fractions min/median/max",
                      np.min(trajectory_fraction_missing), np.median(trajectory_fraction_missing),
                      np.max(trajectory_fraction_missing))


if __name__ == "__main__":
    main()
