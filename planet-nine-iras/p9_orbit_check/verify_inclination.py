"""Independent geometry check, with an astrometry-sensitivity bound.

Run with the same uv environment as orbit_footprint.py. The optional
reference_population.csv is the unmodified CaltechDATA 8fjad-x7y61 download.
"""

from pathlib import Path

from astropy.time import Time
import numpy as np

from orbit_footprint import (AKARI_DETECTION, AKARI_DIRECTION, ECLIPTIC_OBLIQUITY,
                             IRAS_DIRECTION, IRAS_WINDOW, direction, norm, observer)


def main():
    north_ecliptic = np.array([0., -np.sin(ECLIPTIC_OBLIQUITY), np.cos(ECLIPTIC_OBLIQUITY)])
    u1 = direction(*IRAS_DIRECTION)
    u2 = direction(*AKARI_DIRECTION)
    print(f'IRAS apparent ecliptic latitude: {np.rad2deg(np.arcsin(u1 @ north_ecliptic)):.6f} deg')
    print(f'AKARI apparent ecliptic latitude: {np.rad2deg(np.arcsin(u2 @ north_ecliptic)):.6f} deg')

    # Include a 2 AU margin on geocentric range for the observer's orbital radius.
    ranges = np.linspace(498, 702, 205)
    utc_jds = Time(IRAS_WINDOW).jd
    days = np.linspace(*utc_jds, 269)
    first_observers = observer(Time(days, format='jd')).T
    later_observer = observer(Time(AKARI_DETECTION))
    end = later_observer + ranges[:, None] * u2
    end /= norm(end)[:, None]
    inclinations = []
    min_normal = 1.0

    for first_observer in first_observers:
        start = first_observer + ranges[:, None] * u1
        start /= norm(start)[:, None]
        normal = np.cross(start[:, None, :], end[None, :, :])
        normal_norm = norm(normal)
        min_normal = min(min_normal, normal_norm.min())
        inclination = np.rad2deg(np.arccos(
            np.sum(normal * north_ecliptic, axis=-1) / normal_norm))
        inclinations.extend([inclination.min(), inclination.max()])

    # The vector cross product changes by at most each endpoint's directional
    # perturbation added together. The angular error of the resulting normal
    # is bounded by arcsin(change / nominal norm). Allow 3× the IRAS FSC major
    # axis, a 30 arcsec AKARI disk, and 2 arcsec for sampling step, light-time,
    # and observer approximation. This is a stress test, not a confidence limit.
    delta = np.deg2rad((54 + 30 + 2) / 3600) * 1.003
    margin = np.rad2deg(np.arcsin(delta / min_normal))
    low, high = min(inclinations), max(inclinations)
    print(f'Plane inclination for independent ranges and IRAS epochs: {low:.6f} to {high:.6f} deg')
    print('With a 54 arcsec IRAS radius, 30 arcsec AKARI radius and 2 arcsec extra margin: '
          f'{low - margin:.6f} to {high + margin:.6f} deg')

    reference = Path(__file__).with_name('reference_population.csv')
    if reference.is_file():
        model = np.loadtxt(reference, delimiter=',', skiprows=5, usecols=(4, 8, 9))
        incl, ra, dec = model.T
        print(f'Caltech reference {len(model):,} inclinations: '
              f'min={incl.min():.6f}, max={incl.max():.6f} deg, '
              f'overlap={np.count_nonzero((incl >= low - margin) & (incl <= high + margin))}')
        separation = np.rad2deg(np.arccos(np.clip(u2 @ direction(ra, dec), -1., 1.)))
        print(f'Smallest distance from candidate AKARI point to a reference J2018 position: '
              f'{separation.min():.6f} deg')


if __name__ == '__main__':
    main()
