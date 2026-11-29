"""Two-epoch distance-conditioned orbit envelope for Phan et al. Table 2.

Run: uv run --python 3.12 --with numpy --with astropy python orbit_footprint.py
Inputs: https://arxiv.org/html/2504.17288v1#S4

Angles are ICRS, lengths are AU and dynamical time is Julian years. Astropy's
built-in Earth ephemeris puts the observer at the geocenter. A point mass of
one solar mass at the solar-system barycenter approximates outer-solar-system
dynamics at 500–700 AU. The model fits geometric directions (light-time change
over the fitted arc is sub-day). Assumes nominal catalog positions, with IRAS
observing dates drawn from the full unsigned range given in the paper. Output
is a conditional grid envelope, not a probability distribution or exclusion.
"""

import csv
from pathlib import Path

import astropy.units as u
from astropy.constants import GM_sun
from astropy.coordinates import get_body_barycentric
from astropy.time import Time
import numpy as np


MU = GM_sun.to_value(u.au**3 / u.yr**2)
IRAS_DIRECTION = (35.74075, -48.51250)
AKARI_DIRECTION = (35.18379, -49.21350)
IRAS_WINDOW = ('1983-06-26', '1983-09-01')
# Midpoint of the two Fig. 6 detections at 15:59:18 and 17:38:35 UTC.
AKARI_DETECTION = '2006-12-26T16:48:26'
MJD_YEAR_DAYS = 365.25
ECLIPTIC_OBLIQUITY = np.deg2rad(23.4392911)


def direction(ra, dec):
    alpha, delta = np.deg2rad([ra, dec])
    return np.array([np.cos(alpha) * np.cos(delta), np.sin(alpha) * np.cos(delta), np.sin(delta)])


def coordinates(vector):
    x, y, z = np.moveaxis(vector, -1, 0)
    return np.rad2deg(np.arctan2(y, x)) % 360, np.rad2deg(np.arctan2(z, np.hypot(x, y)))


def observer(time):
    return get_body_barycentric('earth', time).xyz.to_value(u.au)


def norm(vector):
    return np.linalg.norm(vector, axis=-1)


def stumpff(z):
    c = 1 / 2 + z * (-1 / 24 + z * (1 / 720 + z * (-1 / 40320 + z / 3628800)))
    s = 1 / 6 + z * (-1 / 120 + z * (1 / 5040 + z * (-1 / 362880 + z / 39916800)))
    return c, s


def propagate(position, velocity, years):
    """Kepler's universal-variable f/g solution (small z at these radii and epochs)."""
    r = norm(position)
    rv = np.sum(position * velocity, axis=-1)
    alpha = 2 / r - norm(velocity)**2 / MU
    root_mu = np.sqrt(MU)
    chi = root_mu * years / r
    for _ in range(5):
        z = alpha * chi**2
        c, s = stumpff(z)
        residual = (rv / root_mu * chi**2 * c + (1 - alpha * r) * chi**3 * s
                    + r * chi - root_mu * years)
        derivative = rv / root_mu * chi * (1 - z * s) + (1 - alpha * r) * chi**2 * c + r
        chi -= residual / derivative

    c, s = stumpff(alpha * chi**2)
    f = 1 - chi**2 * c / r
    g = years - chi**3 * s / root_mu
    return f[..., None] * position + g[..., None] * velocity


def orbit_family(iras_times=None):
    t2 = Time(AKARI_DETECTION)
    iras_start, iras_end = Time(IRAS_WINDOW).jd
    if iras_times is None:
        iras_times = Time(np.linspace(iras_start, iras_end, 19), format='jd')
    ranges, range_differences = np.meshgrid(np.linspace(499, 701, 203), np.linspace(-11, 11, 441))
    ranges = ranges.ravel()
    range_differences = range_differences.ravel()
    u1 = direction(*IRAS_DIRECTION)
    u2 = direction(*AKARI_DIRECTION)
    e2 = observer(t2)
    all_positions = []
    all_velocities = []
    all_eras = []
    for t1 in iras_times:
        start = observer(t1) + ranges[:, None] * u1
        end = e2 + (ranges + range_differences)[:, None] * u2
        in_band = ((norm(start) >= 500) & (norm(start) <= 700)
                   & (norm(end) >= 500) & (norm(end) <= 700))
        start, end = start[in_band], end[in_band]
        dt = (t2.tdb.jd - t1.tdb.jd) / MJD_YEAR_DAYS
        velocity = (end - start) / dt
        for _ in range(4):
            velocity += (end - propagate(start, velocity, dt)) / dt
        fit_error = norm(propagate(start, velocity, dt) - end)
        if fit_error.max() > 1e-8:
            raise RuntimeError(f'Orbit fit residual {fit_error.max():.3g} AU')
        bound = (norm(velocity)**2 / 2 - MU / norm(start)) < 0
        all_positions.append(start[bound])
        all_velocities.append(velocity[bound])
        all_eras.append(np.full(np.count_nonzero(bound), t1.tdb.jd))
    return np.concatenate(all_positions), np.concatenate(all_velocities), np.concatenate(all_eras)


def summarise_orbits(positions, velocities):
    momentum = np.cross(positions, velocities)
    north_ecliptic = np.array([0., -np.sin(ECLIPTIC_OBLIQUITY), np.cos(ECLIPTIC_OBLIQUITY)])
    inclination = np.rad2deg(np.arccos((momentum @ north_ecliptic) / norm(momentum)))
    semimajor = 1 / (2 / norm(positions) - norm(velocities)**2 / MU)
    eccentricity = norm(np.cross(velocities, momentum) / MU - positions / norm(positions)[:, None])
    q = norm(momentum)**2 / (MU * (1 + eccentricity))
    for key, val in [('r1_AU', norm(positions)), ('i_deg', inclination),
                     ('a_AU', semimajor), ('e', eccentricity), ('q_AU', q)]:
        print(f'{key} min/median/max: {val.min():.6g} {np.median(val):.6g} {val.max():.6g}')
    return inclination, q


def footprint(positions, velocities, epochs, date):
    time = Time(date)
    dt = (time.tdb.jd - epochs) / MJD_YEAR_DAYS
    sky = propagate(positions, velocities, dt) - observer(time)
    ra, dec = coordinates(sky)
    sky /= norm(sky)[:, None]
    center = sky.mean(axis=0)
    center /= norm(center)
    max_sep = np.rad2deg(np.arcsin(np.max(norm(np.cross(sky, center))))) * 60
    cra, cdec = coordinates(center)
    return date, cra, cdec, ra.min(), ra.max(), dec.min(), dec.max(), max_sep


def main():
    positions, velocities, epochs = orbit_family()
    print(f'{len(epochs):,} bound nominal grid samples')
    i, q = summarise_orbits(positions, velocities)
    dates = ['2006-06-26T14:07:41', AKARI_DETECTION, '2009-06-26', '2009-12-26', '2010-06-26', '2010-12-26',
             '2011-06-26', '2012-06-26', '2013-06-26', '2014-06-26', '2015-06-26',
             '2016-06-26', '2017-06-26', '2018-06-26', '2019-06-26', '2020-06-26', '2021-06-26',
             '2022-06-26', '2023-06-26', '2024-06-26', '2025-06-26', '2025-12-26',
             '2026-06-26', '2026-11-19', '2026-12-26']
    columns = ('date', 'center_ra_deg', 'center_dec_deg', 'min_ra_deg', 'max_ra_deg',
               'min_dec_deg', 'max_dec_deg', 'max_radius_arcmin')
    output = Path(__file__).with_name('orbit_footprint.csv')
    with output.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for date in dates:
            result = footprint(positions, velocities, epochs, date)
            row = [date, *(f'{value:.8f}' for value in result[1:])]
            writer.writerow(row)
            print(','.join(row))


if __name__ == '__main__':
    main()
