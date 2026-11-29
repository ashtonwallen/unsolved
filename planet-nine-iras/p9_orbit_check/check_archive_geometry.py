"""Compare date-specific orbit envelopes against returned archive polygons."""

import csv
from datetime import datetime, timedelta
from pathlib import Path
import re

import numpy as np

from orbit_footprint import direction, footprint, orbit_family


def separation(ra1, dec1, ra2, dec2):
    return np.rad2deg(np.arccos(np.clip(direction(ra1, dec1) @ direction(ra2, dec2), -1, 1))) * 60


def main():
    data = Path(__file__).resolve().parent.parent / 'infrared'
    positions, velocities, epochs = orbit_family()
    for file in ('iso_geometry.csv', 'herschel_geometry.csv'):
        with (data / file).open(encoding='utf-8-sig') as handle:
            for row in csv.DictReader(handle):
                endpoint = row.get('tdt') or row['observation_id']
                if row.get('utc_start'):
                    date = (datetime(1989, 1, 1) + timedelta(seconds=int(row['utc_start']))).isoformat()
                else:
                    date = datetime.fromisoformat(row['start_time']).isoformat()
                center_ra = float(row.get('ra_deg') or row['ra'])
                center_dec = float(row['dec'])
                poly = row.get('s_region_fov') or row['polygon_fov']
                vertices = np.rad2deg(np.asarray(re.findall(r'\(([-\d.]+)\s*,\s*([-\d.]+)\)', poly), dtype=float))
                if len(vertices) < 3:
                    print(f'{endpoint} {date}: invalid polygon: {poly}')
                    continue
                pointing_radius = float(separation(center_ra, center_dec, *vertices.T).max())
                _, cra, cdec, _, _, _, _, radius = footprint(positions, velocities, epochs, date)
                distance = float(separation(center_ra, center_dec, cra, cdec))
                padded_separation = distance - pointing_radius - radius - 2.0
                print(f'{endpoint} {date}: nominal object {cra:.6f}, {cdec:.6f} radius {radius:.2f} arcmin; '
                      f'observation radius {pointing_radius:.2f} arcmin and center separation {distance:.2f} arcmin. '
                      f'Edge separation at least {padded_separation:.2f} arcmin including 2 arcmin padding.')


if __name__ == '__main__':
    main()
