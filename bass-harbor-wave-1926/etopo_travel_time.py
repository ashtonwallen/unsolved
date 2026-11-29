
"""Compute linear shallow-water travel times with NOAA ETOPO 2022.

Uses modern depths and a fixed sea level. Eight-neighbor path search uses
the mean endpoint slowness, with diagonal corner crossing prohibited.
This estimates travel time between grid points, not runup or storm dynamics.
"""
from csv import reader
from heapq import heappush, heappop
from io import StringIO
from itertools import combinations
from math import cos, hypot, inf, radians, sqrt
from urllib.parse import quote
from urllib.request import urlopen

BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s.csv?"
QUERY = "z[(43.55):1:(44.55)][(-69.65):1:(-67.55)]"
POINTS = {
    "Bass mouth": (44.2229166667, -68.35208333),
    "Corea mouth": (44.39375, -67.96875),
    "Pigeon Hill Bay": (44 + 26 / 60, -67 - 53 / 60),
    "Pigeon Hill landing": (44.4519, -67.8838),
}
EXAMPLE = (44.1020833333, -67.9145833333)
STEPS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]

def load_grid():
    with urlopen(BASE + quote(QUERY, safe=""), timeout=20) as stream:
        text = stream.read().decode()
    cells = [tuple(map(float, row)) for row in list(reader(StringIO(text)))[2:]]
    lat = sorted({y for y, x, z in cells})
    lon = sorted({x for y, x, z in cells})
    iy = {v: k for k, v in enumerate(lat)}
    ix = {v: k for k, v in enumerate(lon)}
    return lat, lon, {(iy[y], ix[x]): z for y, x, z in cells}

def calc(lat, lon, grid, surface):
    wet = {i: 1 / sqrt(9.81 * (surface - z)) for i, z in grid.items() if z < surface}
    lengths = {(y, dy, dx): hypot(dy * 111195 / 240, dx * 111195 / 240 * cos(radians(lat[y] + dy / 480)))
               for y in range(len(lat)) for dy, dx in STEPS}
    def snap(p):
        return min(wet, key=lambda i: hypot(lat[i[0]] - p[0], (lon[i[1]] - p[1]) * cos(radians(p[0]))))
    def travel_times(origin):
        d = {origin: 0.}
        q = [(0., origin)]
        while q:
            t, n = heappop(q)
            if d[n] != t:
                continue
            y, x = n
            for dy, dx in STEPS:
                neighbor = y + dy, x + dx
                if neighbor not in wet:
                    continue
                if dy and dx and ((y + dy, x) not in wet or (y, x + dx) not in wet):
                    continue
                arrival = t + lengths[y, dy, dx] * (wet[n] + wet[neighbor]) / 2
                if arrival < d.get(neighbor, inf):
                    d[neighbor] = arrival
                    heappush(q, (arrival, neighbor))
        return d
    endpoints = {n: snap(c) for n, c in POINTS.items()}
    dt = {n: travel_times(p) for n, p in endpoints.items()}
    source = snap(EXAMPLE)
    for a, b in combinations(endpoints, 2):
        print(surface, a, b, round(dt[a][endpoints[b]] / 60, 2), "min")
    print(surface, "example source", (lat[source[0]], lon[source[1]]),
          {n: round(d[source] / 60, 2) for n, d in dt.items()})
    sources = set.intersection(*(set(d) for d in dt.values()))
    for names in [list(POINTS)[:2], list(POINTS)[:3], [*list(POINTS)[:2], "Pigeon Hill landing"]]:
        bands = []
        for p in sources:
            if lat[p[0]] > 44.39 or grid[p] >= -10:
                continue
            times = [dt[k][p] / 60 for k in names]
            if max(times) > 120:
                continue
            spread = max(times) - min(times)
            if spread <= 15:
                area = (111.195 / 240) ** 2 * cos(radians(lat[p[0]]))
                bands.append(area)
        print(surface, names, len(bands), "cells at <=15 min spread covering", round(sum(bands)), "km^2 in model domain")

if __name__ == "__main__":
    lat, lon, grid = load_grid()
    for water_surface in (-2, 0, 2):
        calc(lat, lon, grid, water_surface)

