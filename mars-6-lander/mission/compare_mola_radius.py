"""Compare historical Mars 6 surface radius with public PDS MOLA grids."""

from concurrent.futures import ThreadPoolExecutor
from math import floor
from struct import unpack_from
from urllib.request import Request, urlopen


PDS_MOLA = (
    "https://pds-geosciences.wustl.edu/mgs/"
    "urn-nasa-pds-mgs_mola_topography_derived/meg128"
)
CELLS_PER_DEGREE = 128
COLUMNS = 11520
RADIUS_OFFSET_M = 3_396_000
HISTORICAL_RADIUS_BAND_M = (3_388_500, 3_389_300)

# Signed planetocentric latitude and east longitude in degrees.
REGIONS = {
    "Local search rectangle": (-24.65, -21.7, 339.3, 342.1),
    "July 2026 red RDR bounding rectangle": (
        -23.729447790154,
        -23.602770244471,
        340.76754966284,
        340.86880090972,
    ),
    "July 2026 image center": (-23.667, -23.667, 340.814, 340.814),
    "Published nominal point if latitude is planetocentric": (
        -23.9,
        -23.9,
        340.5833333333333,
        340.5833333333333,
    ),
    "Published nominal point if latitude is planetographic": (
        -23.65,
        -23.65,
        340.5833333333333,
        340.5833333333333,
    ),
}


def read_word_range(product, bytes_per_cell, first_cell, last_cell):
    start = first_cell * bytes_per_cell
    end = (last_cell + 1) * bytes_per_cell - 1
    request = Request(
        f"{PDS_MOLA}/{product}.img",
        headers={"Range": f"bytes={start}-{end}"},
    )
    with urlopen(request, timeout=45) as response:
        actual_range = response.headers.get("Content-Range", "")
        if response.status != 206 or not actual_range.startswith(f"bytes {start}-{end}/"):
            raise ValueError(f"Unexpected response for {product}: {response.status}, {actual_range}")
        data = response.read()
    if len(data) != end - start + 1:
        raise ValueError(f"Incomplete response for {product}: {len(data)} bytes")
    return data


def summarize(region, pool):
    south, north, west, east = region
    first_row = floor(-north * CELLS_PER_DEGREE)
    last_row = floor(-south * CELLS_PER_DEGREE)
    first_col = floor((west - 270) * CELLS_PER_DEGREE)
    last_col = floor((east - 270) * CELLS_PER_DEGREE)
    first_cell = first_row * COLUMNS + first_col
    last_cell = last_row * COLUMNS + last_col

    radius_request = pool.submit(read_word_range, "megr00n270hb", 2, first_cell, last_cell)
    count_request = pool.submit(read_word_range, "megc00n270hb", 1, first_cell, last_cell)
    radii_data = radius_request.result()
    count_data = count_request.result()

    all_radii = []
    observed_cells = []
    for row in range(first_row, last_row + 1):
        latitude = -(row + 0.5) / CELLS_PER_DEGREE
        for col in range(first_col, last_col + 1):
            offset = row * COLUMNS + col - first_cell
            radius = unpack_from(">h", radii_data, offset * 2)[0] + RADIUS_OFFSET_M
            all_radii.append(radius)
            if count_data[offset] > 0:
                longitude = 270 + (col + 0.5) / CELLS_PER_DEGREE
                observed_cells.append((radius, latitude, longitude))

    print(f"  All cells: {len(all_radii):,}; radius {min(all_radii):,}–{max(all_radii):,} m")
    if not observed_cells:
        print("  Cells with MOLA laser shots: 0")
        return

    minimum = min(observed_cells)
    maximum = max(observed_cells)
    lower, upper = HISTORICAL_RADIUS_BAND_M
    matches = sum(lower <= entry[0] <= upper for entry in observed_cells)
    print(
        f"  Cells with MOLA laser shots: {len(observed_cells):,}; "
        f"radius {minimum[0]:,}–{maximum[0]:,} m"
    )
    print(f"  Smallest measured cell center: {minimum[1]:.8f}°, {minimum[2]:.8f}°E")
    print(f"  Measured cells in {lower:,}–{upper:,} m band: {matches:,}")


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=2) as download_pool:
        for name, coordinates in REGIONS.items():
            print(name)
            summarize(coordinates, download_pool)
