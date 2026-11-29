Mars 6 HiRISE coverage
November 28, 2026 (New York)

July 2026 strip

ESP_093497_1560 contains 32.72 km² of mapped image data in the USGS
valid-data footprint. The rectangle in the PDS HiRISE label is 41.14 km².
Its observation used 1×1 binning at 0.260 m native and 0.250 m map scale.
Incidence was 34.52° and emission was 1.38°. The image footprint is
14.93 km from the reported Mars 6 location and 13.24 km from Gromov's
published candidate, measured to the closest image edge.

Zero other public HiRISE RED products in the local archive search
intersect the July image or its larger PDS bounding box. The closest
neighboring frames are ESP_028842_1565 (Kagul Crater), ESP_026376_1555
and ESP_036991_1555, at 1.19, 1.30 and 1.35 km from its true footprint.
All are 2×2-binned, with native scales of 0.520, 0.517 and 0.556 m.
A repeat view of the July strip would materially improve tests of any
small-object candidate. CTX imagery (~6 m/pixel) and its stereo terrain
models (20 m post spacing) can establish geological setting, but a 4 m
crater or 1–2 m component is smaller than a CTX pixel.

Repeat images at the reported location

NASA GISS gives 23.90°S, 19.42°W (340.58°E). The Marov retrospective
quoted 23°54′S, 19°25′W, about 180 m east. Both coordinates lie in the
2014 and 2018 0.25 m projected frame pair and the 2017 0.50 m frame.
These coordinates identify the reported vicinity.

The independent 1×1-binned frames ESP_037703_1560 and ESP_056982_1560
share 33.00 km² around the nominal site and Gromov's candidate. The
nominal position is 1.54 km inside that overlap. The frame pair's two
incidence angles (60.82° and 40.96°) differ enough to use the appearance
of cast shadows in a three-dimensional interpretation. An actual stereo
DTM would require testing camera geometry and using appropriate data.

Gromov candidate

The historical search recovered the published pit in the 2007
PSP_003894_1560 map-projected RED image at zero-based sample 24148.82
and line 37133.67, or 23.8228157°S, 340.5606782°E. The original 2007
frame covers it, as do these subsequent independent frames.

Frame               Date         Native m/px   Incidence  Emission   Distance inside
PSP_003894_1560     2007-05-26   0.259          45.87°     2.10°      0.38 km
ESP_037703_1560     2014-08-12   0.261          60.82°     8.19°      1.09 km
ESP_053329_1560     2017-12-11   0.518          67.64°     1.03°      2.21 km
ESP_056982_1560     2018-09-22   0.259          40.96°     5.63°      2.15 km

The 2007 and 2018 sharp views have similar incidence (within 4.9°).
The 2014 sharp view has lower-angle sunlight and longer shadows. The
four footprints give opportunities to test reproducibility, shadow
geometry and instrument artifacts. A feature recurring at the same
location can still be a natural crater or rock.

Coverage and method

The November 28 ODE query intersected the areocentric latitude range
24.65°S–21.70°S and 339.30°E–342.10°E. RDRV11 and RDR4 provide 100
RED and COLOR product records that yield 50 distinct RED observations.
This includes all 21 instrument-team “Mars 6” keyword hits and 29
observations with other targets. A separate widened HiRISE center
search (25°S–21.4°S, 339°E–342.4°E) gave 54 observations. Its four
extra frames have PDS label rectangles entirely outside the narrower
ODE query window, as expected.

Distances and areas use a local equirectangular approximation near
the nominal location. Tested archive footprints from USGS STAC
supersede ODE geometry for July and the four Gromov frames. Other
measurements use the ODE polygons, which omit possible within-frame
bad-pixel masks. Those footprints are geometric coverage, so they may
overstate usable data. The illustrative 15 km circle, which is not
a landing ellipse, has about 336.43 km² of area covered at 0.25 m
projected scale and 79.25 km² with at least two such views.

Sources

NASA GISS coordinates https://www.giss.nasa.gov/tools/mars24/help/landers.html
Marov retrospective https://ntrs.nasa.gov/api/citations/19990054835/downloads/19990054835.pdf
ODE REST service https://oderest.rsl.wustl.edu/
HiRISE catalog https://www.uahirise.org/anazitisi.php
HiRISE July frame https://www.uahirise.org/ESP_093497_1560
USGS July footprint https://stac.astrogeology.usgs.gov/api/collections/mro_hirise_uncontrolled_observations/items/ESP_093497_1560_RED
USGS CTX resolution https://stac.astrogeology.usgs.gov/docs/data/mars/ctx/
Historical Figure 11 https://multiphysics.ru/stati/proekty/modelirovanie-padeniia-spuskaemogo-apparata-mars-6.htm

Reproduce from this directory with Python 3.12

    py -3.12 -m pip install shapely matplotlib
    py -3.12 build_coverage.py --plot

The default reads the saved catalog snapshots. Add --refresh to request
current ODE and USGS responses. Outputs are coverage_results.json,
coverage.geojson (Mars, signed east longitude), and coverage.png.

