# Luna 13 search follow-up

This follow-up tested whether additional public orbital imagery or an independent historical observation could make the 1966 landing site easier to identify. It produced one repeatable pointlike feature and no defensible identification.

## Orbital coverage

The QuickMap query returned 1,098 LROC NAC product footprints in the surrounding rectangle. The best cataloged resolution at both nominal search centers was 0.504 m/pixel from M114362299LC, which was already used in the first pass. Within a 10 km radius of either center, the best intersecting footprint was 0.468 m/pixel and none was finer than 0.45 m/pixel. At a 50 km radius, the finest intersecting footprint was 0.406 m/pixel. Footprints finer than 0.45 m/pixel covered about 1.2% of either 50 km disk. These values describe cataloged footprints and ground-sample distances. Image edges, local viewing geometry and usable illumination can reduce the effective coverage.

[QuickMap feature inventory](https://features-api.quickmap.io/collections/nac.geojson?bbox=296.0,17.0,299.9,20.9&limit=4000) · [Sharpest frame at the nominal locations](https://data.lroc.im-ldi.com/lroc/view_lroc/LRO-L-LROC-3-CDR-V1.0/M114362299LC) · [Stooke atlas for the alternate center](https://publish.uwo.ca/~pjstooke/moon-chronicle.htm)

ISRO's public Chandrayaan-2 catalog routes to an account for product search. This run did not establish whether the higher-resolution OHRC camera has an image covering either site or the point flagged below.

[ISRO map catalog](https://chmapbrowse.issdc.gov.in/) · [USGS access instructions](https://astrogeology.usgs.gov/docs/concepts/missions/chandrayaan2/)

## Hardware screen

Each image was registered to a common map grid of about 0.65 m/pixel. The screen ranked compact points with positive brightness contrast at higher Sun and narrow negative contrast along the predicted shadow in two opposing low-Sun directions. The weakest of the three responses determined the rank for a given size. The dimensions were varied separately for each reference type. High- and low-Sun groups can contain different numbers of usable images. These scores are heuristic and are not detection probabilities.

The best nearby peak was counted within 4.5 m of the registered Apollo positions and 12 m of the published Surveyor position. The relative offsets of the Apollo positions were anchored using the nearby lunar modules. The instrument packages and Surveyor are comparison targets with different shapes, materials and terrain from Luna 13.

| Known target | Combined rank | Brightness-only rank | Shadow-only rank |
| --- | ---: | ---: | ---: |
| Apollo 11 PSEP | 12,417 / 36,773 | 18 | 21,313 |
| Apollo 12 ALSEP | 3,649 / 35,670 | 3,472 | 4,222 |
| Surveyor 5 | 4,951 / 28,221 | 16,777 | 4,179 |

[LROC coordinates of human features](https://www.lroc.asu.edu/data/support/downloads/2016_LROC_Coordinates_of_Human_Features.pdf) · [Apollo 11](https://lroc.im-ldi.com/images/65) · [Apollo 12](https://svs.gsfc.nasa.gov/4767) · [Surveyor 5](https://lroc.im-ldi.com/images/14)

The roughly 1.8 km square centered on the NASA position yielded a top flag at 18.84555° N, 62.03103° W, roughly 0.92 km from the catalog point. Five additional images were registered for review. The bright feature has repeat support, and the images lack a resolved shape or a diagnostic match to the landing panorama. The nearest retained regional terrain-screen flag was about 12 m away and ranked 3,696 of 4,243. The detector's failure on the three controls prevents treating its ordering as evidence of provenance. This test sets no exclusion radius and establishes no spacecraft location.

The comparison plates show the target at the cyan box. Each crop has its own contrast stretch, and some registered intermediate anchors were used when lighting differences prevented a direct match. Black wedges at the edge of some chips represent missing coverage. LROC imagery is credited to NASA/GSFC/Arizona State University and retrieved via QuickMap.

## Historical records

- The Crimean Astrophysical Observatory reports observing Luna 13 with the Shajn 2.6 m telescope and a coordinate-measuring procedure that recorded time and checked pointing using reference stars. Its reported five-arcsecond differential performance is discussed alongside Luna 12, with no Luna 13 error bar or observation times in the history. The contemporary paper is Dobronravin, Mozherin, Prokofiev and Chernykh, *A New Method for Optical Tracking of Space Probes*, in *Space Research IX*, 1969, pp. 1–3, based on the May 1968 COSPAR meeting. The locations or survival of timed Luna 13 measurements could not be verified. A dated observation list would establish whether the data contain anything close enough to lunar arrival to help constrain the landing. [Observatory history](https://jncrao.ru/index.php/izvcrao/article/download/836/777/1598) · [Contemporary U.S. Air Force summary](https://www.archives.gov/files/declassification/iscap/pdf/2009-068-doc16.pdf) · [NASA index to the original paper](https://ntrs.nasa.gov/api/citations/19720026199/downloads/19720026199.pdf)
- The observers' 1974 article in *Priroda* describes the method, notes the difficulty of detecting a spacecraft against glare near the Moon and says the later Luna 19 was observed more than 300,000 km from Earth. It contains no dated Luna 13 readings. NASA gives AIAA accession A68-32001 for the abstract of the 1968 paper. Penn State holds a collection of IAA microfiche covering that period. Its holdings for this accession could not be verified. [Observers' article, print pp. 10–17](https://publ.lib.ru/ARCHIVES/P/%27%27Priroda%27%27_%28jurnal%29/%cf%f0%e8%f0%ee%e4%e0,%201974,%20%b902.pdf#page=12) · [Penn State librarians on the IAA collection](https://journals.ala.org/index.php/lrts/article/viewFile/6557/8743)
- NASA catalogs *First Panoramas of the Lunar Surface*, volume 2, as Luna 13 dataset 66-116A-01A. A historical catalog lists full panoramas 2, 3 and 5 and 27 fragments across the five scans, with an English translation on microfiche. It describes additional analysis of the local relief and photogrammetry. The full volume and associated plates were unavailable for inspection in this run. The Russian State Archive of Scientific and Technical Documentation separately reports 66 frames and material that may overlap with the volume. [NASA catalog](https://pds-geosciences.wustl.edu/Lunar/urn-nasa-pds-apollodoc/document_common/catalog_lunar_mission_data_at_nssdc.pdf) · [NASA archive request office](https://nssdc.gsfc.nasa.gov/about/about_cruso.html) · [Russian National Library catalog](https://rusneb.ru/catalog/000200_000018_rc_4727860/) · [Russian state archive](https://rgantd.ru/news/pamyatnye-daty/zagadochnye-fotosnimki-luny-13-/)
- The first panorama was transmitted starting at 12:15 UTC on December 25. The JPL Horizons lunar mean-Earth frame gives a spherical solar-center elevation of about 5.1° at the NASA site at the start and 5.9° after a 100-minute scan. Treating the reported 6° elevation as rounded to the nearest degree, varying its time across the scan and holding latitude at 18.87° N gives about 62.5° W to 60.6° W. That range is approximately 55 km across and assumes a level horizon. It provides no tighter search region. [Contemporary TASS report](https://dspace.nplg.gov.ge/bitstream/1234/506308/1/Zaria_Vostoka_1966_N297-.pdf) · [Soviet account of the angles](https://retrolib.pdp-11.ru/books13/1972_minchin_ulubekov.pdf) · [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/)

## Reproduce the image tests

Run these commands from the extracted archive. The downloader requires network access to LROC QuickMap and saves the source cutouts locally. The CSVs contain the top 300 peaks per score and the JSONs record the best nearby control even if it ranked lower.

```text
python -m pip install numpy scipy opencv-python-headless pillow requests shapely pyproj
python recheck/audit_footprints.py sources/quickmap-footprints.geojson
python recheck/fetch_controls.py
python recheck/hardware_screen.py a11
python recheck/hardware_screen.py a12
python recheck/hardware_screen.py s5
python orbital_tiles.py M114362299LC M1471857800RC M1424973003LC M1262888907LC M1522172705LC --half-km 0.90
python recheck/hardware_screen.py luna13-core
python recheck/heldout_flag.py
```

The coverage audit, footprint snapshots and the Horizons ephemeris are included under `sources/`. The regional terrain screen is in the first-pass search archive.
