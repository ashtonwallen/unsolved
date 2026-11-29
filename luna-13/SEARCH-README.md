# Luna 13 archival image search

This is a reproducibility archive for an exploratory search of the 1966 Luna 13 landing site. Coordinates in the CSV files identify automated screening flags. A flag can be an ordinary lunar crater, and repeated coverage can generate several flags for the same feature.

## Search design

Two overlapping five-by-five-kilometer boxes were checked. The first is centered at NASA's catalog position, 18.87° N, 62.05° W. The second is centered at 19.00° N, 62.08° W, an approximate coordinate read from the drawn probable region in figure 63 of Philip Stooke's *Moon Chronicle*, section 2. The drawn region is substantially larger than the boxes. The atlas center is a search choice, with no statistical confidence level.

- The original Soviet panoramas and Stooke's figures 65–66 describe a shallow crater about eight meters across, with a larger nearby crater approximately north-northwest. The distances in the larger diagram are uncertain.
- The terrain templates were rendered from the IKI-linked 3D reconstruction, with a range of horizontal scales and the lighting of each LROC observation. The reconstruction is an interpretation of the historical photos. Its built-in geometry lacks a complete, measured survey of the original scene.
- NASA LROC QuickMap products were resampled from their native resolution onto a common grid of approximately 0.62 m east-west by 0.65 m north-south. Relative shifts were fitted using terrain tie points. The fitted registration improves comparisons between frames. The reference frame's absolute coordinate error can still be several to tens of meters.
- The candidate filter looked for a nearby crater 13–57 m from the modeled lander, within 22.5° of a bearing of 330°. The same test was repeated in three other directions as controls.
- For flags with additional low-Sun coverage, the shadow pass compared an approximate 0.6 m capsule model with observed brightness in two independent images. The shadow scores measure local contrast in robust standard-deviation units. They are heuristic scores and do not represent a calibrated probability or discovery significance.
- The injection test added a synthetic terrain brightness pattern to real image backgrounds. It measures this implementation's sensitivity under the stated assumptions. It does not estimate the probability of detecting Luna 13.

## Audit files

- `qm-survey.json` contains the source image metadata and tile templates.
- `results/*-summary.json` contains coverage, counts and actual camera pairs.
- `results/*-ranked.csv`, `results/*-context.csv` and `results/*-shadow.csv` show successive screening outputs.
- `results/*-montage.png` shows registered crops used to assess the flags by eye. In the image plates, brightness stretches can differ between crops. NASA/GSFC/Arizona State University LROC imagery, via QuickMap.
- `results/sensitivity.json` records the background-injection check.

## Reproduce

Use Python 3.12 or later with NumPy, SciPy, OpenCV, Pillow, requests, Shapely and pyproj. Save the historical reconstruction page as HTML and pass it to `prepare_scene.py`. The terrain assets and orbital cutouts are available from the linked sources and are retrieved separately.

```text
python -m pip install numpy scipy opencv-python-headless pillow requests shapely pyproj
python prepare_scene.py <saved lunar reconstruction HTML>

python orbital_tiles.py M114362299LC M1471857800RC M1424973003LC M1262888907LC M1522172705LC --half-km 0.90
python terrain_match.py M114362299LC M1471857800RC M1522172705LC M1424973003LC M1262888907LC --controls --shallow-filter --label model-shallow --threshold 0.46
python sensitivity_check.py

python orbital_tiles.py M1494083888LC M129696681RC M114362299RC M114362299LC M1471857800RC M1471857800LC M1424973003LC M1424973003RC M1262888907LC M1352206777RC --half-km 2.5
python regional_scan.py
python context_check.py
python regional_followup.py

python orbital_tiles.py M1494083888LC M129696681RC M114362299RC M114362299LC M1471857800RC M1471857800LC M1424973003LC M1424973003RC M1262888907LC M1352206777RC --half-km 2.5 --lat 19 --lon -62.08
python regional_scan.py --label atlas-north --suffix 62.167195-18.917555
python context_check.py --label atlas-north --suffix 62.167195-18.917555
python regional_followup.py --label atlas-north --suffix 62.167195-18.917555
```

## Sources

- [NASA spacecraft location catalog](https://nssdc.gsfc.nasa.gov/planetary/lunar/lunar_artifact_impacts.html)
- [Phil Stooke, Moon Chronicle, section 2](https://publish.uwo.ca/~pjstooke/moon-chronicle.htm)
- [Original Luna 13 photograph scans, Russian State Archive of Scientific and Technical Documentation](https://rgantd.ru/news/pamyatnye-daty/zagadochnye-fotosnimki-luny-13-/)
- [IKI reconstruction description and credits](https://iki.cosmos.ru/en/node/1363) and [Luna 13 scene](https://engine9.ru/luna13.html)
- [LROC product search](https://data.lroc.im-ldi.com/lroc/search) and [QuickMap](https://quickmap.lroc.im-ldi.com/)
