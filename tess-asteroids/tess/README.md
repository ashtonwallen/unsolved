# Asteroids in two TESS transit candidates

## Findings

| TESS event | Asteroid | Evidence |
| --- | --- | --- |
| TOI 225.01, TIC 47525799, Sector 2 | **(486) Cremona** | The brightest moving feature in each of six difference-image stacks lies within 0.42 pixels of the predicted position. Using the same 13 target pixels and a clean background estimate changed the median central flux from −0.660% to +0.063%. |
| TOI 2456.01, TIC 311271011, Sector 32 | **(3321) Dasha** | Independent full-frame cutouts show a moving feature within 0.45 pixels of the predicted positions in four image stacks. It crossed the edge of the SPOC background area. Repeating the photometry with unaffected background pixels reduced the central median dip from 989 to 428 ppm. This supports contamination as a contributor. The remaining dip is unresolved. |

Magliano et al. rejected both events in 2024. They documented an unnamed Solar System object for TOI 225.01 and described a similar background event for TOI 2456.01. ExoFOP includes a 2019 TOI 225.01 animation already describing a passing asteroid. Searches by target identifiers and asteroid names turned up no previous public identification of these specific asteroids, and publication priority is unverified. A NASA Exoplanet Archive query on November 19, 2026 still returned PC for both entries at the same event epochs. A catalog disposition represents the record we queried and may change.

- [Magliano et al., §3.4 and Figures 9–10](https://arxiv.org/html/2401.10072v1#S3.SS4)
- [ExoFOP TOI 225.01](https://exofop.ipac.caltech.edu/tess/target.php?id=47525799) and [TOI 2456.01](https://exofop.ipac.caltech.edu/tess/target.php?id=311271011)
- [Live NASA TOI rows](https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select%20toi%2Ctid%2Cpl_tranmid%2Cpl_trandurh%2Cpl_trandep%2Ctfopwg_disp%2Crowupdate%20from%20toi%20where%20toi%20in%20%28%27225.01%27%2C%272456.01%27%29&format=csv)

## Candidate screen

The starting sample was the 38 events that passed Magliano et al.'s vetting. Seven now show confirmed-planet status in NASA's archive. The population for the screen was the 11 remaining candidates within 25° of the ecliptic. The search included the original events, a later epoch for TOI 5564.01 and the two published false positives above. It returned 126 valid SkyBoT responses across 14 event windows, including valid empty results. At each event the algorithm queries nine times with a nominal 0.4° search radius from TESS. It interpolates each returned track around the event and reports nominal angular separations and SkyBoT V magnitudes. The cone search uses a bounded timing allowance. The pixel checks instead remove the FITS cadence's `TIMECORR` and convert to UTC for the JPL Horizons observer `500@-95`.

None of the 11 passed the moving-object and photometry checks as a new false positive. TOI 5523.01's closest nominal tracks were much too faint to explain its 2.8% dip. TOI 5563.01's closest nominal object had poorly constrained astrometry and low predicted brightness. TOI 2472.01 had a predicted V=19.9 asteroid, (438025) 2004 CA52, grazing its QLP background annulus. The original QLP light curve shows small, default and large aperture depths of 410, 432 and 452 ppm. It shows a below-baseline background near the predicted closest pass and a FFI cutout without a clear coherent bright track. Estimated asteroid flux is roughly 42 ppm before background estimation, using SkyBoT V as a proxy for TESS magnitude. This scale and the aperture tests argue against it causing the dip. The screen is limited to cataloged bodies with usable orbits and sampled times. SkyBoT V-to-TESS flux comparisons are approximate and all quoted offsets describe pixel centers in calibrated images.

Independent public photometry also shows repeated dips for TOI 772.02, 4326.01 and 5564.01. The original TOI 5564.01 event is in Sector 19 at BJD(TDB) 2458840.5352. Its current NASA epoch refers to a later dip in Sector 59. The strongest fading pixel in both images is within 0.6 pixels of the catalog position. Blending limits source attribution.

- [Candidate list and controls](https://arxiv.org/html/2401.10072v1)
- [SkyBoT cone search](https://ssp.imcce.fr/webservices/skybot/howto/conesearch/) and [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/)
- [MAST TESS products](https://outerspace.stsci.edu/spaces/TESS/pages/14563420/2.0%2B-%2BData%2BProduct%2BOverview), [TESSCut](https://mast.stsci.edu/tesscut/docs/getting_started.html) and [QLP aperture method](https://arxiv.org/abs/2011.06459)

## Reproduce the screen and principal pixel checks

Use Python 3.12 or later. The archive contains the metadata, service responses, ephemerides, figures and measurement outputs. The commands download archived TESS observations when needed. Measurements use MAST TESS and QLP products. Difference images show background-subtracted residuals in calibrated TESS pixels.

```text
python -m pip install astropy beautifulsoup4 matplotlib numpy requests scipy
python screen.py --targets-file targets-final.json
python track_pixels.py 47525799 2 1355.119 4.81205 486 --label toi225-cremona
python track_pixels.py 311271011 32 2178.894556 1.85223 3321 --label toi2456-dasha
python ffi_track.py 2456 80.579870 10.575049 32 2178.894556 3321 --pixel-size 27 --hours -4 -2 0 2
python ffi_track.py 2472 67.042733 -3.145653 32 2198.852539 438025 --hours -3 -1 0 2
```

`cremona/` contains a second photometry implementation and the data underlying the main figure. It uses a different off-event reference and background mask from `track_pixels.py`, and measures the narrower central interval from −0.5 to +1 hour. Both reductions remove the dip. Follow `cremona/README-cremona.md` to reproduce its numbers. The same method was also verified against the published (4628) Laplace case in Cassese et al., using original Sector 45 20-second FITS products for TIC 81720355. [Cassese et al., Figure 2](https://arxiv.org/html/2601.02637v1#S2.F2)

`candidate-audit/` contains the input reconstruction, including the original observing sectors and vetted QLP sources. `controls/` contains the Laplace check and the repeat-transit check. To rerun the Laplace check, obtain the files `tess2021310001228-s0045-0000000081720355-0216-a_fast-tp.fits` and `tess2021310001228-s0045-0000000081720355-0216-a_fast-lc.fits` via [MAST](https://mast.stsci.edu/) and place them beside `controls/reproduce_laplace.py`. The repeat-transit script lists its source filenames. Its Sector 19 full-frame cutout of TIC 127505658 can be downloaded with TESSCut and saved as `tic127505658_s19_ffic.fits`.
