Gaia alert and TESS coverage screen
===================================

Scope and result

The Gaia Science Alerts download contains 27,076 entries. The search selects
774 from the TESS era by microlensing-related metadata (691) or generic
Galactic-plane brightening metadata (83). It tests CCD positions from
tess-point and the actual MIT timestamps within 75 days of the Gaia trigger.
It finds 142 events in recorded TESS coverage, including 58 in sectors with
200-second full-frame cadence. Gaia's public time series supported scoring
137 of 142 and 55 of 58, respectively. The 296 entries in NASA's confirmed
microlensing planet snapshot are cross-checked by coordinate and alias.
A footprint means usable geometry and a recorded spacecraft interval.
It does not establish the source was detected or the pixel data are clean.

The positive reference, Gaia23bra b, is recovered in sectors 63 and 64, with the
model peak in sector 64. Its Gaia catalog description is generic brightening.
The exact NASA confirmed-planet designation is Gaia23braL b. TESS pixel tests
recover the two published caustic crossings at JD 2460050.88 and 2460059.22.
The median enhancements in the target aperture are 158 and 99 electron/s,
respectively, in 0.08-d windows. The analysis recovers the known signal without
a special astrophysical model for the two peaks. These measurements serve as
a pipeline check, not updated measurements of the planet.

The ranking also recovers Gaia23ats, already reported as a caustic-crossing
binary lens in a 2023 presentation, and Gaia23bey, cited in the Gaia23bra paper
as work in preparation. The published team already states it mines overlapping
Gaia alerts. Treat the rankings as an independent reproduction and triage.

Gaia24bnd / AT2024msw is the best conditional next lead from this screen.
A co-spatial independent cross-match to ZTF24aarutqp has a mean separation
of 0.18 arcsecond and 12 positive r-band difference detections, at 11 epochs
between June 8 and July 16, 2024. ALeRCE's corrected r-band magnitudes brighten
from 18.88 to 18.53 on June 24 and June 29 and fade to 18.63 by July 16. This
supports an astrophysical brightening and does not distinguish microlensing
from intrinsic variability. A secondary compilation marks the object CV
without a classification report in TNS. Full-baseline ZTF data are needed to
test recurrence, and only one alerted band is available. The known-index
match did not show an existing planet.

TESS sector 80 has 11,157 cadences at this position, including 9,225 unflagged.
The nominal Gaia-only model peak on June 22 was unflagged. The brightest
observed Gaia visit on June 23 was in the predicted stray-light interval.
At those two epochs the difference-aperture enhancement in the same 0.08-d
window was 0.2 and -0.5 electron/s, respectively. The second check retains
only the predicted stray-light bit and excludes other flags. Broad changes
at the target are smaller than some nearby field changes and do not localize
cleanly. There is no significant TESS anomaly here that warrants a planet
claim. The sparser Gaia visits and the noisy one-band ZTF time series leave
shorter or weaker signals unresolved.

Gaia23bvi is a fainter secondary lead. The alert describes possible
microlensing and Gaia samples a 0.37-mag excursion, with no significant
historical bright outliers under our cut. It is observed in sector 65.
The crude difference extraction does not resolve an obvious brightening
at the target in the sector. Gaia23bsc also lies in sector 65, has 12
historical bright outliers in Gaia, and shows no clear source-localized
excess in the tested peak window. No candidate planet was found.

Reproduction on Windows

Use Python 3.12. Run from this directory.

    py -3.12 -m pip install --target deps tess-point==0.9.5.post1 scipy
    py -3.12 fetch_catalogs.py
    py -3.12 scan_footprint.py
    py -3.12 rank_candidates.py
    $env:GAIA_TESS_MIN_SECTOR = '1'
    py -3.12 rank_candidates.py
    Remove-Item Env:GAIA_TESS_MIN_SECTOR

The last run is optional and includes the older 10-minute and 30-minute
full-frame observations. The supplied footprint.json and ranking outputs
were generated with the catalog snapshot below. Rank is a heuristic for
selecting targets and is not a detection significance. An alert date
approximates the transient date. Gaia observation visits are grouped within
0.32 days. A robust point-lens model with fixed median baseline estimates
a plausible peak, independent of the brightest sampled visit. Gaia TCB and
TESS clock values were treated as comparable at the day-level rank. Both
sensitive boundaries and precise timings require explicit time standards.

Optional TESS pixel analysis downloads roughly 50 MB per target-sector.
The large calibrated cutouts are not kept with this folder.

    py -3.12 get_candidates.py Gaia23bra Gaia23ats Gaia24bnd Gaia23bvi Gaia23bsc
    py -3.12 inspect_fits.py
    py -3.12 quickdiff.py
    py -3.12 check_positives.py

The target-masked frame model fits background, reference, and the
reference's first spatial derivatives on surrounding pixels. The scripts
measure the residual with a Gaussian aperture and examine controls nearby.
A mask sensitivity check uses the 2048 FFI predicted stray-light flag.
The method is a screening control, not a catalog-quality photometric
reduction. Raw data are available from MAST on request.

Public source pointers

Gaia Science Alerts catalog
https://gsaweb.ast.cam.ac.uk/alerts/alerts.csv
SHA256 24BABF44F90A70DBAA7063F00D45F9B691BC6F2390C20D8E2668EC80762BB1A0
Each event curve comes from
https://gsaweb.ast.cam.ac.uk/alerts/alert/Gaia23bra/lightcurve.csv/
We acknowledge ESA Gaia, DPAC and the Photometric Science Alerts Team.

TESS FFI live times
https://tess.mit.edu/public/files/TESS_FFI_observation_times.csv
SHA256 BEE422B88CD99F3A2B83DBCFF3ACD6A50FCB6051B3FFE3F6232DDDE6079D8050
Footprints https://github.com/tessgi/tess-point
Cutouts https://mast.stsci.edu/tesscut/
Sector 80 documentation https://tasoc.dk/docs/release_notes/tess_sector_80_drn112_v01.pdf

NASA Exoplanet Archive planetary systems table
https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html
Fetch script specifies the exact SQL. Input SHA256
4C956EB99BDB990770C6530B09A58A86334434ACDB44DC3A44B0031161543B52

Gaia23bra paper https://doi.org/10.3847/2041-8213/ae7a50
Gaia23ats presentation https://www.pta.edu.pl/zjazd41/wp-content/uploads/2023/11/1309_06_Wyrzykowski_Zielinski.pdf
Gaia24bnd TNS entry https://www.wis-tns.org/object/2024msw/
ZTF24aarutqp archive https://api.alerce.online/ztf/v1/objects/ZTF24aarutqp/lightcurve
Secondary CV classification https://rochesterastronomy.org/sn2024/boneyard.html

