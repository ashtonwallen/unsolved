Mystery Collier, Stellwagen Bank
Assessment: unidentified. Modoc is an existing expedition hypothesis.

The two strongest checks

1. The 1908 U.S. register identifies Modoc as Machias schooner 91519, registered 99.8 ft long and 29.4 ft broad. NOAA's public sidescan estimate is 108 by 23 ft. Meyer-Kaiser et al. measured a surviving hull of 30 by 6 m (98.4 by 19.7 ft) and observed that the hull above the original waterline had disappeared. The comparable length makes Modoc worth examining. The 6.4 to 9.7 ft beam difference still needs a hull-form or survey explanation.

2. Lloyd's lists Modoc's New York to Eastport coal voyage and abandonment 5 miles off Cape Ann on December 29, 1908. The U.S. casualty table agrees on date and general locality. An independent contemporary report credits the fishing schooner Rob Roy with the rescue, places the incident off Maine, and describes the vessel as close to sinking. The accounts differ on the number aboard. No verified source gives a precise final sinking position or documents how long the abandoned vessel stayed afloat.

   The 2022 research map has three undesignated site markers roughly 14 to 17 nautical miles from Cape Ann Light, based on the map's printed scale and coordinates. The caption explicitly discloses randomized locations. These are rough comparison distances from plotted marks and cannot be used for vessel navigation or site identification.

Depth

The script checks shore and offshore navigation references against USGS Data Series 99, a 10 m multibeam bathymetry grid with gaps. Among its measured cells, the nearest depth of at least 400 ft is 6.394 nautical miles from Cape Ann Light, 7.431 from Straitsmouth Island Light, and 3.951 from a modern offshore whistle buoy. The last test does not establish the 1908 buoy location or show that Lloyd's used it. Unknown reference point, rounding, missing grid coverage and any drift before sinking prevent ruling out Modoc by depth.

Other vessels

Multnomah, a similarly plausible casualty based on the index label Cape Ann, is listed as stranded in the original 1911 U.S. loss return. Lloyd's lists railroad ties for Myra W. Spear, in contrast with the coal cargo at the Mystery Collier. Lloyd's lists Marcus Edwards as a three-masted schooner last seen departing Vineyard Haven for Bar Harbor. Its coal cargo is unverified, and its registered 118 ft length exceeds both wreck estimates. These checks do not exhaust the list.

The broad casualty-index screen was used to find leads. It retained 1,481 entries, including duplicate vessels, nonfinal casualties, and records with vague locations. It did not establish 1,481 unique or eligible hulls.

The 2022 study says the team analyzed 155 Mystery Collier stills. The NOAA archive appraisal was approved and the public project record lists ingest as pending. A hull profile, clearly marked bell or other diagnostic artifact, or a contemporary report with a bearing and witnessed final sinking is the next discriminating evidence.

Source links

NOAA wreck profile:
https://stellwagen.noaa.gov/maritime/mystery-collier.html

2020 expedition report, prior Modoc hypothesis:
https://www.marine-ed.org/news/the-case-of-the-mystery-schooner-at-stellwagen

2022 hull measurements, manuscript p. 9, and map, Fig. 1:
https://repository.library.noaa.gov/view/noaa/64395/noaa_64395_DS1.pdf

1908 U.S. merchant register, p. 102:
https://www.ibiblio.org/hyperwar/AMH/USMM/Annual_List/1908.pdf#page=110

Fiscal 1909 U.S. loss return, p. 389:
https://www.ibiblio.org/hyperwar/AMH/USMM/Annual_List/1909.pdf#page=397

Lloyd's 1908 Q4 casualty return, p. 9, scan mirror:
https://f.openpdfs.org/qlgyMXamgMG.pdf#page=29

Evening Chronicle, 5 January 1909, p. 4:
https://dai.mun.ca/pdfs/evechronicle/EveningChronicle19090105.pdf#page=4

Fiscal 1911 U.S. loss return, p. 411:
https://www.ibiblio.org/hyperwar/AMH/USMM/Annual_List/1911.pdf#page=419

Lloyd's 1911 casualty returns (Marcus Edwards):
https://lloyds-production.s3.amazonaws.com/_file/general/1911-casualty-returns.pdf

USGS Data Series 99:
https://cmgds.marine.usgs.gov/catalog/whcmsc/data_series/DS-99/mb_bathy10m.arcg.html

USGS grid download for bathy_depth.py:
https://pubs.usgs.gov/ds/99/massbay_gis/2_multibeam/grids/mb_bathy10m.zip

International Maritime Library input for sweep_index.py (save as casualty-index.pdf):
https://internationalmaritimelibrary.org/wp-content/uploads/2024/03/Chronological_Disasters-compressed.pdf

NOAA archive project:
https://www.ncei.noaa.gov/archive/atrac/projectdetails.html?id=16630

To reproduce, save the two inputs next to the Python scripts and run the scripts from that directory. Install numpy, rasterio, and pyproj for the grid check, and pymupdf for the index scan.
