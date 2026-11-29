<!-- public -->
# unsolved

Historical, space and science questions worked from public archives, scans and imagery. A few are settled. Most aren't. Each folder records what was checked, what was ruled out and what's still open.

Worked on with AI tools. Sources are primary where possible. Leads are labelled as leads.

| Folder | Question | Where it stands |
|---|---|---|
| `paris-1889-recording` | What the Tacianu Sisters sang on an Edison cylinder, Paris, 29 Aug 1889 | Song unidentified. Likely the gala encore the press called a "Chanson russe". Cylinder Archive audio has about 4.19 s missing from the NPS MP3 |
| `civil-war-backdrop` | Studio behind a painted Civil War portrait backdrop | Same canvas found in four Library of Congress portraits. Studio and sitters unidentified |
| `genizah-palimpsest` | Erased Greek under Hebrew letters, NLI 577.4/102 | Text unidentified. Faint verso lines located and separated from show-through |
| `linear-a-fractions` | What two disputed Linear A tablets constrain | Conditional audit, not a decipherment. Motivating anomalies already known |
| `bass-harbor-wave-1926` | Coastal waves in Maine, 9 Jan 1926 | Reported footprint widened. Timings compared. Cause open |
| `mars-6-lander` | Mars 6 lander, 1974 | 1975 landing coordinates checked against the original scan; a common variant misreads the minutes. No hardware identified in HiRISE |
| `surveyor-4` | Surveyor 4 crash site on the Moon, 1967 | No candidate. An intact landing inside the ellipse now unlikely (detection probability 0.76–0.85) |
| `luna-13` | Luna 13 lander on the Moon, 1966 | No lander identified. About 45 km² of LRO imagery compared with the lander's panorama terrain. One recurring bright spot, possibly natural |
| `tess-asteroids` | Asteroids in two TESS planet candidates | TOI 225.01's dip is asteroid (486) Cremona, matched within 0.42 px. (3321) Dasha explains about half of TOI 2456.01. 11 more candidates screened, nothing new |
| `planet-nine-iras` | Proposed Planet Nine pair in IRAS and AKARI | Likely a false association. The IRAS peak stays put between 1983 scans instead of moving |
| `herculaneum-pherc125` | New letters in Herculaneum scroll PHerc. 125 | Parked. 38 CT windows screened, no new letters verified. One apparent stroke traced to a mesh artifact |
| `lost-film-bits-and-pieces-55` | Diving fragment in Eye Filmmuseum's Bits & Pieces 55 | Frame matches to White Shadows in the South Seas (1928). A viewer named the film first; this adds the frame evidence |
| `kumani-mud-volcano` | Kumani mud-volcano island, Caspian Sea | Landsat supports a March 2001 emergence. The 2023 island sat about 550 m west of earlier ones. 2025 disappearance partly constrained |
| `mystery-collier` | Unidentified collier wreck, Stellwagen Bank | Unidentified. Modoc's length fits; its beam and reported abandonment place don't. Three other ships fit worse |

## Data

Archive scans, imagery and audio are not copied here. Most belong to the archives that hold them. `DATA.md` and `data-manifest.csv` in each folder list every file used, with size and SHA-256. Source URLs and catalogue numbers are in the notes.

## Running

Scripts are Python. Folders with a `pyproject.toml` run with `uv run`. Others say what they need at the top of the script.

## License

Code: MIT. Text and notes: CC BY 4.0. Archive material stays under its holder's terms.
