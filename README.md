<!-- public -->
# unsolved

Historical, space and science questions worked from public archives, scans and imagery. A few are settled and most are still open. Each folder records what was checked, what was ruled out and what's left.

Primary sources are used where possible, and anything that's still a guess is labelled as a lead. Worked on with AI tools.

| Folder | Question | Status |
|---|---|---|
| `paris-1889-recording` | What did the Tacianu Sisters sing on an Edison cylinder in Paris on 29 Aug 1889? | Song still unidentified. Probably the encore the press called a "Chanson russe". The Cylinder Archive audio has about 4.19 seconds that are missing from the NPS MP3 |
| `civil-war-backdrop` | Which studio used a painted backdrop seen in Civil War portraits? | The same canvas turns up in four Library of Congress portraits. The studio and sitters are still unidentified |
| `genizah-palimpsest` | What is the erased Greek under the Hebrew on fragment NLI 577.4/102? | Still unidentified. Faint lines on the back have been located and separated from ink showing through from the front |
| `linear-a-fractions` | What can two disputed Linear A tablets tell us about the fraction signs? | An audit of what they would and wouldn't imply. It isn't a decipherment, and the odd readings behind it were already known |
| `bass-harbor-wave-1926` | What caused the waves on the Maine coast on 9 Jan 1926? | Reports found from a wider area than before, and the timings compared. Cause still open |
| `mars-6-lander` | Where did the Mars 6 lander come down in 1974? | The 1975 landing coordinates were checked against the original scan, and a commonly copied version gets the minutes wrong. No hardware found in HiRISE images |
| `surveyor-4` | Where did Surveyor 4 crash on the Moon in 1967? | No candidate. The search would have found an intact lander 76–85% of the time, so it probably didn't land intact in the target area |
| `luna-13` | Where is the Luna 13 lander (1966)? | Not found. About 45 km² of LRO images were compared with the terrain in the lander's panoramas. One bright spot keeps showing up but could be natural |
| `tess-asteroids` | Were two TESS planet candidates actually asteroids? | Yes for TOI 225.01, which is asteroid (486) Cremona, matched to within 0.42 pixels. Asteroid (3321) Dasha accounts for about half of TOI 2456.01. 11 more candidates checked with nothing found |
| `planet-nine-iras` | Is the proposed Planet Nine pair in IRAS and AKARI data real? | Probably not. Between the 1983 IRAS scans the bright spot stays in place when a planet would have moved |
| `herculaneum-pherc125` | Are there readable new letters in Herculaneum scroll PHerc. 125? | On hold. 38 CT regions screened and no new letters confirmed. One promising stroke came from the 3D mesh rather than ink |
| `lost-film-bits-and-pieces-55` | Where does the diving fragment in Eye Filmmuseum's *Bits & Pieces* no. 55 come from? | *White Shadows in the South Seas* (1928), matched frame by frame |
| `kumani-mud-volcano` | When did the Kumani mud-volcano island in the Caspian appear and disappear? | Landsat shows land by March 2001. The 2023 island came up about 550 m west of earlier ones. Its 2025 disappearance is only partly pinned down |
| `mystery-collier` | Which coal ship is the unidentified wreck on Stellwagen Bank? | Still unidentified. The *Modoc* has the right length, but its beam and the place it was reported abandoned don't match. Three other ships fit worse |
| `ambrosiana-undertext` | What is the erased Latin text on folio 36v of Ambrosiana manuscript H 190 inf.? | The left side reads as consecutive text from 2 Corinthians 9, verses 4 to 8 and the start of verse 9. No earlier identification of the passage turned up. The right side, the date of the older writing and the kind of book it came from are still open, and nobody else has checked the reading yet |
| `mays-1948-box-score` | Is there a box score for the 11 Aug 1948 game in Tuscaloosa where Willie Mays homered for the Birmingham Black Barons? | Parked. Contemporary reports confirm Birmingham's 3–2 win over Cleveland and Mays's second-inning home run, but none of them gives player-by-player batting lines. The reports disagree on which Cleveland pitcher gave up the home run. Birmingham and Memphis library holdings are the main leads left |
| `gaia-tess-microlensing` | Can TESS images pick up short features of microlensing events flagged by Gaia alerts? | A pilot. Without being given the published times, the method found both sharp peaks of the known event Gaia23bra in TESS data, within 11 minutes of those times. Three other candidates showed no clear signal. ZTF data confirm that Gaia24bnd is a real transient, but whether it is microlensing is still open |

## Data

Archive scans, images and audio aren't copied here, and most belong to the archives that hold them. `DATA.md` and `data-manifest.csv` in each folder list every file used, with its size and SHA-256 hash. Source URLs and catalogue numbers are in the notes.

## Running

The scripts are Python. Folders with a `pyproject.toml` run with `uv run`, and the others say what they need at the top of each script.

## License

Code is MIT. Text and notes are CC BY 4.0. Archive material stays under the terms set by whoever holds it.
