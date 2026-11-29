"""Add the verified Collier follow-up to Shipwreck Hunter's local case."""
import hashlib
import json
import sqlite3
from pathlib import Path

from bs4 import BeautifulSoup
import pymupdf
from backend import db, investigations, research

CASE = "mystery-collier"
WORK = Path(__file__).resolve().parent
SITE = investigations.get(CASE)
BATHY = json.loads((WORK / "bathy_check.json").read_text(encoding="utf-8"))
AGE_URL = "https://www.ibiblio.org/hyperwar/AMH/USMM/Annual_List/"
HULL_URL = "https://repository.library.noaa.gov/view/noaa/64395/noaa_64395_DS1.pdf"

def persist_source(key, title, url, raw, description, text, **detail):
    digest = hashlib.sha256(raw).hexdigest()
    (db.DATA / "sources" / digest).write_bytes(raw)
    (db.DATA / "sources" / (digest + ".txt")).write_text(text, encoding="utf-8")
    db.put("source", {
        "title": title,
        "url": url,
        "status": "retrieved",
        "retrieved": db.now(),
        "sha256": digest,
        "reliability": description,
        "text": text,
        **detail,
    }, key)
    investigations.link(CASE, "source", key)
    return key

def pdf_source(key, title, url, file, pages, text, *, resolved_url=None):
    with pymupdf.open(WORK / file) as original, pymupdf.open() as excerpt:
        for page in pages:
            excerpt.insert_pdf(original, from_page=page-1, to_page=page-1)
        raw = excerpt.tobytes()
    return persist_source(key, title, url, raw, "Selected pages of the original scan or paper",
                          text, resolved_url=resolved_url or url, original_pdf_pages=pages)

def html_source(key, title, url, file, description):
    raw = (WORK / file).read_bytes()
    text = BeautifulSoup(raw, "html.parser").get_text(" ", strip=True)
    return persist_source(key, title, url, raw, description, text)

backup = WORK / "shipwreck-hunter-before-collier.sqlite"
if not backup.exists():
    with db.connect() as current, sqlite3.connect(backup) as copy:
        current.backup(copy)

hull = pdf_source(
    "collier-meyer-kaiser-2022", "Meyer-Kaiser et al. (2022), survey of Stellwagen wrecks",
    HULL_URL, "ecology2022.pdf", [4, 9, 24],
    "The team analyzed 155 Mystery Collier frames. It reports the surviving hull at 30 m long by 6 m beam "
    "and 4 m vertical relief, with superstructure and hull above the original waterline missing. "
    "Copper sheathing is attached to the wood below that line. Figure 1 discloses that the plotted points "
    "are deliberately displaced and cannot provide exact site coordinates.",
)
register = pdf_source(
    "collier-us-register-1908", "U.S. Bureau of Navigation, Merchant Vessels, 1908",
    AGE_URL+"1908.pdf#page=110", "merchant1908.pdf", [110],
    "Printed p. 102. Modoc no. 91519, J.W.T.H., schooner, 189 gross and 155 net register tons; "
    "99.8 ft length, 29.4 ft breadth, 8.5 ft depth, 6 crew; built in Columbia Falls, Maine in 1882; home port Machias.",
)
loss = pdf_source(
    "collier-us-loss-1909", "U.S. Bureau of Navigation, Sailing vessel losses, fiscal 1909",
    AGE_URL+"1909.pdf#page=397", "merchant1909.pdf", [397],
    "Printed p. 389. Modoc no. 91519: abandoned 29 December 1908, Cape Ann, Massachusetts, "
    "seven on board, zero lives lost. Myra W. Spear no. 92056 is listed immediately after and reported foundered.",
)
lloyds = pdf_source(
    "collier-lloyds-loss-1908", "Lloyd's Register, October–December 1908 Casualty Returns",
    "https://lloyds-production.s3.amazonaws.com/_file/general/1908-casualty-returns.pdf#page=29",
    "lloyds1908.pdf", [29],
    "Printed p. 9, Abandoned at Sea. Modoc, Lloyd's entry 718, wooden schooner, New York to Eastport, coal, "
    "5 miles off Cape Ann, 29 December. The scan reads 5, not 15. No bearing or nautical reference point is specified. "
    "Myra W. Spear: New London to Salem, railroad ties. The American return and Lloyd's differ on the Spear's reported loss details.",
    resolved_url="https://f.openpdfs.org/qlgyMXamgMG.pdf#page=29",
)
press = pdf_source(
    "collier-evening-chronicle-1909", "The Evening Chronicle, St. John's, 5 January 1909",
    "https://dai.mun.ca/pdfs/evechronicle/EveningChronicle19090105.pdf#page=4",
    "eveningchronicle.pdf", [4],
    "Printed p. 4, Yankee Vessels Lost. The report places the loss off Maine on Dec. 29 "
    "and credits the Gloucester schooner Rob Roy with rescuing six people just before Modoc was about to sink. "
    "It is a contemporary account with a conflicting locality and count, not a georeferenced eyewitness deposition.",
)
later = pdf_source(
    "collier-us-loss-1911", "U.S. Bureau of Navigation, Sailing vessel losses, fiscal 1911",
    AGE_URL+"1911.pdf#page=419", "merchant1911.pdf", [419],
    "Printed p. 411. Multnomah no. 92110, a 124-gross-ton schooner, stranded off Cape Ann on 16 June 1910. "
    "Marcus Edwards no. 90754, a 227-gross-ton schooner, reported foundered off Cape Cod on 15 December 1910. "
    "Lloyd's 1911 missing-vessel return provides the less precise last-known point of departure, Vineyard Haven.",
)
expedition = html_source(
    "collier-modoc-expedition-hypothesis", "2020 expedition account, The Case of the Mystery Schooner",
    "https://www.marine-ed.org/news/the-case-of-the-mystery-schooner-at-stellwagen", "expedition.html",
    "Expedition participant's contemporary account, names Modoc as Calvin Mires's hypothesis.",
)
ncei = html_source(
    "collier-noaa-imagery-archive", "NOAA NCEI archive request for the WHOI Stellwagen imagery",
    "https://www.ncei.noaa.gov/archive/atrac/projectdetails.html?id=16630", "ncei.html",
    "NOAA project tracking record. Ingest listed as pending on the retrieved page.",
)
usgs = html_source(
    "collier-usgs-bathymetry", "USGS Data Series 99, Massachusetts Bay multibeam depths",
    "https://cmgds.marine.usgs.gov/catalog/whcmsc/data_series/DS-99/mb_bathy10m.arcg.html", "usgs.html",
    "Metadata for the 10 m grid. Bathymetry check used positive depths and excluded masked cells.",
)
index = pdf_source(
    "collier-chronological-index", "International Maritime Library, chronological casualty index",
    "https://internationalmaritimelibrary.org/wp-content/uploads/2024/03/Chronological_Disasters-compressed.pdf",
    "casualty-index.pdf", [149, 162],
    "Search seed. A broad screen of the book filtered 3,691 parsed schooner rows from 1840–1930 to 1,481 rows "
    "with a regional or unspecified loss and a broad tonnage band or unrecorded size. These are indexed "
    "casualty rows, including duplicate vessels and nonfinal casualties, not 1,481 confirmed losses.",
)

def claim(subject, field, value, source, locator, stance, key):
    db.claim(subject, field, value, source, locator, stance, key)

claim(CASE, "2020 surviving-hull dimensions",
      "30 m long, 6 m beam, 4 m vertical relief.", hull,
      "Results, Mystery Collier, manuscript p. 9", "published measurement", "collier-2022-size")
claim(CASE, "Missing upper hull",
      "The hull above the original waterline was missing by 2020. Copper sheathing held the surviving lower hull together.",
      hull, "Results, Mystery Collier and Fig. 6", "published observation", "collier-2022-lower-hull")

modoc = "modoc-91519"
contradictions = [
    "The 29.4 ft intact beam is 6.4 ft wider than NOAA's sonar estimate and about 9.7 ft wider than the published 2020 surviving beam. No reconstruction ties those measurements together.",
    "Lloyd's places abandonment five miles off Cape Ann, while the perturbed figure shows the surveyed cluster roughly 14–17 nautical miles from Cape Ann Light. The two positions are not directly comparable without a better abandonment bearing and final-sinking record.",
    "The Evening Chronicle places the sinking off Maine and says the ship was close to sinking at the rescue. The American return records abandonment off Cape Ann and gives a different onboard count.",
]
db.put("vessel", {
    "site_id": CASE, "name": "Modoc", "aliases": [], "official_number": "91519",
    "length_m": 99.8*.3048, "beam_m": 29.4*.3048,
    "construction": "wood", "rig": "schooner", "cargo": "coal",
    "loss_date": "1908-12-29", "loss_location": "Five miles off Cape Ann at abandonment per Lloyd's, exact final loss position unknown",
    "excluded": False, "contradictions": contradictions,
    "notes": "Expedition hypothesis from 2020. This is the most specific coal-carrying lead checked in this pass. Width and casualty position remain unresolved.",
    "source_ids": [register, loss, lloyds, press, expedition, hull],
}, modoc)
claim(modoc, "Registered dimensions", "99.8 × 29.4 × 8.5 ft; Machias official no. 91519.",
      register, "Printed p. 102, Modoc row", "primary record", "modoc-91519-registry")
claim(modoc, "Final cargo and abandonment", "Coal, New York to Eastport, abandoned five miles off Cape Ann on 29 December.",
      lloyds, "Fourth quarter, printed p. 9, Modoc row", "primary record", "modoc-91519-lloyds")
claim(modoc, "Rescue account", "The Rob Roy rescued the crew when the ship was reported near sinking. The newspaper places the incident off Maine.",
      press, "Printed p. 4, Yankee Vessels Lost", "conflicting newspaper report", "modoc-91519-press")

db.put("research_note", {
    "site_id": CASE, "subject": "Modoc follow-up: registry, casualty records and depth check",
    "created": db.now(), "status": "AI hypothesis; unreviewed",
    "source_ids": [hull, register, loss, later, lloyds, press, expedition, ncei, usgs, index],
    "contradictions": contradictions,
    "text": (
        "Calvin Mires proposed Modoc in 2020. Original registries and casualty records verify the specific ship and coal voyage. "
        "The surviving hull measurements agree with the vessel in approximate length but leave a substantial beam gap. "
        "Comparing geodesic distances on USGS 10 m soundings, the closest cell at least 400 ft deep was "
        f"{BATHY['Cape Ann Light']['nearest_distance_nm_by_depth_m']['121.92']:.2f} nautical miles from Cape Ann Light "
        f"and {BATHY['Cape Ann Lighted Whistle Buoy (modern sensitivity check)']['nearest_distance_nm_by_depth_m']['121.92']:.2f} from a modern offshore buoy used for sensitivity, "
        "over surveyed cells only. Unknown reference point, limited coverage and any post-rescue drift prevent a depth exclusion. "
        "The printed research map has deliberately perturbed, unlabeled site markers, so the broad offshore comparison is approximate."
        + chr(10)*2 +
        "Nearby alternative checks: Multnomah's primary return records a stranding. Lloyd's gives Myra W. Spear railroad ties as cargo. "
        "Marcus Edwards was a longer, three-masted schooner that disappeared after leaving Vineyard Haven, with no verified coal cargo. "
        "The casualty index was screened broadly to find leads, but the list has incomplete and sometimes contradictory records."
        + chr(10)*2 +
        "The 2022 paper reports 155 Collier frame grabs. NCEI approved the archive request but still lists ingest pending on the project page. "
        "A contemporaneous account with a bearing and time of sinking, or a scaled upper/lower hull comparison and an identifiable feature from the original ROV frames, would discriminate between candidates."
    ),
}, "collier-modoc-follow-up")

db.put("site", {**SITE,
    "conclusion": (
        "The Mystery Collier is unidentified. Modoc (official no. 91519), proposed by the 2020 expedition, "
        "is a documented regional coal schooner lead with a compatible approximate length. The intact beam and reported abandonment "
        "area require reconciliation with the surviving hull and location before any identification."
    ),
}, CASE)

report = research.report(CASE)
for phrase in ("Modoc", "29.4", "155 Collier frame grabs", "Modoc follow-up"):
    if phrase not in report:
        raise RuntimeError(f"Missing in generated case report: {phrase}")
print("Saved", len(investigations.sources(CASE)), "case sources total,", len(investigations.notes(CASE)), "case notes total.")
print("Status:", investigations.get(CASE)["status"], "| Historical lead:", db.get("vessel", modoc)["name"])

