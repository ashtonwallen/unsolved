"""Verify the Retrosheet status of the 1948 Tuscaloosa game."""

import csv
from hashlib import sha256
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile


GAME_ID = "BIR194808110"
CONTROL_ID = "BIR194808120"
RIGHTS = (
    "The information used here was obtained free of charge from and is "
    "copyrighted by Retrosheet. Interested parties may contact Retrosheet "
    "at 20 Sunset Rd., Newark, DE 19711."
)
SOURCES = {
    "csv": "https://www.retrosheet.org/downloads/negroleagues.zip",
    "box": "https://www.retrosheet.org/events/allebr.zip",
    "play_by_play": "https://www.retrosheet.org/events/allevr.zip",
}
CSV_TABLES = (
    "gameinfo.csv", "teamstats.csv", "batting.csv",
    "pitching.csv", "fielding.csv", "plays.csv",
)


def download_archives(root, scratch_dir):
    for kind, link in SOURCES.items():
        name = link.rsplit("/", 1)[1]
        local = root / name
        if not local.exists():
            local = Path(scratch_dir) / name
            urlretrieve(link, local)
        yield kind, local.read_bytes()


def extract(root):
    receipts = {
        "retrosheet_notice": RIGHTS,
        "game_id": GAME_ID,
        "control_id": CONTROL_ID,
        "archive_urls": SOURCES,
        "archive_sha256": {},
        "traditional_records": {},
        "target_rows": {},
        "control_summary": {},
    }
    with TemporaryDirectory() as scratch_dir:
        for kind, blob in download_archives(root, scratch_dir):
            receipts["archive_sha256"][kind] = sha256(blob).hexdigest()
            with ZipFile(BytesIO(blob)) as source:
                if kind == "csv":
                    for table in CSV_TABLES:
                        with source.open(table) as stream:
                            csv_stream = TextIOWrapper(stream, encoding="utf-8-sig", newline="")
                            rows = csv.DictReader(csv_stream)
                            target = []
                            control = []
                            for row in rows:
                                game = row["gid"]
                                if game == GAME_ID:
                                    target.append(row)
                                if game == CONTROL_ID and table in ("gameinfo.csv", "batting.csv"):
                                    if table == "gameinfo.csv" or row["id"] == "maysw101":
                                        control.append(row)
                            receipts["target_rows"][table] = target
                            if control:
                                receipts["control_summary"][table] = control
                else:
                    extension = "EBR" if kind == "box" else "EVR"
                    year_file = f"1948.{extension}"
                    rows = source.read(year_file).decode("latin1").splitlines()
                    ids = {line.split(",")[1] for line in rows if line.startswith("id,")}
                    receipts["traditional_records"][year_file] = {
                        "includes_target_game": GAME_ID in ids,
                        "includes_control_game": CONTROL_ID in ids,
                        "other_ids_on_target_date": sorted(key for key in ids if "19480811" in key),
                    }
    return receipts


def main():
    root = Path(__file__).resolve().parent
    result = extract(root)
    root.joinpath("retrosheet_game_receipt.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    record, = result["target_rows"]["gameinfo.csv"]
    print("Target", record["gid"], record["date"], record["gametype"],
          record["visteam"], record["vruns"], record["hometeam"], record["hruns"],
          "box", repr(record["box"]), "pbp", repr(record["pbp"]))
    print(result["traditional_records"])


if __name__ == "__main__":
    main()

