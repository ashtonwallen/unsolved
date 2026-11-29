"""Screen a public Library of Congress issue using its JSON and ALTO services."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET


FOLDER = Path(__file__).resolve().parent / "adw-1948-08-13"
ISSUE = "https://www.loc.gov/resource/sn82015425/1948-08-13/ed-1/"
TERMS = re.compile(r"baron|buckeye|alberta|tuscaloosa|greason|clarke|mays|brewer", re.I)


def fetch(url):
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=25) as response:
        return response.read()


def read_page(number):
    metadata = FOLDER / f"page-{number}.json"
    if not metadata.exists():
        metadata.write_bytes(fetch(f"{ISSUE}?fo=json&sp={number}"))
    page = json.loads(metadata.read_bytes())
    alto = FOLDER / f"page-{number}.xml"
    if not alto.exists():
        alto.write_bytes(fetch(page["fulltext_service"]))
    root = ET.fromstring(alto.read_bytes())
    lines = [" ".join(word.attrib["CONTENT"] for word in line.findall("{*}String")) for line in root.iterfind(".//{*}TextLine")]
    (FOLDER / f"page-{number}.txt").write_text("\n".join(lines), encoding="utf-8")
    matches = [line for line in lines if TERMS.search(line)]
    print(f"p. {number}: {len(lines)} lines, {len(matches)} hits: {matches[:18]}", flush=True)


def main():
    FOLDER.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        tasks = {executor.submit(read_page, number): number for number in range(1, 9)}
        for task, number in tasks.items():
            try:
                task.result()
            except (OSError, ET.ParseError, KeyError) as error:
                print(f"p. {number}: {error}", flush=True)


if __name__ == "__main__":
    main()
