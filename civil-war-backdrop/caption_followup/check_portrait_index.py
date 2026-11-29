
"""Extract issue 20-04 rows and JSTOR links from the publisher's public index."""
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

OUTPUT = Path(__file__).parent
BASE = "https://docs.google.com/spreadsheets/d/1rOzMzEc2A6nCJc_4ATWOhpkkQE-gsAnjHHMRJTQrLX8"
SHEET_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
OFFICE_RELS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
ISSUE = "20-04"

def download(url):
    with urllib.request.urlopen(url, timeout=25) as response:
        return response.read()

def csv_issue(tab):
    params = urllib.parse.urlencode({"tqx": "out:csv", "sheet": tab})
    contents = download(BASE + "/gviz/tq?" + params)
    reader = csv.DictReader(io.StringIO(contents.decode("utf-8-sig")))
    rows = [{key: value for key, value in row.items() if key} for row in reader]
    matched = [row for row in rows if row["Vol.-No."] == ISSUE]
    return {
        "tab": tab,
        "total": len(rows),
        "p32_matches": sum(row["Page"] == "32" for row in matched),
        "issue_rows": matched,
    }

def workbook_issue_links():
    content = download(BASE + "/export?format=xlsx")
    links = {}
    with zipfile.ZipFile(io.BytesIO(content)) as workbook:
        raw_strings = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
        shared_strings = ["".join(item.itertext()) for item in raw_strings]
        for sheet_number, tab in enumerate(("USA", "CSA", "Non-Military"), 2):
            sheet = ET.fromstring(workbook.read(f"xl/worksheets/sheet{sheet_number}.xml"))
            rels = ET.fromstring(
                workbook.read(f"xl/worksheets/_rels/sheet{sheet_number}.xml.rels")
            )
            targets = {link.get("Id"): link.get("Target") for link in rels}
            refs = {
                item.get("ref"): targets.get(item.get(OFFICE_RELS + "id"))
                for item in sheet.iter(SHEET_NS + "hyperlink")
            }
            issue_column, link_column = ("I", "K") if sheet_number < 4 else ("G", "I")
            associated = set()
            for row in sheet.iter(SHEET_NS + "row"):
                number = row.get("r")
                issue_cell = row.find(f"{SHEET_NS}c[@r='{issue_column}{number}']")
                if issue_cell is None or issue_cell.get("t") != "s":
                    continue
                value = issue_cell.findtext(SHEET_NS + "v")
                if value is not None and shared_strings[int(value)] == ISSUE:
                    url = refs.get(link_column + number)
                    if url:
                        associated.add(url)
            links[tab] = sorted(associated)
    return links

def main():
    tabs = ("USA", "CSA", "Non-Military")
    with ThreadPoolExecutor(max_workers=4) as pool:
        link_task = pool.submit(workbook_issue_links)
        data = list(pool.map(csv_issue, tabs))
        links = link_task.result()
    result = {
        "publisher_index": BASE + "/edit?usp=sharing",
        "issue": ISSUE, "publisher_tabs": data, "issue_links": links,
    }
    (OUTPUT/"index-check.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    for item in data:
        print(item["tab"], item["total"], len(item["issue_rows"]), item["p32_matches"])
    print(links)

if __name__ == "__main__":
    main()

