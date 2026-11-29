"""Save public Google Books newspaper scans and the reader's page identifiers."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
import csv
import json
import re
from urllib.parse import urlencode
from urllib.request import Request, urlopen


FOLDER = Path(__file__).resolve().parent
BOOKS = "https://books.google.com/books"
ISSUE = re.compile(r'content\?id=([\w-]+)&printsec=frontcover[^>]*alt="Aug (\d+), 1948"')


def fetch(url):
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=35) as response:
        return response.read()


def reader(issue, page):
    parameters = urlencode({"id": issue, "pg": page, "jscmd": "click3"})
    return json.loads(fetch(f"{BOOKS}?{parameters}"))["page"]


def download_issue(item):
    issue_date, issue = item
    entries = reader(issue, "PA1")
    images = {entry["pid"]: entry["src"] for entry in entries if "src" in entry}
    identifiers = list(dict.fromkeys(entry["pid"] for entry in entries))
    for page in identifiers:
        if page not in images:
            images.update({entry["pid"]: entry["src"] for entry in reader(issue, page) if "src" in entry})

    rows = []
    for page in identifiers:
        target = FOLDER / "spreads" / f"{issue_date}-{page}.png"
        for width in (2800, 2000, 1400):
            url = images[page] + f"&w={width}"
            if target.exists():
                break
            data = fetch(url)
            if data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
                target.write_bytes(data)
                break
        rows.append((issue_date, issue, page, target.name if target.exists() else "", url))
    print(f"{issue_date}: {sum(bool(row[3]) for row in rows)}/{len(rows)} spreads", flush=True)
    return rows


def main():
    catalogue = (FOLDER / "1945-catalogue.html").read_text(encoding="utf-8")
    issues = {date(1948, 8, int(day)): issue for issue, day in ISSUE.findall(catalogue) if 9 <= int(day) <= 23}
    (FOLDER / "spreads").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as runner:
        groups = list(runner.map(download_issue, sorted(issues.items())))
    with (FOLDER / "scan_sources.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("date", "google_books_id", "spread_id", "file", "public_image_url"))
        for group in groups:
            writer.writerows(group)


if __name__ == "__main__":
    main()
