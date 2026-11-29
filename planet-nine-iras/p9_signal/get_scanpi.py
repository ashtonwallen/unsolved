from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
BASE = "https://irsa.ipac.caltech.edu"


def download(item):
    band, scan, path = item
    url = BASE + path.replace("/work/", "/workspace/", 1)
    target = HERE / f"scan{band}_{scan}.tbl"
    with urlopen(url, timeout=25) as response:
        data = response.read()
    target.write_bytes(data)
    print(scan, len(data), flush=True)


def main():
    band = sys.argv[1] if len(sys.argv) > 1 else "60"
    table = HERE / f"scanpi_{band}_summary.tbl"
    rows = re.findall(r'<a href="(/work/[^\"]+\.tbl)" target="Table">Table</a>\s+(\d+)',
                      table.read_text(encoding="utf-8-sig"))
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download, ((band, scan, path) for path, scan in rows if int(scan) < 999)))


if __name__ == "__main__":
    main()
