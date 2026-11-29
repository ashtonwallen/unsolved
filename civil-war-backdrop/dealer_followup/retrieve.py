
"""Retrieve the dealer's public archived image-category pages and selected scans."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).parent
PARENT = ROOT.parent / "followup"
ARCHIVE = "https://web.archive.org/web/"
CLIENT = "CivilWarBackdropResearch/1.0 (archival catalog research)"

def reference_rows(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [(row[0], row[1]) for row in rows[1:] if len(row) > 1]

def fetch(pair):
    stamp,url=pair
    replay = f"{ARCHIVE}{stamp}id_/{url}"
    try:
        transfer = subprocess.run(
            ["curl.exe", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
             "--max-time", "14", "-A", CLIENT, "-w",
             "\n__REPLAY_META__%{content_type}\t%{url_effective}", replay],
            capture_output=True,
        )
        if transfer.returncode:
            raise RuntimeError(transfer.stderr.decode(errors="replace").strip())
        data, marker, metadata = transfer.stdout.rpartition(b"\n__REPLAY_META__")
        if not marker:
            raise RuntimeError("Archive replay metadata is absent")
        kind, actual = metadata.decode().split("\t", 1)
        is_page = url.lower().endswith((".html",".htm"))
        folder = ROOT / ("pages" if is_page else "assets")
        folder.mkdir(exist_ok=True)
        file = folder / (stamp+"-"+url.rsplit("/",1)[-1])
        if ("text/html" in kind if is_page else "image/" in kind):
            file.write_bytes(data)
        else:
            raise ValueError(f"Unexpected media type {kind}")
        return {"capture":stamp,"original":url,"replay":replay,"resolved":actual,
                "kind":kind,"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest(),
                "file":file.relative_to(ROOT).as_posix()}
    except Exception as exc:
        return {"capture":stamp,"original":url,"replay":replay,
                "error": f"{type(exc).__name__}: {exc}"}

def main():
    category = reference_rows(ROOT/"category-cdx.json")
    image_rows = reference_rows(PARENT/"dealer-photo-assets.json")
    page_rows = reference_rows(PARENT/"dealer-near-sale.json")
    assets = [(t,u) for t,u in image_rows if "/images/" in u.lower()
              and u.lower().endswith((".jpg",".jpeg",".png",".gif"))]
    pages = [(t,u) for t,u in page_rows if "/images/" in u.lower() and u.lower().endswith(".html")]
    extras = [(t,u) for f in ("js325-images-cdx.json","js359-images-cdx.json")
              for t,u in reference_rows(ROOT/f)]
    for t,u in reference_rows(PARENT/"dealer-photo-pages.json"):
        if any(stem in u.lower() for stem in ("tintype", "ambro")):
            pages.append((t,u))
    full_assets = reference_rows(ROOT/"all-images-cdx.json")
    targets = list(dict.fromkeys(category+extras+assets+full_assets+pages))
    print("Archive records to retrieve:",len(targets),flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(fetch,targets))
    (ROOT/"replay-manifest.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("Available images:",sum("kind" in x and x["kind"].startswith("image/") for x in result))
    print("Available pages:",sum("kind" in x and x["kind"].startswith("text/html") for x in result))
    print("Retrieval failures:",sum("error" in x for x in result))

if __name__ == "__main__":
    main()

