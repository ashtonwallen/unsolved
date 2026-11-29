
from pathlib import Path
import json,re
from collect import commons,fetch,archive_image
root=Path(__file__).parent if "__file__" in globals() else Path.cwd()
root=root.resolve()
items=json.loads((root/"commons-catalog.json").read_text(encoding="utf-8"))
needed=[x for x in items if "backdrop" in x["title"].lower()
        and not (root/"image-cache"/(x["id"]+".jpg")).exists()]
if not needed:
    raise SystemExit()
data=commons(dict(action="query",pageids="|".join(x["id"] for x in needed),prop="revisions",
                  rvslots="main",rvprop="content",formatversion=2))
record=[]
for page in data.get("query",{}).get("pages",[]):
    revision=page.get("revisions",[{}])[0]
    body=revision.get("slots",{}).get("main",{}).get("content","")
    matches=re.findall(r"https?://(?:www\.|cdn\.|tile\.)?loc\.gov/(?:storage-services/)?service/pnp/ppmsca/\d+/(\d+)v\.jpg",body)
    if not matches:
        matches=re.findall(r"https?://hdl\.loc\.gov/loc\.pnp/ppmsca\.(\d+)",body)
    if matches:
        url=archive_image(int(matches[0]))
        out=root/"loc-supplement"/(str(page["pageid"])+".jpg")
        out.parent.mkdir(exist_ok=True)
        try:
            out.write_bytes(fetch(url))
            record.append([page["pageid"],page["title"],url])
        except Exception:
            print("Could not retrieve",page["pageid"],url)
    else:
        print("No LOC image in mirror record",page["pageid"],page["title"])
(root/"loc-supplement-sources.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
print("Saved",len(record),"missing backdrop-keyword plates directly from LOC")

