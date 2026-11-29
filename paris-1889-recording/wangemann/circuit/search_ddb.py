"""Save OCR and identify period mentions of the Tacianu singers in German newspapers."""

import argparse
import json
import re
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


SEARCH = "https://api.deutsche-digitale-bibliothek.de/search/index/newspaper-issues/select"
FIELDS = "id,paper_title,pagename,pagenumber,publication_date,place_of_distribution,preview_reference,thumbnail,plainpagefulltext"
NAME = re.compile(r"(?:sta|ta)\s*-?\s*[cekt]\s*-?\s*[ilj]?\s*-?\s*a\s*n[uoa]?", re.I)


def search(query, after, before):
    params = [
        ("q", f"pagefulltext:({query})"),
        ("fq", "type:page"),
        ("fq", f"publication_date:[{after}T00:00:00Z TO {before}T23:59:59Z]"),
        ("rows", 100),
        ("fl", FIELDS),
    ]
    docs = []
    while True:
        with urlopen(f"{SEARCH}?{urlencode(params + [('start', len(docs))])}", timeout=23) as response:
            data = json.load(response)["response"]
        docs.extend(data["docs"])
        if len(docs) >= data["numFound"] or not data["docs"]:
            return {"numFound": data["numFound"], "docs": docs}


def snippets(doc):
    text = doc.get("plainpagefulltext", "")
    if not isinstance(text, str):
        text = " ".join(text)
    text = re.sub(r"\s+", " ", text)
    for match in NAME.finditer(text):
        yield text[max(match.start() - 160, 0) : match.end() + 250]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("query")
    parser.add_argument("after")
    parser.add_argument("before")
    args = parser.parse_args()
    result = search(args.query, args.after, args.before)
    stem = Path(__file__).with_name(args.label)
    stem.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"{result['numFound']} matching newspaper pages"]
    for doc in sorted(result["docs"], key=lambda item: item["publication_date"]):
        for excerpt in snippets(doc):
            lines.append(f"{doc['publication_date'][:10]} | {doc['paper_title']} | p.{doc['pagenumber']} | {doc['id']} | {excerpt}")
    stem.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(lines[0], flush=True)


if __name__ == "__main__":
    main()
