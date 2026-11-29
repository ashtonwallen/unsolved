
import collections
from hashlib import file_digest
import json
from pathlib import Path
import re
import shutil
import tempfile
from urllib.request import Request, urlopen

import pyarrow.parquet as pq

URL = ("https://huggingface.co/datasets/biglam/AmericanStories-parquet/"
       "resolve/main/1948/train-00000-of-00001.parquet")
EXPECTED_SHA256 = "1424a0ae56b6195cb86963b016c6348b1e74e1297f2e9883d9852f0d69ced323"
TEAM_BIR = re.compile(r"(?:black|blac[kh]|colou?red)\s+[b8][aao]r[o0]ns?|birm[i1]ngh(?:a|o)m")
TEAM_CLE = re.compile(r"bu[cce]{0,2}[kcf][eac]{0,2}[yiv][eec]{0,2}s?|cleveland")
VENUE = re.compile(r"alber[tl]a\s+park|tusca[il1]o[o0]s[aoc]")
PLAYER = re.compile(r"willie\s+ma[yv]s|c[hb]et\s+brewer|webbo\s+clark|bill\s+greason|wili?ie\s+mays")
SPORT = re.compile(r"\bbas[eec]b[aao]ll|base\s+ball|pitch|inning|baron|buckeye")
DAY_MIN, DAY_MAX = "1948-08-08", "1948-08-29"

def main():
    cache = Path(tempfile.gettempdir()) / "codex_american_stories_1948.parquet"
    if not cache.exists() or cache.stat().st_size != 290048069:
        request = Request(URL + "?download=1", headers={"User-Agent":"Mozilla/5.0"})
        pending = cache.with_suffix(".part")
        with urlopen(request, timeout=60) as stream, pending.open("wb") as out:
            shutil.copyfileobj(stream, out, length=1024*1024)
        pending.replace(cache)
    with cache.open('rb') as source:
        observed_sha256 = file_digest(source, 'sha256').hexdigest()
    if observed_sha256 != EXPECTED_SHA256:
        raise ValueError('The cached Parquet does not match the archived 1948 snapshot.')
    table = pq.ParquetFile(cache)
    print("Parquet total rows", table.metadata.num_rows, "row groups", table.metadata.num_row_groups, flush=True)
    record = {
        "source": URL, "verified_sha256": observed_sha256,
        "corpus_article_count": table.metadata.num_rows, "dates": [DAY_MIN, DAY_MAX],
        "query_patterns": {
            "Birmingham": TEAM_BIR.pattern, "Cleveland": TEAM_CLE.pattern,
            "venue": VENUE.pattern, "player": PLAYER.pattern, "sport": SPORT.pattern,
        },
    }
    hit = []
    titles = collections.Counter()
    exact = collections.Counter()
    for batch in table.iter_batches(batch_size=25_000):
        for row in batch.to_pylist():
            if not DAY_MIN <= row["date"] <= DAY_MAX:
                continue
            titles[row["newspaper_name"]] += 1
            text = " ".join((row["headline"] + " " + row["article"]).lower().split())
            if (TEAM_BIR.search(text) and TEAM_CLE.search(text) and SPORT.search(text)
                or PLAYER.search(text)
                or VENUE.search(text) and SPORT.search(text)):
                row["word_count"] = len(text.split())
                row["article"] = row["article"][:3500]
                hit.append(row)
                names = [name for name, rx in
                         [("both_teams", TEAM_CLE), ("player", PLAYER), ("venue", VENUE)] if rx.search(text)]
                exact.update(names)
    record["issue_window_article_count"] = sum(titles.values())
    record["issue_window_title_count"] = len(titles)
    record["issue_window_newspaper_counts"] = dict(titles.most_common())
    record["match_type_counts"] = dict(exact)
    record["matches"] = sorted(hit, key=lambda x: (x["date"],x["newspaper_name"]))
    Path("american_stories_1948_scan.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Filtered articles", sum(titles.values()), "titles", len(titles),
          "matches", len(hit), exact, flush=True)

if __name__=="__main__":
    main()

