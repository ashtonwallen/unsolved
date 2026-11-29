import re, collections, csv
import pymupdf
date_re = re.compile(r"^([0-9]{1,2}\s+)?(?:January|February|March|April|May|June|July|August|September|October|November|December)\b", re.I)
year_re = re.compile(r"^(\d{4})(?:~|\?|\s*-\s*\d{4})?$")
months = "January February March April May June July August September October November December".split()
region_re = re.compile(r"\b(?:USA, (?:MA|ME|NH)(?:,|$)|Gulf of Maine|Massachusetts Bay|Cape Ann|Stellwagen|Jeffre.s Ledge|Cape Cod Bay)", re.I)
rig_re = re.compile(r"schooner", re.I)
records = []
year = 0
date = ""
with pymupdf.open("casualty-index.pdf") as doc:
    for page in doc:
        lines = [line.strip() for line in page.get_text().splitlines() if line.strip()][3:]
        for line in lines:
            if match := year_re.fullmatch(line):
                year, date = int(match[1]), ""
                continue
            if date_re.fullmatch(line):
                date = line
                continue
            fields = [part.strip() for part in line.split(",", 4)]
            if len(fields) != 5 or not 1840 <= year <= 1930:
                continue
            name, number, rig, tons, locality = fields
            if not rig_re.search(rig) or re.search(r"barge|steam|gas", rig, re.I):
                continue
            number_tons = float(tons) if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", tons) else None
            regional = bool(region_re.search(locality))
            offshore_or_unspecified = bool(re.search(r"^(?:at sea|atlantic|north atlantic|---)$", locality, re.I))
            records.append((year,date,page.number+1,name,number,rig,number_tons,locality,regional,offshore_or_unspecified))
print('All schooner rows',len(records))
wide = [row for row in records if (row[8] or row[9]) and (row[6] is None or 60 <= row[6] <= 320)]
print('Wide records',len(wide),'regional',sum(row[8] for row in wide))
near = [row for row in wide if row[8] and re.search(r"cape ann|cape cod|stellwagen|gloucester|massachusetts bay|boston|thatcher|highland light|race point|offshore|george.s",row[7],re.I)]
print('Nearby named places',len(near))
for row in near: print(*row[:8],sep=" | ")
with open("casualty-screen.csv","w",newline="",encoding="utf-8") as out:
    w = csv.writer(out)
    w.writerow(("year","day_month","pdf_page","name","official_number","rig","tons_as_indexed","locality","region_pattern","unspecified_at_sea"))
    w.writerows(wide)

