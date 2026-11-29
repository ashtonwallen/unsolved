"""Package the completed Luna 13 searches with their reproducibility inputs."""

import csv
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


HERE=Path(__file__).resolve().parent
RESULTS=HERE/"results"


def main():
    scripts=["prepare_scene.py","orbital_tiles.py","crater_scan.py","terrain_match.py",
             "regional_scan.py","context_check.py","shadow_check.py","regional_followup.py",
             "sensitivity_check.py"]
    names=["sensitivity.json","model-shallow-summary.json","model-shallow-ranked.csv",
           "model-shallow-montage.png"]
    labels=("regional","atlas-north")
    suffixes=("summary.json","ranked.csv","context-summary.json","context.csv",
              "context-montage.png","shadow-summary.json","shadow.csv","shadow-montage.png")
    for label in labels:
        names.extend(f"{label}-{suffix}" for suffix in suffixes)
    counts={}
    for label in labels:
        s=json.loads((RESULTS/f"{label}-summary.json").read_text())
        c=json.loads((RESULTS/f"{label}-context-summary.json").read_text())
        z=json.loads((RESULTS/f"{label}-shadow-summary.json").read_text())
        with (RESULTS/f"{label}-ranked.csv").open(newline="") as handle:
            assert sum(1 for row in csv.DictReader(handle))==s["detections_before_geographic_deduplication"]
        with (RESULTS/f"{label}-shadow.csv").open(newline="") as handle:
            assert sum(1 for row in csv.DictReader(handle))==z["paired_shadow_measurements"]
        counts[label]={"area_km2":round(s["comparison_area_km2"],3),
                       "terrain_flags":s["detections_before_geographic_deduplication"],
                       "complete_neighborhoods":c["complete_neighborhoods"],
                       "shadow_checks":z["paired_shadow_measurements"],
                       "strong_paired_shadows":z["over_2_z"]}
    target=HERE.parent/"outputs"/"luna13-search.zip"
    with ZipFile(target,mode="w",compression=ZIP_DEFLATED,compresslevel=6) as archive:
        archive.write(HERE/"SEARCH-README.md","README.md")
        archive.writestr("results/completed-search-summary.json", json.dumps(counts,indent=2))
        for n in [*scripts,"qm-survey.json","qm-wide.json"]:
            archive.write(HERE/n,n)
        for n in names:
            archive.write(RESULTS/n,f"results/{n}")
    with ZipFile(target) as archive:
        assert len(archive.namelist())==len(names)+len(scripts)+4
        assert archive.testzip() is None
    print(json.dumps(counts,indent=2))
    print(target,target.stat().st_size)


if __name__=="__main__":
    main()
