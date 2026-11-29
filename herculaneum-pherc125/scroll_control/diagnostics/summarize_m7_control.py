"""Pool known-pixel RMS by injected error and retain per-tile comparisons."""
import csv
import json
from math import sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent
METRICS = [
    ("initial", "initial"),
    ("corrected", "m7"),
    ("corrected_relative_to_unshifted_m7", "m7_relative"),
    ("median_clipped", "m7_median_clipped"),
    ("median_clipped_relative_to_its_own_null", "m7_median_clipped_relative"),
]


def rms(items):
    return sqrt(sum(n * x**2 for n, x in items) / sum(n for n, x in items))


def main():
    data = json.loads((HERE / "m7_median_clipped_control.json").read_text())
    rows = data["results"]
    assert len(rows) == 4
    cases = rows[0]["cases"]
    counts = {out: 0 for _, out in METRICS[1:]}
    summary = []
    for case in cases:
        values = {}
        for key, out in METRICS:
            values[out] = rms([
                (row["verified_pixels"], row["cases"][case][key]["rms_voxels"]) for row in rows
            ])
            if key != "initial":
                counts[out] += sum(
                    row["cases"][case][key]["rms_voxels"] < row["cases"][case]["initial"]["rms_voxels"]
                    for row in rows
                )
        summary.append({"injected_case": case, **values})
    report = {
        "pixels": sum(row["verified_pixels"] for row in rows),
        "tiles": len(rows),
        "ct_exact_fraction_range": [min(row["ct_agreement"]["exact_fraction"] for row in rows),
                                    max(row["ct_agreement"]["exact_fraction"] for row in rows)],
        "null_m7_rms": rms([(row["verified_pixels"], row["null_displacement"]["rms_voxels"]) for row in rows]),
        "null_median_clipped_rms": rms([
            (row["verified_pixels"], row["null_median_clipped"]["rms_voxels"]) for row in rows
        ]),
        "cases_improved_out_of_28": counts,
        "cases": summary,
    }
    print(json.dumps(report, indent=2))
    (HERE / "m7_donor_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    with (HERE / "m7_donor_pooled.csv").open("w", newline="") as destination:
        table = csv.DictWriter(destination, fieldnames=list(summary[0]))
        table.writeheader()
        table.writerows(summary)


if __name__ == "__main__":
    main()
