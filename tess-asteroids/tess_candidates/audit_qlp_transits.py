"""Compare original QLP light-curve channels around the reported event epochs."""

import json
from pathlib import Path

import numpy as np
import requests
from astropy.io import fits


TARGETS = {"3724.01", "5870.01", "5893.01", "2472.01"}
CHANNELS = ("SAP_FLUX", "KSPSAP_FLUX_SML", "KSPSAP_FLUX", "KSPSAP_FLUX_LAG", "SAP_BKG", "SAP_X", "SAP_Y")


def median(value):
    return float(np.median(value)) if len(value) else None


def stats(time, values, good, duration):
    within = (np.abs(time) <= 0.45 * duration) & np.isfinite(values) & good
    flank = (np.abs(time) >= 0.65 * duration) & (np.abs(time) < 1.55 * duration) & np.isfinite(values) & good
    if np.count_nonzero(within) < 3 or np.count_nonzero(flank) < 3:
        return {"in_n": int(within.sum()), "flank_n": int(flank.sum())}
    keep = flank.copy()
    for _ in range(4):
        slope, baseline = np.polyfit(time[keep], values[keep], deg=1)
        residual = values - slope * time - baseline
        mad = 1.4826 * np.median(np.abs(residual[keep] - np.median(residual[keep])))
        if mad <= 0:
            break
        refined = flank & (np.abs(residual - np.median(residual[keep])) < 4.0 * mad)
        if np.count_nonzero(refined) >= 3:
            keep = refined
    return {
        "in_n": int(within.sum()), "flank_n": int(keep.sum()),
        "baseline_at_midpoint": float(baseline),
        "in_median_difference": median(residual[within]),
        "in_mean_difference": float(np.mean(residual[within])),
        "flank_robust_scatter": float(mad),
        "flank_slope_per_hour": float(slope),
    }


def main():
    output = Path(__file__).resolve().parent
    archive = json.loads((output / "candidates_verified.json").read_text(encoding="utf-8"))
    cache = output / "qlp"
    cache.mkdir(exist_ok=True)
    results = []
    for row in archive:
        if row["toi"] not in TARGETS:
            continue
        filename = cache / f"{row['toi']}_s{row['sector']:04d}_qlp.fits"
        if not filename.exists():
            response = requests.get(row["qlp_lc_url"], timeout=(10, 60))
            response.raise_for_status()
            filename.write_bytes(response.content)
        with fits.open(filename) as hdul:
            data = hdul[1].data
            time = (np.asarray(data["TIME"], dtype=float) - row["btjd"]) * 24
            good = data["QUALITY"] == 0
            duration = row["event_duration_hours"]
            result = {
                "toi": row["toi"], "btjd": row["btjd"], "sector": row["sector"],
                "input": filename.name, "event_depth_catalog_ppm": row["event_depth_ppm"],
                "duration_hours": duration, "calibration": hdul[0].header.get("CALIB"),
                "channels": {},
            }
            for channel in CHANNELS:
                values = np.asarray(data[channel], dtype=float)
                measured = stats(time, values, good, duration)
                if "in_median_difference" in measured and "FLUX" in channel:
                    baseline = measured["baseline_at_midpoint"]
                    measured["median_depth_ppm"] = -1e6 * measured["in_median_difference"] / baseline
                    measured["mean_depth_ppm"] = -1e6 * measured["in_mean_difference"] / baseline
                    measured["flank_scatter_ppm"] = 1e6 * measured["flank_robust_scatter"] / baseline
                result["channels"][channel] = measured
            results.append(result)
    (output / "qlp_event_audit.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for result in results:
        print(result["toi"], result["channels"])


if __name__ == "__main__":
    main()
