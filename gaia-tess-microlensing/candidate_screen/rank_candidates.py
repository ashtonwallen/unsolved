
"""Download Gaia light curves and investigate candidate peak overlap."""
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from io import StringIO
import json
import os
from pathlib import Path
from statistics import median
import sys
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "deps"))
import numpy as np
from scipy.optimize import least_squares

CURVES = ROOT / "curves"
CURVES.mkdir(exist_ok=True)
WINDOW = 120
MIN_SECTOR = int(os.environ.get("GAIA_TESS_MIN_SECTOR", 56))
MIN_PEAK = 0.10
CONTROL = "Gaia23bra"
GAIA_BASE = "https://gsaweb.ast.cam.ac.uk/alerts/alert/"

def utc(jd):
    return datetime.fromtimestamp((jd - 2440587.5) * 86400, timezone.utc).strftime("%Y-%m-%d %H:%M")

def get_curve(name):
    path = CURVES / name
    if not path.exists():
        url = f"{GAIA_BASE}{name}/lightcurve.csv/"
        for tries in [0, 1]:
            try:
                req = Request(url, headers={"User-Agent": "gaia-tess-archive-research/1"})
                with urlopen(req, timeout=14) as stream:
                    data = stream.read()
                if not data.startswith(name.encode()):
                    raise ValueError("unexpected catalog response")
                path.write_bytes(data)
                break
            except Exception as error:
                if tries:
                    return [], str(error)
    points = []
    for parts in csv.reader(StringIO(path.read_text(encoding="utf-8-sig"))):
        try:
            t, g = float(parts[1]), float(parts[2])
        except (IndexError, ValueError):
            continue
        if 0 < g < 30:
            points.append((t, g))
    return sorted(points), ""

def group_visits(points):
    buckets = []
    for t, g in points:
        if not buckets or t - buckets[-1][0][0] > 0.32:
            buckets.append([])
        buckets[-1].append((t, g))
    return [(median(x[0] for x in v), median(x[1] for x in v)) for v in buckets]

def pspl_fit(times, mags, base, sigma, seed):
    def model(params):
        t0, log_tE, log_u0, log_f = params
        u = np.sqrt(np.exp(2 * log_u0) + ((times - t0) / np.exp(log_tE)) ** 2)
        mag = (u * u + 2) / (u * np.sqrt(u * u + 4))
        return base - 2.5 * np.log10(1 + np.exp(log_f) * (mag - 1))
    limits = ([-100, np.log(0.5), np.log(0.002), np.log(0.005)],
              [100, np.log(350), np.log(3), 0])
    def run(t0, tE, u0, f):
        return least_squares(lambda p: (model(p) - mags) / sigma,
                             [t0, np.log(tE), np.log(u0), np.log(f)],
                             bounds=limits, loss="soft_l1", max_nfev=100)
    result = min((run(seed + offset, scale, u0, f)
                  for scale in (8, 30, 85)
                  for offset, u0, f in [(0, 0.35, 0.85), (-3, 0.7, 0.9), (3, 0.3, 0.45)]
                  if -100 < seed + offset < 100), key=lambda r: r.cost)
    residual = model(result.x) - mags
    return result.x[0], float(np.exp(result.x[1])), float(np.median(np.abs(residual))), float(result.cost)

def interval_distance(t, slices):
    return min(max(a - t, t - b, 0) for a, b in slices)

def annotate_peak(data):
    name = data["Name"]
    curve, error = get_curve(name)
    if error:
        return {"name": name, "error": error}
    points = group_visits(curve)
    epoch = data["trigger"]
    local = [(t, g) for t, g in points if abs(t - epoch) <= WINDOW]
    baseline = [(t, g) for t, g in points if abs(t - epoch) > WINDOW]
    if len(local) < 2 or len(baseline) < 5:
        return {"name": name, "error": f"insufficient event/baseline visits ({len(local)}, {len(baseline)})"}
    if not any(abs(t - epoch) <= 75 for t, _ in local):
        return {"name": name, "error": "no valid visits near trigger"}
    base = median(g for t, g in baseline)
    sigma = max(0.025, 1.4826 * median(abs(g - base) for t, g in baseline))
    peak, bright = min(((t, g) for t, g in local if abs(t - epoch) <= 75), key=lambda a: a[1])
    amplitude = base - bright
    if amplitude < MIN_PEAK:
        return {"name": name, "error": f"peak {amplitude:.2f} mag over baseline"}
    tcenter, tex, medianerr, cost = pspl_fit(np.array([t - epoch for t, g in local]), np.array([g for t, g in local]),
                                           base, sigma, peak - epoch)
    fit = float(epoch + tcenter)
    left = [t for t, g in local if t < peak and g > bright + max(0.07, sigma)]
    right = [t for t, g in local if t > peak and g > bright + max(0.07, sigma)]
    wing = [t for t, g in local if base - g >= min(amplitude * .25, .25)]

    hits = []
    for s in data["coverage"]:
        sec = s["sector"]
        if sec < MIN_SECTOR:
            continue
        ints = s["ffi"]
        obs_sep = interval_distance(peak, ints)
        mod_sep = interval_distance(fit, ints)
        total = sum(max(0, min(b, fit + 3) - max(a, fit - 3)) for a,b in ints)
        best_margin = min(s["x"] - 44, 2093 - s["x"], s["y"], 2049 - s["y"])
        hits.append({"sector":sec, "camera":s["camera"], "ccd":s["ccd"],
                     "observed_separation":obs_sep, "modeled_separation":mod_sep,
                     "coverage_near_fit":total, "edge_margin_px":best_margin,
                     "trigger_separation":interval_distance(epoch, ints)})
    best = min(hits, key=lambda x: (max(x["observed_separation"], x["modeled_separation"]),
                                    min(x["observed_separation"], x["modeled_separation"]),
                                    -x["edge_margin_px"]))
    nearest = min(min(z["observed_separation"], z["modeled_separation"]) for z in hits)
    notable_earlier = sum(g < base - max(amplitude * .40, 7*sigma, .15) for t,g in baseline)
    both = best["observed_separation"] <= .05 and best["modeled_separation"] <= .05
    exact = any(x["observed_separation"] <= .05 for x in hits)
    peak_good = any(x["modeled_separation"] <= .05 for x in hits)
    quality = ("confirmed_overlap" if both else "sampled_overlap" if exact else
               "model_qualified" if peak_good else "nearby" if nearest <= 3 else
               "wing_only" if any(any(a <= t <= b for a,b in s["ffi"]) for t in wing for s in data["coverage"] if s["sector"] >= MIN_SECTOR) else "off_peak")
    score = (6 * (both or (exact and peak_good)) + 3 * exact + 1.5 * min(amplitude,2) +
             min(max(0., 19.2 - bright), 4) * .6 +
             (1.2 if data["tier"]=="microlens" else 0.0) -
             min(4, notable_earlier) * .9 - min(1.5, max(0., (sigma-.05)*10)) -
             (1.5 if "be-type" in data["Comment"].lower() else 0) -
             min(3., nearest/3) - (0.8 if best["edge_margin_px"] < 12 else 0))
    return {"name": name, "ra":data["ra"], "dec":data["dec"], "tier":data["tier"],
            "known":data["known"], "comment":data["Comment"], "tns_id":data["TNSid"],
            "trigger_utc":utc(epoch), "peak_utc_approx":utc(peak), "peak_jd_tcb":peak,
            "modeled_peak_utc_approx":utc(fit), "modeled_peak_jd":fit,
            "peak_g":bright, "baseline_g":base, "brightening":amplitude,
            "baseline_sigma":sigma, "historical_outliers":notable_earlier,
            "n_visits":len(local), "fit_te_days":tex, "fit_median_abs_mag":medianerr,
            "fit_robust_cost":cost, "modeled_vs_sampled_days":abs(fit-peak),
            "peak_bracket_days":(min(right) - max(left) if left and right else None),
            "n_bright_visits":len(wing), "coverage_kind":quality,
            "best_coverage":best, "hits":hits, "score":score}

def main():
    coverage = json.loads((ROOT / "footprint.json").read_text(encoding="utf-8"))
    rows = [r for r in coverage if any(s["sector"] >= MIN_SECTOR for s in r["coverage"])]
    print("light curves to fetch", len(rows), flush=True)
    fit = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,res in enumerate(pool.map(annotate_peak, rows), 1):
            fit.append(res)
            if i % 20 == 0:
                print("completed", i, flush=True)
    fit.sort(key=lambda r:-r.get("score",-999))
    (ROOT / f"ranked_s{MIN_SECTOR}.json").write_text(json.dumps(fit,indent=2), encoding="utf-8")
    ok = [r for r in fit if "score" in r]
    print("usable",len(ok),"of",len(fit),flush=True)
    for r in ok:
        if r["name"] == CONTROL or r["score"] > 7:
            print(r["name"],r["known"],r["tier"],r["coverage_kind"],r["best_coverage"]["sector"],
                  r["peak_utc_approx"],r["modeled_peak_utc_approx"],round(r["peak_g"],2),round(r["brightening"],2),
                  round(r["baseline_sigma"],3),r["n_bright_visits"],round(r["score"],2),r["comment"],flush=True)

if __name__ == "__main__":
    main()

