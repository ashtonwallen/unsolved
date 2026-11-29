
"""Rank archive portraits by geometric agreement with hand-masked backdrop details."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).parent
MASKS = {
    "boy": [
        [(612,196),(670,237),(687,254),(661,294),(652,329),(630,366),(607,360)],
        [(780,92),(881,94),(915,142),(916,381),(859,422),(837,470),(805,465),
         (812,423),(837,402),(835,361),(813,268),(786,236),(781,195)],
    ],
    "zouave": [
        [(187,294),(229,299),(300,361),(305,430),(273,496),(265,582),(276,610),
         (254,673),(205,722),(184,697)],
        [(475,260),(545,248),(548,187),(595,185),(641,201),(680,229),(682,617),
         (690,742),(660,809),(591,815),(565,776),(535,758),(522,723),(536,631),
         (538,555),(537,472),(507,361),(477,351)],
    ],
    "cyrus": [
        [(199,533),(257,548),(257,615),(282,662),(270,684),(245,666),(215,627)],
        [(545,195),(585,193),(642,228),(681,275),(716,354),(719,461),(722,490),
         (706,628),(677,706),(640,751),(601,779),(583,756),(575,682),(609,634),
         (640,581),(640,519),(625,462),(605,398),(552,365),(507,322),(510,275),(541,267)],
    ],
}

def gray_image(path):
    src = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
    if src is None:
        return None
    return src

def features(src, mask=None, limit=1500):
    normalized = cv.createCLAHE(clipLimit=2.8, tileGridSize=(8,8)).apply(src)
    points, desc = cv.SIFT_create(nfeatures=limit, contrastThreshold=.012).detectAndCompute(
        normalized, mask
    )
    return np.float32([point.pt for point in points]).reshape(-1,2), desc

def anchor_features():
    anchors = {}
    for name, polys in MASKS.items():
        gray = gray_image(ROOT / "sources" / f"{name}.jpg")
        mask = np.zeros(gray.shape, np.uint8)
        for poly in polys:
            cv.fillPoly(mask, [np.asarray(poly, np.int32)], 255)
        anchors[name] = features(gray, mask)
        anchors[name + "-mirror"] = features(cv.flip(gray, 1), cv.flip(mask, 1))
    return anchors

def matches(query, target, matcher, ratio):
    qpts, qdesc = query
    tpts, _ = target
    links = matcher.knnMatch(qdesc, k=2)
    accepted = {}
    for first, second in links:
        if first.distance < ratio * second.distance:
            prior = accepted.get(first.trainIdx)
            if prior is None or first.distance < prior.distance:
                accepted[first.trainIdx] = first
    if len(accepted) < 3:
        return None
    source = np.float32([qpts[m.queryIdx] for m in accepted.values()])
    destination = np.float32([tpts[m.trainIdx] for m in accepted.values()])
    mapping, inliers = cv.estimateAffinePartial2D(
        source, destination, method=cv.RANSAC, ransacReprojThreshold=3.5,
        maxIters=1500, confidence=.995
    )
    if mapping is None or inliers is None:
        return None
    good = inliers.ravel().astype(bool)
    scale = float(np.linalg.norm(mapping[:,0]))
    if np.count_nonzero(good) < 3 or not .13 < scale < 2.7:
        return None
    if np.linalg.norm(np.ptp(source[good], axis=0)) < 24:
        return None
    residual = cv.transform(source[good][None], mapping)[0] - destination[good]
    return {
        "inliers": int(np.count_nonzero(good)),
        "candidate_links": len(accepted),
        "source_span": float(np.linalg.norm(np.ptp(source[good], axis=0))),
        "rms": float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))),
        "map": mapping.tolist(),
        "query_points": source[good].tolist(),
        "target_points": destination[good].tolist(),
    }

def rank_file(path, anchors, ratio):
    src = gray_image(path)
    if src is None:
        return None
    factor = min(1, 880 / max(src.shape))
    if factor < 1:
        src = cv.resize(src, None, fx=factor, fy=factor, interpolation=cv.INTER_AREA)
    target = features(src)
    if target[1] is None or len(target[1]) < 2:
        return None
    matcher = cv.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=60))
    matcher.add([target[1]])
    matcher.train()
    scores = {
        key: match
        for key, template in anchors.items()
        if (match := matches(template, target, matcher, ratio)) is not None
    }
    if scores:
        return {"image": str(path.relative_to(ROOT)), "factor": factor, "scores": scores}
    return None

def best(item):
    return max((value["inliers"], value["source_span"]) for value in item["scores"].values())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--ratio", type=float, default=.82)
    parser.add_argument("--cache", default="image-cache")
    parser.add_argument("--out", default="ranked.json")
    args = parser.parse_args()
    cv.setNumThreads(2)
    cv.setRNGSeed(5231)
    anchors = anchor_features()
    print({name: len(value[0]) for name, value in anchors.items()}, flush=True)
    folder = ROOT / ("sources" if args.controls else args.cache)
    files = sorted(folder.glob("*.jpg"))
    ranked = []
    for i, path in enumerate(files, 1):
        if result := rank_file(path, anchors, args.ratio):
            ranked.append(result)
        if i % 100 == 0:
            print(f"Processed {i}/{len(files)}", flush=True)
    ranked.sort(key=best, reverse=True)
    out = ROOT / ("controls.json" if args.controls else args.out)
    out.write_text(json.dumps({"processed": len(files), "ratio": args.ratio, "ranked": ranked}, indent=2))
    for row in ranked[:25]:
        print(row["image"], {key: (s["inliers"], round(s["source_span"])) for key, s in row["scores"].items()})

if __name__ == "__main__":
    main()

