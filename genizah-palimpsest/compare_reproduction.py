from pathlib import Path
import json

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


def features(detector, grayscale):
    points, descriptors = detector.detectAndCompute(grayscale, None)
    return np.array([point.pt for point in points]), descriptors


def main():
    print_file = ROOT / "analysis" / "exhibition-image-35.jpeg"
    print_gray = cv2.imread(str(print_file), cv2.IMREAD_GRAYSCALE)
    detector = cv2.SIFT_create()
    print_points, print_desc = features(detector, print_gray)
    matcher = cv2.BFMatcher()
    results = []
    for side in ("recto", "verso"):
        original = cv2.imread(str(ROOT / "source" / f"{side}.jpg"), cv2.IMREAD_GRAYSCALE)
        scan = cv2.resize(original, (603, 803), interpolation=cv2.INTER_AREA)
        scan_points, scan_desc = features(detector, scan)
        knn = matcher.knnMatch(print_desc, scan_desc, k=2)
        good = [first for first, second in knn if first.distance < 0.74 * second.distance]
        entry = {"archive_side": side, "distinctive_feature_matches": len(good)}
        if len(good) >= 4:
            starts = np.array([scan_points[match.trainIdx] for match in good])
            ends = np.array([print_points[match.queryIdx] for match in good])
            fit, mask = cv2.estimateAffine2D(starts, ends, ransacReprojThreshold=1.5)
            if fit is not None:
                align = cv2.warpAffine(scan, fit, (603, 803))
                active = (align > 30) & (print_gray > 30) & (align < 210) & (print_gray < 210)
                entry["geometric_inliers"] = int(mask.sum())
                entry["overlapping_ink_and_paper_pixels"] = int(active.sum())
                if np.any(active):
                    entry["luminance_correlation"] = float(np.corrcoef(align[active], print_gray[active])[0,1])
                entry["affine_matrix"] = fit.tolist()
        results.append(entry)
    output = ROOT / "analysis" / "exhibition-match.json"
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
