import json
from pathlib import Path

import cv2
import numpy as np


root = Path(__file__).resolve().parents[1]
catalogue = root / "catalogue"
query = cv2.imread(str(catalogue / "eye-preview-maxresdefault.jpg"), 0)[:, 160:1120]
query = cv2.resize(query, (640, 480), interpolation=cv2.INTER_AREA)
selection = np.full(query.shape, 255, np.uint8)
selection[:65, 460:] = 0
selection[435:, :160] = 0
selection[:, :12] = 0
selection[:, -12:] = 0

sift = cv2.SIFT_create(contrastThreshold=0.012)
matcher = cv2.BFMatcher()
query_points, query_desc = sift.detectAndCompute(query, selection)
scores = []
paths = list((root / "chikli" / "reference-frames").glob("ws_*.jpg"))
paths.extend((root / "alternates" / "seconds_480_640").glob("[0-9]*.jpg"))


def high_pass(frame):
    frame = cv2.GaussianBlur(frame.astype(np.float32), (0, 0), 2)
    return frame - cv2.GaussianBlur(frame, (0, 0), 14)


def timestamp(path):
    if path.stem.startswith("ws_"):
        return 507 + int(path.stem[3:]) / 4
    return float(path.stem)


focus = np.s_[170:390, 140:530]
query_detail = high_pass(query)[focus]

for path in paths:
    reference = cv2.imread(str(path), 0)
    ref_height, ref_width = reference.shape
    zoom = 640 / ref_width
    reference = cv2.resize(reference, None, fx=zoom, fy=zoom)
    reference_points, reference_desc = sift.detectAndCompute(reference, None)
    matches = [best for best, next_best in matcher.knnMatch(query_desc, reference_desc, k=2)
               if best.distance < 0.82 * next_best.distance]
    if len(matches) < 4:
        continue
    query_coordinates = np.float32([query_points[m.queryIdx].pt for m in matches])
    ref_coordinates = np.float32([reference_points[m.trainIdx].pt for m in matches])
    fit, inliers = cv2.estimateAffinePartial2D(query_coordinates, ref_coordinates,
                                            method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if fit is None or inliers.sum() < 20:
        continue
    aligned = cv2.warpAffine(reference, fit, (640, 480), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    valid = cv2.warpAffine(np.full(reference.shape, 255, np.uint8), fit, (640, 480),
                           flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)[focus] > 0
    if valid.mean() < 0.95:
        continue
    aligned_detail = high_pass(aligned)[focus]
    similarity = np.corrcoef(query_detail[valid], aligned_detail[valid])[0, 1]
    scores.append((int(inliers.sum()), len(matches), float(similarity), path, fit))


def summarize(item):
    score, total, similarity, path, fit = item
    return {
        "reference_seconds": timestamp(path),
        "reference_still": path.relative_to(root).as_posix(),
        "geometric_inliers": score,
        "keypoint_candidates": total,
        "subject_detail_correlation": round(similarity, 5),
        "thumbnail_to_reference_transform": fit.tolist(),
    }


by_keypoints = sorted(scores, key=lambda item: item[0], reverse=True)
by_subject = sorted(scores, key=lambda item: item[2], reverse=True)
summary = {
    "thumbnail_url": "https://i.ytimg.com/vi/--Lk5sw8QJc/maxresdefault.jpg",
    "reference_url": "https://archive.org/details/white-shadows-in-the-south-seas_1928",
    "frames_searched": len(paths),
    "best_by_geometric_inliers": [summarize(item) for item in by_keypoints[:10]],
    "best_by_subject_detail": [summarize(item) for item in by_subject[:10]],
}
(catalogue / "thumbnail_match.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps({key: value[:5] for key, value in summary.items() if isinstance(value, list)}, indent=2))
