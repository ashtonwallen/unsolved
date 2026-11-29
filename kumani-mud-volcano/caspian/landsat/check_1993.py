"""Check whether Landsat can narrow the retrospectively documented 1993 onset."""

from concurrent.futures import ThreadPoolExecutor
import json

from screen import BANDS, FOLDER, SITES, process, search, signed


def main():
    target = "kumani"
    window_dir = FOLDER / "windows"
    window_dir.mkdir(exist_ok=True)
    features = list(search(*SITES[target], "1993-01-01", "1993-07-01"))
    features.sort(key=lambda scene: scene["properties"]["datetime"])
    if features:
        signed(features[0]["assets"][BANDS[0]]["href"])
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(process, ((target, item, window_dir) for item in features)))
    destination = FOLDER / "metrics_kumani_1993.json"
    destination.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for item in results:
        print(json.dumps(item))


if __name__ == "__main__":
    main()
