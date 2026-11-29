"""Extract timestamped research frames from the Archive.org reference print."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image, ImageDraw, ImageOps


SOURCE = (
    "https://dn720701.ca.archive.org/0/items/white-shadows-in-the-south-seas_1928/"
    "white-shadows-in-the-south-seas_1928.ia.mp4"
)
HERE = Path(__file__).resolve().parent


def extract(task):
    seconds, directory, width = task
    frame = directory / f"{seconds:05d}.jpg"
    if not frame.exists():
        result = subprocess.run(
            [get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error",
             "-rw_timeout", "10000000", "-ss", str(seconds), "-i", SOURCE, "-frames:v", "1",
             "-vf", f"scale={width}:-2", "-q:v", "3", "-update", "1", "-y", str(frame)],
            capture_output=True, text=True, check=False,
        )
        if result.returncode:
            print(f"{seconds}: {result.stderr.strip()[:200]}", flush=True)
            return seconds, None
    return seconds, frame


def contact_sheet(group, destination, columns=6):
    tile_width, tile_height = 200, 170
    rows = (len(group) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * tile_width, rows * tile_height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (seconds, frame) in enumerate(group):
        x, y = index % columns * tile_width, index // columns * tile_height
        if frame is not None:
            with Image.open(frame) as item:
                view = ImageOps.contain(item, (tile_width - 4, tile_height - 20))
                canvas.paste(view, (x + (tile_width - view.width) // 2, y))
        draw.text((x + 5, y + tile_height - 16), f"{seconds // 60}:{seconds % 60:02d}", fill="black")
    canvas.save(destination, quality=91)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("step", type=int)
    parser.add_argument("--width", type=int, default=480)
    args = parser.parse_args()
    output = HERE / f"reference_{args.start:05d}_{args.end:05d}_{args.step}"
    output.mkdir(exist_ok=True)
    jobs = [(second, output, args.width) for second in range(args.start, args.end, args.step)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        completed = []
        for item in pool.map(extract, jobs):
            completed.append(item)
            if len(completed) == 24:
                contact_sheet(completed, output / f"page_{completed[0][0]:05d}.jpg")
                completed.clear()
        if completed:
            contact_sheet(completed, output / f"page_{completed[0][0]:05d}.jpg")


if __name__ == "__main__":
    main()
