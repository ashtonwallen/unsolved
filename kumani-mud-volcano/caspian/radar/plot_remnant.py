"""Lay out fine-scale radar scenes around the island's last clear remnant."""

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage


ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'remnant-2025'
START, STOP = '2025-04-25', '2025-08-01'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', default=START)
    parser.add_argument('--stop', default=STOP)
    parser.add_argument('--output', type=Path, default=ROOT / 'kumani-radar-remnant-2025.png')
    args = parser.parse_args()
    report = json.loads((DATA / 'metrics.json').read_text())
    records = [record for record in report['scenes'] if args.start <= record['date'] < args.stop]
    row_count = max(1, math.ceil(len(records) / 6))
    fig, axes = plt.subplots(row_count, 6, figsize=(11.8, 2.1 * row_count + 0.8), constrained_layout=True)
    fig.suptitle('Kumani Bank’s shrinking radar return in 2025', weight='bold', fontsize=16)
    for axis, row in zip(axes.flat, records):
        date, orbit = row['date'], row['orbit']
        with np.load(DATA / f'{date}-{orbit}.npz') as scene:
            vv = ndimage.median_filter(scene['vv_db'], size=3)[68:112, 68:112]
        handle = axis.imshow(vv, cmap='gray', vmin=-25, vmax=-7)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(f'{date} · {orbit}', fontsize=8.6)
        if row is records[0]:
            axis.plot([30, 40], [39, 39], color='white', lw=1.5)
            axis.text(35, 37, '100 m', color='white', ha='center', fontsize=6)
    for axis in list(axes.flat)[len(records):]:
        axis.set_axis_off()
    fig.colorbar(handle, ax=axes, fraction=.025, pad=.018, label='VV backscatter (dB)')
    fig.savefig(args.output, dpi=160)


if __name__ == '__main__':
    main()
