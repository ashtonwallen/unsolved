"""Screen the opening vocal line in Heugel plate H.5040 against EDIS 93954."""

import numpy as np

from match_salience import HERE, query_windows, salience_grid, search


# Heugel 1880, Sixain de mélodies, PDF page 7. Durations in quarters.
# Ties are combined. Timing of short ornamental notes is approximate.
OPENING = [
    (73, .5), (73, 7/3), (68, 1/3), (71, 1/3),
    (69, 1), (68, 2/3), (66, 1/3), (68, 1), (61, .75), (60, .25),
    (66, 1), (69, .5), (71, .5), (73, 1), (76, .5), (73, .5),
    (73, 4.25), (73, .75), (73, 7/3), (68, 1/3), (71, 1/3),
    (69, 1), (68, 2/3), (66, 1/3), (68, 1), (61, 1),
    (66, .5), (68, .5), (69, 1/3), (68, 1/3), (66, 1/3), (73, 1.5), (72, .5),
    (72, 3.5), (68, .5), (73, 2), (73, .5), (71, .5), (69, 1/3), (68, 1/3), (66, 1/3),
]


def main():
    rows = [{'notes': OPENING}]
    tempi = np.geomspace(2.2, 12, 22).astype(np.float32)
    for collapse in (False, True):
        for count in (14, 22, 30):
            windows, pitches, centers, durations = query_windows(rows, count, 1, collapse)
            if not windows:
                continue
            for seed in (None, 15, 20, 24, 34, 39):
                t, grid, salience = salience_grid(HERE.parent/'recording'/'pitch-evidence.npz', seed, True)
                peaks = salience.copy()
                peaks[:, 1:] -= 10 * (salience[:, 1:] < salience[:, :-1])
                peaks[:, :-1] -= 10 * (salience[:, :-1] < salience[:, 1:])
                bins = np.argpartition(peaks, -9, axis=1)[:, -9:].astype(np.int16)
                matches = search(salience, pitches, centers, durations, tempi, bins)
                best = int(np.argmax(matches[:, 0]))
                score, frame, pitch, speed, positive = matches[best]
                print(f'{count:2d} notes, collapse={collapse}, null={str(seed):>4}: {score:.3f}, '
                      f'{positive:.0f}/{count}, score note {windows[best][1]}, '
                      f'audio {t[int(frame)]:.2f}s, pitch {grid[int(pitch)]:.1f}, '
                      f'{tempi[int(speed)]/10:.2f} s/quarter')


if __name__ == '__main__':
    main()
