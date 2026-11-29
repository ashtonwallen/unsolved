"""Compare transposed, time-scaled scored phrases to cylinder pitch salience."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE / '.deps'))
from numba import njit, prange


def salience_grid(filename, null_seed, normalize_frames):
    data = np.load(filename)
    t, n, s = (data[key] for key in ('seconds', 'notes', 'salience'))
    grid = np.arange(44, 86.01, 0.5)
    # Sample a narrow band, preserving separate half-semitone bins.
    picked = np.searchsorted(n, grid + 0.001) - 1
    s = np.maximum.reduce([s[:, picked + k] for k in range(-1, 2)])
    frame_width = 5
    s = s[:len(s) // frame_width * frame_width]
    s = np.mean(s.reshape(-1, frame_width, len(grid)), axis=1)
    t = np.mean(t[:len(s) * frame_width].reshape(-1, frame_width), axis=1)
    usable = (t >= 32) & (t <= 112)
    s = s[usable]
    t = t[usable]
    # Downweight stationary resonances on individual pitches and loud bursts.
    median = np.median(s, axis=0)
    scale = np.maximum(2., np.quantile(s, .85, axis=0) - median)
    s = (s - median) / scale
    s -= np.median(s, axis=1)[:, None]
    s = np.clip(s, -1.5, 4.)
    if normalize_frames:
        strength = np.maximum(1., np.quantile(s,.88,axis=1))
        s /= strength[:, None]
    if null_seed is not None:
        rng = np.random.default_rng(null_seed)
        blocks = np.array_split(s, 50)
        s = np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
    return t, grid, s.astype(np.float32)


def query_windows(rows, size, stride, collapse_repeats):
    metadata, pitch, center, duration = [], [], [], []
    for row_number, row in enumerate(rows):
        notes = np.array(row['notes'], dtype=float)
        if row.get('archive') == 'Podillia' and row['track'] > 0:
            continue
        if collapse_repeats:
            starts, = np.where(np.r_[True,np.diff(notes[:,0])!=0])
            notes = np.column_stack([notes[starts,0], np.add.reduceat(notes[:,1], starts)])
        if len(notes) < size:
            continue
        for start in sorted(set(range(0, len(notes) - size + 1, stride)) | {len(notes) - size}):
            p, d = notes[start:start+size].T
            if np.ptp(p) < 4 or len(np.unique(p)) < 4 or np.sum(d) < 5:
                continue
            middle = np.arange(size // 4, size * 3 // 4)
            a = int(middle[np.argmax(d[middle])])
            c = np.cumsum(d) - d / 2
            metadata.append((row_number, start))
            pitch.append(np.round((p-p[a])*2).astype(np.int16))
            center.append(c-c[a])
            duration.append(d)
    return metadata, np.array(pitch), np.array(center), np.array(duration)


@njit(parallel=True, cache=True)
def search(salience, pitches, centers, durations, tempi, high_bins):
    n, count = pitches.shape
    result = np.empty((n, 5), dtype=np.float32)
    for window in prange(n):
        p = pitches[window]
        c = centers[window]
        d = durations[window]
        min_pitch = min(p)
        max_pitch = max(p)
        total_weight = 0.
        weights = np.empty(count, dtype=np.float32)
        for i in range(count):
            weights[i] = min(max(np.sqrt(d[i]), .45), 1.65)
            total_weight += weights[i]
        best = -1e10
        best_frame = best_pitch = best_tempo = 0
        best_positive = 0
        offsets = np.empty(count, dtype=np.int32)
        margins = np.empty(count, dtype=np.int32)
        for tempo_index in range(len(tempi)):
            tempo = tempi[tempo_index]
            for i in range(count):
                offsets[i] = int(round(c[i] * tempo))
                margins[i] = min(3, int(round(d[i] * tempo * .22)))
            if offsets[-1] - offsets[0] < 40:
                continue
            before = -offsets[0] + 4
            after = offsets[-1] + 4
            for frame in range(before, len(salience)-after, 2):
                for base in high_bins[frame]:
                    if base + min_pitch < 0 or base + max_pitch >= salience.shape[1]:
                        continue
                    score = 0.
                    positive = 0
                    for i in range(count):
                        now = frame + offsets[i]
                        note = base + p[i]
                        margin = margins[i]
                        value = salience[now, note]
                        if margin:
                            value = (2*value + salience[now-margin, note] + salience[now+margin, note]) / 4
                        score += weights[i] * value
                        positive += value > 0.75
                    if score > best:
                        best = score
                        best_frame = frame
                        best_pitch = base
                        best_tempo = tempo_index
                        best_positive = positive
        result[window, 0] = best / total_weight
        result[window, 1] = best_frame
        result[window, 2] = best_pitch
        result[window, 3] = best_tempo
        result[window, 4] = best_positive
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=HERE.parent/'recording'/'pitch-evidence.npz')
    parser.add_argument('--size', type=int, default=14)
    parser.add_argument('--stride', type=int, default=6)
    parser.add_argument('--region')
    parser.add_argument('--archive')
    parser.add_argument('--include-midi', action='store_true')
    parser.add_argument('--extra-scores', type=Path, nargs='*', default=[])
    parser.add_argument('--collapse-repeats', action='store_true')
    parser.add_argument('--normalize-frames', action='store_true')
    parser.add_argument('--null-seed', type=int)
    parser.add_argument('--label', default='main')
    args = parser.parse_args()
    rows = json.loads((HERE/'symbolic-tunes.json').read_text('utf-8'))
    if args.include_midi:
        rows.extend(json.loads((HERE/'russian-midi-tunes.json').read_text('utf-8')))
    for source in args.extra_scores:
        rows.extend(json.loads(source.read_text('utf-8')))
    if args.region:
        rows = [row for row in rows if row['region'] in args.region.split(',')]
    if args.archive:
        rows = [row for row in rows if row['archive'] in args.archive.split(',')]
    t, grid, s = salience_grid(args.evidence, args.null_seed, args.normalize_frames)
    tempi = np.geomspace(2.2, 12, 16).astype(np.float32)
    windows, pitches, centers, durations = query_windows(rows, args.size, args.stride, args.collapse_repeats)
    print(f'{len(windows)} windows across {len(rows)} tracks', flush=True)
    # The middle anchor must belong to a strong local pitch peak.
    good = s.copy()
    good[:, 1:] -= np.where(s[:, 1:] < s[:, :-1], 10, 0)
    good[:, :-1] -= np.where(s[:, :-1] < s[:, 1:], 10, 0)
    high = np.argpartition(good, -9, axis=1)[:, -9:].astype(np.int16)
    matches = search(s, pitches, centers, durations, tempi, high)
    rankings = np.argsort(-matches[:, 0])
    results = []
    seen = set()
    for index in rankings:
        row_id, start = windows[index]
        row = rows[row_id]
        key = row['archive'], row['entry']
        if key in seen:
            continue
        seen.add(key)
        mean, frame, pitch, tempo, positive = matches[index]
        frame, pitch, tempo = int(frame), int(pitch), int(tempo)
        seconds_per_quarter = float(tempi[tempo] * np.mean(np.diff(t)))
        answer = {k:v for k,v in row.items() if k != 'notes'}
        answer.update(
            score=float(mean), positive=int(positive), total=args.size,
            start_index=start, anchor_time=float(t[frame]), anchor_pitch=float(grid[pitch]),
            seconds_per_quarter=seconds_per_quarter,
            pitches=(grid[pitch]+pitches[index]/2).tolist(),
            times=(t[frame]+centers[index]*seconds_per_quarter).tolist(),
            durations=(durations[index]*seconds_per_quarter).tolist(),
        )
        results.append(answer)
    destination = HERE / f'matches-{args.label}-{args.size}.json'
    destination.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    for best in results[:25]:
        print(f"{best['score']:.3f} {best['positive']:>2d}/{best['total']} {best['anchor_time']:.1f}s "
              f"{best['archive']} | {best['title']}")
    print(destination)


if __name__ == '__main__':
    main()
