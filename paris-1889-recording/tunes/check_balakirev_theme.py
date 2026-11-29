"""Check the tune used as the theme of Rimsky-Korsakov Op. 14."""

from pathlib import Path

import numpy as np

from match_salience import salience_grid, query_windows, search

HERE = Path(__file__).resolve().parent
SOURCE = 'https://s9.imslp.org/files/imglnks/usimg/c/c7/IMSLP352449-PMLP569245-Balakirev_Russian_Folk_Songs.pdf'

# Voice, opening eleven bars of no. 7 in the Balakirev collection, printed p. 27.
BARS = [
    [(74,.75),(72,.25),(71,.5),(67,.5)],
    [(76,1),(74,.5),(72,.25),(71,.25)],
    [(69,.5),(67,.25),(69,.25),(71,.5),(67,.5)],
    [(64,2)],
    [(71,1.5),(67,.5)],
    [(69,.5),(71,.5),(72,.5),(76,.5)],
    [(74,.75),(72,.25),(71,.25),(72,.25),(69,.5)],
    [(67,1.5),(67,.5)],
    [(66,.5),(67,.5),(64,.5),(67,.5)],
    [(71,.5),(74,.25),(72,.25),(71,.5),(71,.5)],
    [(64,2)],
]


def run():
    row = dict(notes=[note for bar in BARS for note in bar])
    tempi = np.geomspace(2.2,15,25).astype(np.float32)
    f = HERE.parent/'recording'/'pitch-evidence.npz'
    for size in (14,22,34):
        for seed in (None,20,15,24):
            time, grid, salience = salience_grid(f,seed,True)
            metadata, pitches, centers, durations = query_windows([row],size,1,True)
            good = salience.copy()
            good[:,1:] -= np.where(salience[:,1:] < salience[:,:-1],10,0)
            good[:,:-1] -= np.where(salience[:,:-1] < salience[:,1:],10,0)
            high = np.argpartition(good,-9,axis=1)[:,-9:].astype(np.int16)
            results = search(salience,pitches,centers,durations,tempi,high)
            where = np.argmax(results[:,0])
            score, frame, note, tempo, positive = results[where]
            score, frame, note, tempo = float(score),int(frame),int(note),int(tempo)
            print(f"{size:2d} {str(seed):>4s} score {score:.3f}, hits {int(positive):2d}/{size}, "
                  f"looks like score note {metadata[where][1]} at {time[frame]:.1f} sec, "
                  f"MIDI {grid[note]:g}, {tempi[tempo]/10:.3f} sec/quarter",flush=True)


if __name__=='__main__':
    run()
