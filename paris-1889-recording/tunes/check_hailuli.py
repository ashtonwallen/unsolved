"""Compare surviving pre-1889 Haï Luli editions with EDIS 93954."""

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE/'.deps'))

from mido import Message, MetaMessage, MidiFile, MidiTrack

# Vocal lines, first stanza. MIDI pitches and durations in quarter notes.
# https://gallica.bnf.fr/ark:/12148/btv1b100743887
ANONYMOUS_1873 = [
    [(69,.5)],
    [(69,.5),(69,.5),(65,.5),(70,.5),(70,.5),(69,.5)],
    [(68,1.5),(69,.5),(None,.5),(69,.5)],
    [(72,.5),(70,.5),(69,.5),(67,.5),(65,.5),(67,.5)],
    [(69,1),(None,1.5),(67,.5)],
    [(67,.5),(67,.5),(67,.5),(67,.5),(69,.5),(67,.5)],
    [(72,2.5),(72,.5)],
    [(74,.5),(74,.5),(74,.5),(74,.5),(76,.5),(74,.5)],
    [(72,8.5),(71,.5)],
    [(70,.5),(None,1.5),(69,.5),(69,.5)],
    [(69,1),(None,1),(69,.5),(69,.5)],
    [(69,1),(None,1),(69,.5),(69,.5)],
    [(70,1),(69,.5),(67,.5),(65,.5),(67,.5)],
    [(69,1),(None,1),(69,.5),(69,.5)],
    [(69,1),(None,1),(69,.5),(69,.5)],
    [(69,1),(None,1),(69,.5),(69,.5)],
    [(72,1),(69,.5),(67,.5),(69,.5),(67,.5)],
    [(65,1),(None,2)],
]

# https://gallica.bnf.fr/ark:/12148/bpt6k1910346n
MEYBERTHAL_1879 = [
    [(64,.5),(64,.5),(64,.5),(67,1),(67,.75)],
    [(66,.25),(69,.5),(67,.5),(66,1),(63,.5)],
    [(64,.5),(64,.5),(67,.5),(71,1.75)],
    [(69,.25),(72,.5),(71,.5),(69,1.5)],
    [(67,.5),(67,.5),(71,.5),(76,1),(76,.5)],
    [(76,1.25),(74,.25),(74,6.75),(74,.25),(74,.25),(74,.25)],
    [(75,1.5),(75,.5),(75,.5),(75,.5)],
    [(75,1),(76,.5),(76,1.5)],
    [(72,1.5),(69,1),(69,.5)],
    [(66,1.5),(71,1.5)],
    [(71,1.5),(76,1.5)],
    [(75,.5),(68,.5),(71,.5),(74,1.5)],
    [(None,.5),(66,.5),(68,.5),(69,.5),(71,.5),(73,.5)],
    [(None,.5),(71,.5),(68,.5),(71,1.5)],
    [(71,1.5),(77,1.5)],
    [(76,.5),(69,.5),(71,.5),(72,.5),(74,.5),(76,.25),(None,.25)],
    [(None,1),(66,1.75),(64,.25)],
    [(64,.5),(None,2.5)],
]

# Henri Reber, Collection de mélodies, no. 11, p. 44.
REBER = [
    [(65,1),(69,.5)],
    [(72,1.5),(69,1),(72,.5)],
    [(74,.5),(72,.5),(70,.5),(72,1),(72,.5)],
    [(69,.5),(72,.5),(77,.5),(74,1),(72,.5)],
    [(69,.5),(69,.5),(67,.5),(65,1),(None,.5)],
    [(67,.5),(67,.5),(67,.5),(70,1),(70,.5)],
    [(70,1),(65,.5),(69,1.5)],
    [(67,.5),(67,.5),(67,.5),(67,1),(67,.5)],
    [(65,1),(67,.5),(69,1.5)],
    [(67,1),(None,1),(69,.5)],
    [(74,1),(69,.5),(72,1),(69,.5)],
    [(74,1),(69,.5),(72,1),(65,.5)],
    [(67,.5),(69,.5),(72,.5),(69,.5),(67,.5),(65,.5)],
    [(65,1.5),(None,1.5)],
]


def write_midi(path, bars):
    midi = MidiFile(type=0, ticks_per_beat=480)
    track = MidiTrack()
    midi.tracks.append(track)
    track.append(MetaMessage('set_tempo', tempo=600000))
    rest = 0
    for bar in bars:
        for pitch, quarters in bar:
            ticks = round(quarters * midi.ticks_per_beat)
            if pitch is None:
                rest += ticks
                continue
            track.append(Message('note_on', note=pitch, velocity=86, time=rest))
            track.append(Message('note_off', note=pitch, time=ticks))
            rest = 0
    midi.save(path)


def run(args):
    import check_balakirev_theme as scan

    path = HERE / (args.edition+'.mid')
    bars = {
        'hai-luli-1873': ANONYMOUS_1873,
        'meyberthal-hai-luli': MEYBERTHAL_1879,
        'reber-hai-luli': REBER,
    }[args.edition]
    write_midi(path, bars)
    scan.BARS = [[(p,d) for p,d in bar if p is not None] for bar in bars]
    scan.run()
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('edition')
    run(parser.parse_args())

