"""Play the first stanza of the 1879 Blasini Chanson russe, as printed by BnF."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE/'.deps'))

from mido import Message, MetaMessage, MidiFile, MidiTrack

SOURCE = 'https://gallica.bnf.fr/ark:/12148/bpt6k11687088'
TRANSCRIPTION = [
    [(72,.5),(74,2.5)],
    [(74,.5),(71,2.5)],
    [(69,.5),(72,.5),(72,1),(69,.5),(69,.5)],
    [(69,1.5),(67,.5),(None,.5),(71,.5)],
    [(71,1.5),(71,1),(72,.5)],
    [(71,1.5),(71,1),(71,.5)],
    [(76,6)],
    [(69,.5),(72,3)],
    [(71,.5),(71,.5),(71,.5),(69,.5),(67,.5)],
    [(71,1.5),(66,1.5)],
    [(64,2.5),(None,.5)],
    [(67,1),(69,.5),(71,2.25)],
    [(72,.25),(71,.5),(69,1),(62,.5)],
    [(74,4)],
    [(69,.5),(74,1),(74,.5)],
    [(71,1),(None,2)],
    [(None,1),(69,.5),(74,1),(74,.5)],
    [(71,1),(None,2)],
    [(None,1),(69,.5),(72,1.5)],
    [(None,.5),(71,.5),(71,.5),(71,.5),(69,.5),(68,.5)],
    [(72,1.5),(None,1.5)],
    [(72,1),(None,2)],
    [(None,.5),(73,.5),(73,.5),(76,.75),(73,.25),(73,.5)],
    [(76,3),(71,4),(None,2)],
]


def write_midi(path):
    """Preserve score rests and ties for pitch-duration matching."""
    midi = MidiFile(type=0, ticks_per_beat=480)
    track = MidiTrack()
    midi.tracks.append(track)
    track.append(MetaMessage('set_tempo', tempo=600000))
    rest_ticks = 0
    for bar in TRANSCRIPTION:
        for pitch, quarters in bar:
            ticks = round(quarters * midi.ticks_per_beat)
            if pitch is None:
                rest_ticks += ticks
                continue
            track.append(Message('note_on', note=pitch, velocity=86, time=rest_ticks))
            track.append(Message('note_off', note=pitch, time=ticks))
            rest_ticks = 0
    midi.save(path)


def try_note_windows():
    import check_balakirev_theme as scan

    scan.BARS = [[(pitch, quarters) for pitch, quarters in bar if pitch is not None]
                 for bar in TRANSCRIPTION]
    scan.run()


if __name__ == '__main__':
    write_midi(HERE/'blasini-1879-vocal.mid')
    if '--note-windows' in sys.argv:
        try_note_windows()

