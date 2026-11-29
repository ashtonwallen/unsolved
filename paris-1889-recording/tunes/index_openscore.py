"""Extract vocal lines from the OpenScore Lieder corpus for tune comparison."""

import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
DURATIONS = dict(long=16,breve=8,whole=4,half=2,quarter=1,eighth=.5)
DURATIONS.update({f'{2**power}th':4/2**power for power in range(4,10)})


def recognizer(staff):
    tracks = defaultdict(list)
    for measure in staff.findall('Measure'):
        for i, voice in enumerate(measure.findall('voice')):
            tuplets = []
            for event in voice:
                if event.tag == 'Tuplet':
                    tuplets.append(int(event.findtext('normalNotes','1'))/int(event.findtext('actualNotes','1')))
                    continue
                if event.tag == 'endTuplet' and tuplets:
                    tuplets.pop()
                    continue
                length = DURATIONS.get(event.findtext('durationType'),0)
                dots = int(event.findtext('dots','0'))
                length *= (2-2**(-dots))
                for ratio in tuplets:
                    length *= ratio
                if event.tag != 'Chord' or length <= 0:
                    continue
                notes = event.findall('Note')
                if not notes:
                    continue
                top = max(notes,key=lambda note:int(note.findtext('pitch','0')))
                pitch = int(top.findtext('pitch'))
                tie_end = any(
                    n.attrib.get('type') == 'Tie' and n.find('prev') is not None
                    for n in top.findall('Spanner')
                )
                if tie_end and tracks[i] and tracks[i][-1][0] == pitch:
                    tracks[i][-1][1] += length
                else:
                    tracks[i].append([pitch,length])
    return [notes for notes in tracks.values() if len(notes) >= 14]


def run():
    rows = []
    with ZipFile(HERE/'openscore-lieder.zip') as source:
        for entry in source.namelist():
            if not entry.endswith('.mscx'):
                continue
            score = ET.fromstring(source.read(entry)).find('Score')
            if score is None:
                continue
            parts = score.findall('Part')
            vocal = {s.attrib.get('id') for part in parts if 'voice' in part.findtext('Instrument/instrumentId','')
                     for s in part.findall('Staff')}
            if not vocal and parts:
                vocal = {s.attrib.get('id') for s in parts[0].findall('Staff')}
            meta = {tag.attrib.get('name'):tag.text for tag in score.findall('metaTag')}
            title = meta.get('movementTitle') or PurePosixPath(entry).parent.name
            composer = meta.get('composer') or PurePosixPath(entry).parts[-4]
            tracks = [
                notes for staff in score.findall('Staff') if staff.attrib.get('id') in vocal
                for notes in recognizer(staff)
            ]
            for track, notes in enumerate(tracks):
                rows.append(dict(archive='OpenScore Lieder',entry=entry,title=f'{composer} | {title}',
                                 region='Art song',track=track,notes=notes,historical=None))
    (HERE/'openscore-tunes.json').write_text(json.dumps(rows,ensure_ascii=False,separators=(',',':')),
                                             encoding='utf-8')
    print(len(rows),'vocal tracks',len({row['entry'] for row in rows}),'scores')


if __name__=='__main__':
    run()
