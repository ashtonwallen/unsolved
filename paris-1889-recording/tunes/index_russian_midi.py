"""Index MIDI transcriptions of Russian folk songs and romances."""

import html
import io
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import Request, urlopen
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE / '.deps'))
from mido import MidiFile


def source_links():
    telkov = (HERE/'telkov.html').read_text('utf-8')
    selected = re.search(r'<A NAME="rusnarod">.*?<A NAME="grechesk">',telkov,re.I|re.S).group()
    for link, label in re.findall(r'<A HREF="([^"]+\.mid)"[^>]*>(.*?)</A>',selected,re.I|re.S):
        label = html.unescape(re.sub(r'<[^>]*>','',label)).strip()
        yield 'Telkov folk and romances', urljoin('https://telkov-mv.narod.ru/midi.html',link), label
    kakras = (HERE/'kakras.html').read_text('utf-8')
    sections = re.split(r'<h3>(.*?)</h3>',kakras,flags=re.I|re.S)
    for title, body in zip(sections[1::2], sections[2::2]):
        links = re.findall(r'href="(/files/[^"]+\.(?:mid|kar))"',body,re.I)
        if links:
            yield 'Kakras folksongs', urljoin('https://pesni.kakras.ru/',links[0]), html.unescape(title)


def load_source(row):
    archive, url, title = row
    try:
        with urlopen(Request(url,headers={'User-Agent': 'Mozilla/5.0'}),timeout=8) as response:
            data = response.read(1_000_000)
        if data[:4] == b'MThd':
            return row, data
    except OSError:
        pass
    return row, None


def midi_tracks(data):
    midi = MidiFile(file=io.BytesIO(data), clip=True)
    channels = []
    for track in midi.tracks:
        cursor = 0
        active = {}
        notes = defaultdict(list)
        for message in track:
            cursor += message.time
            if message.type not in ('note_on','note_off') or message.channel == 9:
                continue
            key = message.channel, message.note
            if message.type == 'note_on' and message.velocity:
                active[key] = cursor
            elif key in active:
                start = active.pop(key)
                if cursor - start > .04*midi.ticks_per_beat:
                    notes[message.channel].append((start,message.note,(cursor-start)/midi.ticks_per_beat))
        for events in notes.values():
            outlines = {}
            for start, pitch, duration in sorted(events):
                outlines[start] = max(outlines.get(start,(0,0)),(pitch,duration))
            melody = [list(x) for x in outlines.values()]
            if len(melody) >= 14 and len(set(x[0] for x in melody)) >= 4 and max(x[0] for x in melody) >= 55:
                channels.append(melody)
    return channels


def run():
    rows = []
    with ThreadPoolExecutor(max_workers=14) as executor, ZipFile(HERE/'russian-midi-cache.zip','w') as cache:
        for (archive, url, title), data in executor.map(load_source, source_links()):
            if data is None:
                print('Unavailable', url, flush=True)
                continue
            tracks = midi_tracks(data)
            cache.writestr(f'{archive}/{url.rsplit("/",1)[-1]}', data)
            for i, notes in enumerate(tracks):
                rows.append(dict(archive=archive,entry=url,title=title,region='Russian',track=i,
                                 notes=notes,historical=None))
    result = HERE/'russian-midi-tunes.json'
    result.write_text(json.dumps(rows,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    print(len(rows),'tracks from',len({x['entry'] for x in rows}),'downloadable Russian folk and romance MIDI transcriptions')


if __name__ == '__main__':
    run()
