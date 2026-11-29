import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from fractions import Fraction
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
STEPS = dict(zip('CDEFGAB', (0, 2, 4, 5, 7, 9, 11)))
REGIONS = dict(rossiya='Russian', ukraina='Ukrainian', romania='Romanian', magyar='Hungarian', polska='Polish', jugoslav='South Slavic', czech='Czech', oesterrh='Austrian')


def kern_tracks(text):
    notes = defaultdict(list)
    for line in text.splitlines():
        if not line or line[0] in '*!=':
            continue
        for voice, cell in enumerate(line.split('\t')):
            for piece in cell.split():
                if 'r' in piece or '_' in piece or ']' in piece:
                    continue
                match = re.search(r'([A-Ga-g])\1*([#n-]*)', piece)
                duration = re.search(r'(\d+)(\.*)', piece)
                if not match or not duration:
                    continue
                letters = match.group().rstrip('#n-')
                fifth = match.group(2)
                octave = 3+len(letters) if letters.islower() else 4-len(letters)
                pitch = 12*(octave+1)+STEPS[letters[0].upper()]+fifth.count('#')-fifth.count('-')
                divisor = int(duration.group(1))
                quarters = sum(4/(divisor*2**d) for d in range(1+len(duration.group(2)))) if divisor else 8.
                notes[voice].append([pitch, quarters])
                break
    return list(notes.values())


def musicxml_tracks(blob):
    root = ET.fromstring(blob)
    events = defaultdict(list)
    for pi, part in enumerate(root.findall('part')):
        time = Fraction(0)
        div = 1
        for measure in part.findall('measure'):
            declared = measure.findtext('attributes/divisions')
            if declared:
                div = int(declared)
            current = time
            limit = time
            prior = time
            for event in measure:
                if event.tag in ('forward', 'backup'):
                    current += (1 if event.tag == 'forward' else -1)*Fraction(event.findtext('duration', '0'))/div
                    limit = max(limit,current)
                    continue
                if event.tag != 'note' or event.find('grace') is not None:
                    continue
                d = Fraction(event.findtext('duration', '0'))/div
                onset = prior if event.find('chord') is not None else current
                if event.find('chord') is None:
                    prior = onset
                    current += d
                    limit = max(limit,current)
                if event.find('pitch') is None or d <= 0:
                    continue
                key = pi, event.findtext('voice','1')
                p = event.find('pitch')
                semitones = 12*(int(p.findtext('octave'))+1)+STEPS[p.findtext('step')]+float(p.findtext('alter','0'))
                ties = {e.attrib.get('type') for e in event.findall('tie')}
                if 'stop' in ties and events[key] and events[key][-1][1] == semitones:
                    events[key][-1][2] += d
                else:
                    events[key].append([onset,semitones,d])
            time = limit
    tracks = []
    for event_list in events.values():
        notes = defaultdict(list)
        for onset, semitones, d in event_list:
            notes[onset].append((semitones,d))
        highest = [max(notes[o]) for o in sorted(notes)]
        lowest = [min(notes[o]) for o in sorted(notes)]
        tracks.append([[pitch,float(d)] for pitch,d in highest])
        if highest != lowest:
            tracks.append([[pitch,float(d)] for pitch,d in lowest])
    return tracks


def midi_text_tracks(text):
    m = re.search(r'Start<BR>\s*(.*?)<BR>\s*End',text,re.DOTALL | re.I)
    if not m:
        return []
    ticks = int(re.search(r'Timebase:\s*(\d+)',text,re.I).group(1))
    ongoing = {}
    notes = []
    cursor = 0
    for delay, typ, pitch, velocity in re.findall(r'(\d+)\s+([01])\s+(\d+)\s+(\d+)', m.group(1)):
        cursor += int(delay)
        pitch = int(pitch)
        if typ == '1' and int(velocity) > 0:
            ongoing[pitch] = cursor
        elif pitch in ongoing:
            start = ongoing.pop(pitch)
            notes.append((start, pitch, max(1,cursor-start)/ticks))
    peaks = {}
    for start,pitch,d in notes:
        peaks[start] = max(peaks.get(start,(0,0)),(pitch,d))
    return [[list(peaks[t]) for t in sorted(peaks)]]


def metadata_row(archive, name, title, region, tracks, historical):
    for i, notes in enumerate(tracks):
        if len(notes) >= 4:
            yield dict(archive=archive, entry=name, title=title, region=region, track=i, notes=notes, historical=historical)


def run():
    output = []
    with ZipFile(HERE/'essen.zip') as source:
        for name in source.namelist():
            region = REGIONS.get(PurePosixPath(name).parent.name)
            if not region or not name.endswith('.krn'):
                continue
            text = source.read(name).decode('utf-8','replace')
            title = re.search(r'^!!!OTL:\s*(.*)$',text,re.M)
            historical = re.search(r'^!!!YOR:\s*(.*)$',text,re.M)
            output += metadata_row('Essen',name,title.group(1) if title else name,region,kern_tracks(text),historical.group(1) if historical else None)
    with ZipFile(HERE/'podillia.zip') as source:
        for name in source.namelist():
            if not name.endswith('.xml') or '/musicXML/' not in name:
                continue
            try:
                tracks = musicxml_tracks(source.read(name))
            except ET.ParseError as ex:
                print(name,ex)
                continue
            output += metadata_row('Podillia',name,PurePosixPath(name).stem,'Ukrainian',tracks,None)
    with ZipFile(HERE/'russian-songbook-midi.zip') as source:
        for name in source.namelist():
            if not name.lower().endswith('.htm'):
                continue
            text = source.read(name).decode('utf-8','replace')
            title = re.search(r'^Name:\s*(.*?)<BR>',text,re.M|re.I)
            output += metadata_row('Mudcat songbook',name,title.group(1) if title else name,'Russian',midi_text_tracks(text),None)
    (HERE/'symbolic-tunes.json').write_text(json.dumps(output,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    print(len(output),'tracks',len({(t['archive'],t['entry']) for t in output}),'tunes')
    for a in sorted({t['archive'] for t in output}):
        subset=[t for t in output if t['archive']==a]
        print(a,len(subset),'tracks',len({t['entry'] for t in subset}),'tunes')


if __name__=='__main__':
    run()
