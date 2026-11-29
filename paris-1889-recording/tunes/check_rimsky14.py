"""Use the synthetic four-part arrangement as a candidate for EDIS 93954."""

import argparse
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
RECORDING = HERE.parent/'recording'
sys.path.append(str(RECORDING))
sys.path.append(str(RECORDING/'.deps'))
from extract_pitches import harmonic_matrix, spectrum
from imageio_ffmpeg import get_ffmpeg_exe
from match_salience import salience_grid


def source_grid(notes, media=None):
    media = media or HERE/'kemp-op14.mp3'
    if media.suffix.lower() == '.mid':
        return midi_grid(notes,media)
    wav = media.with_suffix('.wav')
    if not wav.exists():
        subprocess.run([get_ffmpeg_exe(),'-v','error','-i',str(media),
                        '-ac','1','-ar','16000',str(wav)],check=True)
    with wave.open(str(wav),'rb') as source:
        rate=source.getframerate()
        pcm=np.frombuffer(source.readframes(source.getnframes()),dtype='<i2')/32768
    t, hz, spec = spectrum(pcm,rate,window=2560,hop=1600,fft=8192)
    f0 = 440 * 2**((notes-69)/12)
    raw = 20*np.log10(np.maximum(spec,1e-4))
    white = np.maximum(raw-(np.roll(raw,8,axis=1)+np.roll(raw,-8,axis=1))/2-3,0)
    s = np.empty((len(t),len(notes)),dtype=np.float32)
    for i in range(0,len(t),512):
        s[i:i+512] = harmonic_matrix(white[i:i+512],f0,hz[1]-hz[0])
    peaks = s.copy()
    peaks[:,1:] -= np.where(s[:,1:] < s[:,:-1],100,0)
    peaks[:,:-1] -= np.where(s[:,:-1] < s[:,1:],100,0)
    selected = np.argpartition(peaks,-4,axis=1)[:,-4:]
    selected_level = np.take_along_axis(peaks,selected,axis=1)
    weighted = np.zeros_like(s)
    highest = np.maximum(1,s.max(axis=1))
    np.put_along_axis(weighted,selected,np.maximum(selected_level/highest[:,None]-.25,0),axis=1)
    return t, weighted


def midi_grid(notes, media):
    from mido import MidiFile, merge_tracks, tick2second

    midi = MidiFile(media)
    time = 0.
    tempo = 500000
    active = {}
    sections = []
    for message in merge_tracks(midi.tracks):
        time += tick2second(message.time,midi.ticks_per_beat,tempo)
        if message.type == 'set_tempo':
            tempo = message.tempo
        if message.type not in ('note_on','note_off') or message.channel == 9:
            continue
        key = message.channel,message.note
        if message.type == 'note_on' and message.velocity:
            active[key] = time
        elif key in active:
            sections.append((active.pop(key),time,message.note))
    seconds = np.arange(0,time,.1)
    out = np.zeros((len(seconds),len(notes)),dtype=np.float32)
    for start, stop, pitch in sections:
        first, last = np.searchsorted(seconds,(start,stop))
        index = np.argmin(np.abs(notes-pitch))
        if abs(notes[index]-pitch) <= .25:
            out[first:last,index] = 1
    return seconds,out


def rank(queries, template, span, slowest, fastest):
    """FFT sliding weighted pitch overlap, with time stretch and global pitch shifts."""
    length = queries.shape[1]
    pitch_bins = queries.shape[2]
    fft_length = 1024
    f_queries = np.fft.rfft2(queries,s=(fft_length,pitch_bins),axes=(-2,-1))
    results = [[] for _ in queries]
    for ratio in np.geomspace(slowest,fastest,13):
        n = round(span*10*ratio)
        for start in range(0,len(template)-span*10,24):
            positions = start + np.minimum(span*10-1,np.round(np.arange(n)/ratio).astype(int))
            motif = template[positions]
            if (motif.max(axis=1)>.05).sum() < .55*len(motif):
                continue
            transformed = np.fft.rfft2(motif,s=(fft_length,pitch_bins))
            correlations = np.fft.irfft2(f_queries*np.conj(transformed),s=(fft_length,pitch_bins),
                                          axes=(-2,-1))
            for result, correlation in zip(results,correlations):
                relevant = correlation[:length-len(motif),:]
                frame, transpose = np.unravel_index(np.argmax(relevant),relevant.shape)
                score = relevant[frame,transpose]/np.abs(motif).sum()
                semitones = (transpose if transpose < pitch_bins/2 else transpose-pitch_bins)/2
                result.append((float(score),int(frame),start/10,float(semitones),float(ratio)))
    return [sorted(result,reverse=True) for result in results]


def remove_drones(matrix):
    width = 10
    padded = np.pad(matrix,((width,width),(0,0)),mode='edge')
    summed = np.cumsum(padded,axis=0)
    smooth = (summed[width*2:] - summed[:-width*2])/ (width*2)
    return (matrix-smooth).astype(np.float32)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--slowest',type=float,default=.52)
    parser.add_argument('--fastest',type=float,default=1.82)
    parser.add_argument('--focus-transitions',action='store_true')
    parser.add_argument('--spans',nargs='+',type=int,default=[8,16,24])
    parser.add_argument('--media',type=Path)
    options = parser.parse_args()
    evidence = RECORDING/'pitch-evidence.npz'
    t, midi, salience = salience_grid(evidence,None,True)
    source_time, template = source_grid(midi,options.media)
    # Pitch padding makes this linear cross-correlation over the usable shifts.
    template = np.pad(template,((0,0),(21,22)))
    seeds = (None,20,15)
    queries = np.array([salience_grid(evidence,seed,True)[2] for seed in seeds])
    queries = np.pad(queries,((0,0),(0,0),(21,22)))
    if options.focus_transitions:
        template = remove_drones(template)
        queries = np.array([remove_drones(query) for query in queries])
    for span in options.spans:
        for seed, rows in zip(seeds,rank(queries,template,span,options.slowest,options.fastest)):
            top = [(score,float(t[frame]),float(source_time[0]+pos),delta,ratio)
                   for score,frame,pos,delta,ratio in rows[:5]]
            print(span, seed, top,flush=True)


if __name__=='__main__':
    run()
