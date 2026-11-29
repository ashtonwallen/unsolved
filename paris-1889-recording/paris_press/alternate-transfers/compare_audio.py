"""Compare the published Tacianu cylinder audio files without altering them."""

from pathlib import Path
import math
import subprocess

import numpy as np


HERE = Path(__file__).resolve().parent
RECORDING = HERE.parents[1] / "recording"
FFMPEG = next((RECORDING / ".deps" / "imageio_ffmpeg" / "binaries").glob("ffmpeg*"))
SAMPLE_RATE = 8000


def read_audio(path, rate=SAMPLE_RATE):
    output = subprocess.check_output([
        str(FFMPEG), "-v", "error", "-i", str(path), "-map", "0:a:0",
        "-ac", "1", "-ar", str(rate), "-f", "f32le", "-",
    ])
    return np.frombuffer(output, dtype="<f4")


def bandpass(audio, low, high):
    frequencies = np.fft.rfftfreq(len(audio), d=1 / SAMPLE_RATE)
    bins = np.fft.rfft(audio)
    bins[(frequencies < low) | (frequencies > high)] = 0
    return np.fft.irfft(bins, n=len(audio))


def best_local_match(reference, candidate, start, duration=.75, radius=12):
    first_sample = round(start * SAMPLE_RATE)
    search_start = max(0, round((start - radius) * SAMPLE_RATE))
    search_end = min(len(reference), round((start + duration + radius) * SAMPLE_RATE))
    clip = candidate[first_sample:first_sample + round(duration * SAMPLE_RATE)]
    reference = reference[search_start:search_end]
    n = len(clip)
    if n == 0 or len(reference) < n:
        return float("nan"), float("nan")
    fft_size = 1 << (len(reference) + n - 2).bit_length()
    product = np.fft.rfft(reference, fft_size) * np.fft.rfft(clip[::-1], fft_size)
    correlations = np.fft.irfft(product, fft_size)[n - 1:len(reference)]
    energy = np.insert(np.cumsum(reference ** 2), 0, 0.)
    norm = np.linalg.norm(clip) * np.sqrt(energy[n:] - energy[:-n])
    normalized = correlations / np.maximum(norm, 1e-10)
    idx = np.argmax(abs(normalized))
    return (idx + search_start - first_sample) / SAMPLE_RATE, normalized[idx]


def mean_band_power(audio, rate):
    width = 4096
    frames = audio[:len(audio) // width * width].reshape(-1, width)
    power = (abs(np.fft.rfft(frames * np.hanning(width))) ** 2).mean(axis=0)
    frequencies = np.fft.rfftfreq(width, d=1 / rate)
    edges = [0, 150, 300, 600, 1200, 2400, 4800, 9600, 16000, rate / 2]
    baseline = power[(frequencies >= 150) & (frequencies < 2400)].sum()
    for low, high in zip(edges, edges[1:]):
        band = power[(frequencies >= low) & (frequencies < high)].sum()
        yield low, high, 10 * np.log10(max(band / baseline, 1e-20))


def spectral_envelopes(audio):
    step = SAMPLE_RATE // 50
    width = step * 4
    frames = np.lib.stride_tricks.sliding_window_view(audio, width)[::step]
    power = abs(np.fft.rfft(frames * np.hanning(width))) ** 2
    frequencies = np.fft.rfftfreq(width, 1 / SAMPLE_RATE)
    edges = [(140, 330), (330, 660), (660, 1320), (1320, 2640), (2640, 3950)]
    envelopes = np.stack([
        np.log(power[:, (frequencies >= low) & (frequencies < high)].mean(axis=1) + 1e-7)
        for low, high in edges
    ])
    # Remove slow level changes so common disturbances and vocal attacks dominate.
    envelopes = envelopes[:, 5:] - envelopes[:, :-5]
    return np.clip(envelopes, -2, 2)


def compare_envelopes(nps, bruderhofer, start_sec=8, end_sec=142,
                      minimum_stretch=.8, maximum_stretch=1.2):
    reference = spectral_envelopes(nps)
    candidate = spectral_envelopes(bruderhofer)
    start, end = start_sec * 50, end_sec * 50
    reference_fft_size = 1 << (3 * reference.shape[1]).bit_length()
    reference_fft = np.fft.rfft(reference, reference_fft_size, axis=1)
    candidate_time = np.arange(candidate.shape[1])
    observations = []
    for stretch in np.linspace(minimum_stretch, maximum_stretch, 801):
        resampled_time = np.arange(round(start * stretch), round(end * stretch)) / stretch
        sample = np.stack([np.interp(resampled_time, candidate_time, stream) for stream in candidate])
        product = reference_fft * np.fft.rfft(sample[:, ::-1], reference_fft_size, axis=1)
        offsets = np.fft.irfft(product.sum(axis=0), reference_fft_size)[sample.shape[1] - 1:reference.shape[1]]
        best = offsets.argmax()
        segment = reference[:, best:best + sample.shape[1]]
        score = offsets[best] / (np.linalg.norm(segment) * np.linalg.norm(sample))
        observations.append((score, stretch, (best - round(start * stretch)) / 50))
    return sorted(observations, reverse=True)[:10]


def main():
    full_rate = 44100
    paths = [RECORDING / "edis-93954-nps.mp3", HERE / "bruderhofer-93954.ogg",
             HERE / "bruderhofer-93954.mp3"]
    for path in paths:
        original = read_audio(path, full_rate)
        print(f"{path.name}: {len(original) / full_rate:.6f}s decoded")
        for low, high, power in mean_band_power(original, full_rate):
            print(f"  {low:5.0f}–{high:5.0f} Hz: {power:7.2f} dB rel. 150–2400 Hz")

    nps_raw, ogg_raw, mp3_raw = [read_audio(path) for path in paths]
    nps, ogg, mp3 = [bandpass(audio, 175, 2350) for audio in (nps_raw, ogg_raw, mp3_raw)]
    print("\nBruderhofer time, NPS offset, correlation, Ogg-MP3 offset, correlation")
    for start in [0, 1, 2, 5, 10, 15, 25, 40, 60, 80, 100, 130, 145, 150, 154, 155]:
        nps_offset, nps_corr = best_local_match(nps, ogg, start)
        codec_offset, codec_corr = best_local_match(mp3, ogg, start, radius=.1)
        print(f"{start:5.1f} {nps_offset:+10.6f} {nps_corr:+8.4f}"
              f" {codec_offset:+10.6f} {codec_corr:+8.4f}")

    scores = compare_envelopes(nps_raw, ogg_raw)
    print("\nNPS to Bruderhofer candidate stretch correlations and intercepts")
    for score, stretch, offset in scores:
        print(f"{score:+.4f}  stretch = {stretch:.5f}  offset = {offset:+.3f}s")

    scores = compare_envelopes(nps_raw, ogg_raw, minimum_stretch=1.058, maximum_stretch=1.06)
    score, envelope_stretch, offset = scores[0]
    print(f"\nRefined envelope speed {envelope_stretch:.7f}, offset {offset:+.3f}s, score {score:+.4f}")
    stretch = 2 ** (1 / 12)
    bruderhofer_stretched = np.interp(
        np.arange(round(len(ogg) * stretch)) / stretch, np.arange(len(ogg)), ogg,
    )
    print(f"\nWaveform alignment for a single semitone speed change ({stretch:.8f})")
    for start in [1, 10, 24, 36, 50, 73, 90, 115, 128, 138, 144, 146.6, 146.98,
                  147.06, 148, 149, 150, 151.22, 151.6, 152, 154.6, 155.1]:
        target = start * stretch
        offset, corr = best_local_match(nps, bruderhofer_stretched, target, duration=.085, radius=5)
        print(f"  Bruderhofer {start:6.2f}s, NPS {target + offset:9.4f}s: "
              f"offset {offset:+.5f}s, correlation {corr:+.4f}")

    for name, audio, first_second in (("NPS", nps_raw, 155), ("Bruderhofer", ogg_raw, 147)):
        print(f"\n{name} end levels")
        for start in range(first_second, math.ceil(len(audio) / SAMPLE_RATE)):
            clip = audio[start * SAMPLE_RATE:(start + 1) * SAMPLE_RATE]
            band = bandpass(clip, 200, 2500)
            print(f"  {start}s: {np.std(clip):.6f}  200–2500Hz {np.std(band):.6f}")


if __name__ == "__main__":
    main()
