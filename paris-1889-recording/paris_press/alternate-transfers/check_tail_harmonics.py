"""Test harmonic phase relationships near the join in the Tacianu cylinder."""

import numpy as np

from compare_audio import HERE, SAMPLE_RATE, read_audio


def circular_coherence(first, second, first_harmonic, second_harmonic):
    phase_difference = second ** first_harmonic * np.conj(first) ** second_harmonic
    phase_difference /= np.maximum(abs(phase_difference), 1e-20)
    weights = np.sqrt(abs(first) * abs(second))
    return abs(np.average(phase_difference, weights=weights))


def analyze(audio, start, end, low, high, strongest_harmonic, harmonic_pairs):
    window = 960
    fft_size = 8192
    positions = np.round(np.arange(start, end, .007) * SAMPLE_RATE).astype(int)
    times = np.arange(-window // 2, window // 2) / SAMPLE_RATE
    frames = np.stack([audio[pos - window // 2:pos + window // 2] for pos in positions])
    frames *= np.hanning(window)
    spectrum = abs(np.fft.rfft(frames, fft_size))
    frequencies = np.fft.rfftfreq(fft_size, 1 / SAMPLE_RATE)
    band = (frequencies >= low) & (frequencies <= high)
    strongest_ridge = frequencies[band][spectrum[:, band].argmax(axis=1)]
    proposed_fundamental = strongest_ridge / strongest_harmonic
    print(f"{start:.3f}–{end:.3f}s, dominant ridge Hz (10th, 50th, 90th percentiles):",
          np.quantile(strongest_ridge, [.1, .5, .9]))

    def phasor(harmonic, shift=0):
        frequency = (proposed_fundamental * harmonic + shift)[:, None]
        return (np.exp(-2j * np.pi * frequency * times) * frames).sum(axis=1)

    shifts = np.r_[np.arange(-85, -39, 5), np.arange(40, 86, 5)]
    for a, b in harmonic_pairs:
        second = phasor(b)
        observed = circular_coherence(phasor(a), second, a, b)
        controls = [circular_coherence(phasor(a, shift), second, a, b) for shift in shifts]
        print(f"  Harmonics {a} and {b}. Coherence {observed:.3f}. "
              f"Nearby off-harmonic controls median {np.median(controls):.3f}, max {max(controls):.3f}")


def main():
    audio = read_audio(HERE / "bruderhofer-93954.ogg")
    harmonic_pairs = [(1, 2), (2, 3), (2, 4), (3, 4), (4, 8), (1, 4)]
    analyze(audio, 145.6, 147.04, 1180, 1340, 4, harmonic_pairs)
    analyze(audio, 147.04, 151.226, 1180, 1330, 4, harmonic_pairs)
    analyze(audio, 151.9, 154.1, 950, 1120, 2, [(1, 2), (1, 3), (1, 4), (2, 4)])


if __name__ == "__main__":
    main()
