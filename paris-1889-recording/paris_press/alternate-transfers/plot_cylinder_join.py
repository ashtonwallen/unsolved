"""Plot and extract the part of the cylinder edited differently in the two releases."""

import subprocess

from matplotlib import pyplot as plt
import numpy as np

from compare_audio import FFMPEG, HERE, RECORDING, SAMPLE_RATE, read_audio


STRETCH = 2 ** (1 / 12)
REMASTER_FIRST = 147.054
EARLY_OFFSET = .80175
LATE_OFFSET = -3.63350
REMASTER_LAST = REMASTER_FIRST + (EARLY_OFFSET - LATE_OFFSET) / STRETCH
JOIN = REMASTER_FIRST * STRETCH + EARLY_OFFSET


def spectrogram(audio, start, end):
    width = 2048
    hop = 50
    transforms = np.lib.stride_tricks.sliding_window_view(audio, width)[::hop]
    magnitude = abs(np.fft.rfft(transforms * np.hanning(width), n=4096))
    timestamps = np.arange(len(transforms)) * hop / SAMPLE_RATE + width / (2 * SAMPLE_RATE)
    frequency_db = 20 * np.log10(np.maximum(magnitude, 1e-7))
    frequency_db -= np.quantile(frequency_db, .35, axis=0)
    mask = (timestamps >= start) & (timestamps <= end)
    return timestamps[mask], frequency_db[mask]


def plot_panel(axis, times, values, scale=1, offset=0):
    axis.imshow(
        values.T, extent=[(times[0] - offset) / scale, (times[-1] - offset) / scale, 0, 4000 * scale],
        origin="lower", aspect="auto", cmap="magma", vmin=1, vmax=30,
    )


def export_clip(source, target, start, end):
    subprocess.run([
        str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
        "-map", "0:a:0", "-ss", str(start), "-t", str(end - start),
        "-c:a", "pcm_s16le", str(target),
    ], check=True)


def main():
    nps = RECORDING / "edis-93954-nps.mp3"
    remaster = HERE / "bruderhofer-93954.ogg"
    nps_audio = read_audio(nps)
    remaster_audio = read_audio(remaster)

    figure, axes = plt.subplots(2, 1, figsize=(12, 5.8), sharex=True)
    plot_panel(axes[0], *spectrogram(remaster_audio, 140, 156))
    plot_panel(axes[1], *spectrogram(nps_audio, 149, JOIN), STRETCH, EARLY_OFFSET)
    plot_panel(axes[1], *spectrogram(nps_audio, JOIN, 161.9), STRETCH, LATE_OFFSET)
    for axis in axes:
        axis.set_ylabel("Frequency (Hz)")
        axis.set_ylim(150, 2800)
        axis.axvline(REMASTER_FIRST, color="#59cbd3", linewidth=1)
        axis.axvline(REMASTER_LAST, color="#59cbd3", linewidth=1)
    axes[0].set_title("Cylinder Archive audio processed by Norman Bruderhofer")
    axes[1].set_title("NPS audio with the portions before and after the join aligned separately")
    axes[1].text((REMASTER_FIRST + REMASTER_LAST) / 2, 1400,
                 "Interval absent from the NPS copy", ha="center", va="center", fontsize=10)
    axes[1].set_xlabel("Time in Bruderhofer audio (seconds)")
    axes[1].set_xlim(144, 155.5)
    figure.tight_layout()
    figure.savefig(HERE / "edis-93954-aligned-join.png", dpi=150)

    export_clip(remaster, HERE / "bruderhofer-93954-144s-to-156s.wav", 144, 156)
    export_clip(nps, HERE / "nps-93954-153s-to-161s.wav", 153, 161)
    print(f"Approximate join in NPS file: {JOIN:.3f}s")
    print(f"Approximate interval in Bruderhofer file: {REMASTER_FIRST:.3f}–{REMASTER_LAST:.3f}s")


if __name__ == "__main__":
    main()
