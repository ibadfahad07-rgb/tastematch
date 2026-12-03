"""Measure the sound of a 30-second clip: bass, sub-bass, punch, brightness, busyness."""
import tempfile
import warnings

import librosa
import numpy as np

SR = 22050
N_FFT = 4096  # ~5 Hz per bin, fine enough to separate sub-bass from bass
HOP = 1024


def _band(power, freqs, lo, hi):
    sel = (freqs >= lo) & (freqs < hi)
    return power[sel].sum(axis=0)


def analyze_bytes(data: bytes) -> dict:
    """Return sound measurements for an MP3 clip given as bytes."""
    if data[:3] != b"ID3" and data[:1] != b"\xff":
        raise ValueError("clip is not an MP3")
    with tempfile.NamedTemporaryFile(suffix=".mp3") as f, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f.write(data)
        f.flush()
        y, sr = librosa.load(f.name, sr=SR, mono=True)
    if len(y) < SR * 5:
        raise ValueError("clip too short")

    power = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)

    total = _band(power, freqs, 20, sr / 2) + 1e-12
    sub = _band(power, freqs, 20, 60)
    bass = _band(power, freqs, 60, 250)
    low = sub + bass
    treble = _band(power, freqs, 4000, sr / 2)

    # Ignore near-silent frames (fade-ins, gaps) so they don't skew anything.
    loud = total > np.percentile(total, 20)
    tot_sum = total[loud].sum()

    low_db = 10 * np.log10(low[loud] + 1e-12)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    rms_db = 20 * np.log10(rms[rms > np.percentile(rms, 20)] + 1e-9)

    centroid = librosa.feature.spectral_centroid(S=power, sr=sr, n_fft=N_FFT)[0]
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time")

    return {
        "sub_bass": float(100 * sub[loud].sum() / tot_sum),
        "bass": float(100 * bass[loud].sum() / tot_sum),
        "bass_total": float(100 * low[loud].sum() / tot_sum),
        "bass_punch": float(np.std(low_db)),
        "treble": float(100 * treble[loud].sum() / tot_sum),
        "brightness": float(np.mean(centroid[loud])),
        "dynamics": float(np.std(rms_db)),
        "busyness": float(len(onsets) / (len(y) / sr)),
    }
