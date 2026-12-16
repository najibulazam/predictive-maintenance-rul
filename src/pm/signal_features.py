"""Signal-processing feature extraction for raw vibration / current waveforms.

Time-domain: RMS, std, peak-to-peak, kurtosis, skewness, crest/shape/impulse factors.
Frequency-domain: FFT band energies, spectral centroid, dominant frequency,
and envelope-spectrum amplitudes at bearing defect frequencies.
"""
from __future__ import annotations

import numpy as np
from scipy import signal, stats


def time_features(x: np.ndarray, prefix: str) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    rms = np.sqrt(np.mean(x ** 2))
    absmean = np.mean(np.abs(x)) + 1e-12
    peak = np.max(np.abs(x))
    return {
        f"{prefix}_rms": rms,
        f"{prefix}_std": x.std(),
        f"{prefix}_p2p": x.max() - x.min(),
        f"{prefix}_kurtosis": stats.kurtosis(x, fisher=False),
        f"{prefix}_skewness": stats.skew(x),
        f"{prefix}_crest": peak / (rms + 1e-12),
        f"{prefix}_shape": rms / absmean,
        f"{prefix}_impulse": peak / absmean,
    }


def fft_features(x: np.ndarray, fs: float, prefix: str, n_bands: int = 8,
                 fmax: float | None = None) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    n = len(x)
    spec = np.abs(np.fft.rfft(x * np.hanning(n))) / n
    freqs = np.fft.rfftfreq(n, 1 / fs)
    fmax = fmax or fs / 2
    mask = freqs <= fmax
    spec, freqs = spec[mask], freqs[mask]
    power = spec ** 2
    total = power.sum() + 1e-12
    out = {
        f"{prefix}_fft_centroid": float((freqs * power).sum() / total),
        f"{prefix}_fft_peak_freq": float(freqs[np.argmax(spec[1:]) + 1]),
        f"{prefix}_fft_peak_amp": float(spec[1:].max()),
    }
    edges = np.linspace(0, fmax, n_bands + 1)
    for i in range(n_bands):
        m = (freqs >= edges[i]) & (freqs < edges[i + 1])
        out[f"{prefix}_band{i}_energy"] = float(np.log10(power[m].sum() + 1e-12))
    return out


def envelope_spectrum(x: np.ndarray, fs: float, band: tuple[float, float]):
    """Band-pass, Hilbert envelope, then FFT of the envelope."""
    lo, hi = band
    hi = min(hi, 0.45 * fs)
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
    xf = signal.sosfiltfilt(sos, x)
    env = np.abs(signal.hilbert(xf))
    env -= env.mean()
    n = len(env)
    spec = np.abs(np.fft.rfft(env * np.hanning(n))) / n
    freqs = np.fft.rfftfreq(n, 1 / fs)
    return freqs, spec


def defect_features(x: np.ndarray, fs: float, prefix: str, defect_freqs: dict[str, float],
                    band: tuple[float, float], tol: float = 0.03) -> dict[str, float]:
    """Envelope-spectrum amplitude at each defect frequency (and 2x harmonic),
    normalised by the median envelope-spectrum level."""
    freqs, spec = envelope_spectrum(x, fs, band)
    floor = np.median(spec[(freqs > 5) & (freqs < 1000)]) + 1e-12
    out = {}
    for name, f0 in defect_freqs.items():
        amp = 0.0
        for h in (1, 2):
            m = (freqs >= h * f0 * (1 - tol)) & (freqs <= h * f0 * (1 + tol))
            if m.any():
                amp += spec[m].max()
        out[f"{prefix}_env_{name}"] = float(np.log10(amp / floor + 1e-12))
    return out
