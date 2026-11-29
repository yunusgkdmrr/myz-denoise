"""Audio I/O and mixing helpers."""
from __future__ import annotations

import numpy as np

FS = 16000


def load(path, fs: int = FS) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly

    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    if sr != fs:
        x = resample_poly(x, fs, sr).astype(np.float32)
    return x


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float,
               rng: np.random.Generator) -> np.ndarray:
    """Add a random excerpt of `noise` to `clean` at the requested SNR (dB)."""
    if len(noise) < len(clean):
        noise = np.tile(noise, int(np.ceil(len(clean) / len(noise))))
    start = rng.integers(0, len(noise) - len(clean) + 1)
    n = noise[start:start + len(clean)].astype(np.float64)
    c = clean.astype(np.float64)
    gain = np.sqrt((c @ c) / ((n @ n) + 1e-12) / 10 ** (snr_db / 10))
    return (c + gain * n).astype(np.float32)
