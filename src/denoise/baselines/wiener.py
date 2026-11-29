"""Classical baseline: decision-directed Wiener filter (Ephraim & Malah, 1984)
with a minimum-statistics style noise PSD tracker (Martin, 2001, simplified).

Same STFT framing as DTLN (32 ms window, 8 ms hop at 16 kHz) so that the
baseline and the networks are compared on equal footing.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import istft, stft

FS = 16000


def wiener(
    x: np.ndarray,
    fs: int = FS,
    nfft: int = 512,
    hop: int = 128,
    alpha_dd: float = 0.98,
    gain_floor: float = 0.1,
    smooth: float = 0.8,
    min_window_s: float = 1.5,
    bias: float = 1.5,
) -> np.ndarray:
    _, _, X = stft(x, fs, nperseg=nfft, noverlap=nfft - hop, window="hann")
    P = np.abs(X) ** 2

    # 1) recursively smoothed periodogram
    S = np.empty_like(P)
    S[:, 0] = P[:, 0]
    for k in range(1, P.shape[1]):
        S[:, k] = smooth * S[:, k - 1] + (1 - smooth) * P[:, k]

    # 2) noise PSD = biased running minimum over a ~1.5 s window
    W = int(min_window_s * fs / hop)
    N = np.stack([S[:, max(0, k - W): k + 1].min(1) for k in range(S.shape[1])], 1) * bias

    # 3) decision-directed a-priori SNR -> Wiener gain
    G = np.empty_like(P)
    A_prev = np.zeros(P.shape[0])
    for k in range(P.shape[1]):
        gamma = P[:, k] / (N[:, k] + 1e-12)
        xi = alpha_dd * A_prev**2 / (N[:, k] + 1e-12) + (1 - alpha_dd) * np.maximum(gamma - 1, 0)
        g = np.maximum(xi / (1 + xi), gain_floor)
        G[:, k] = g
        A_prev = g * np.abs(X[:, k])

    _, y = istft(G * X, fs, nperseg=nfft, noverlap=nfft - hop, window="hann")
    return y[: len(x)].astype(np.float32)
