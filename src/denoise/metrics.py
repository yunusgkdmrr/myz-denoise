"""Objective speech-enhancement metrics.

All functions take 1-D float arrays at 16 kHz, reference first.
Signals are trimmed to the shorter length; alignment is the caller's job
(see tests/test_alignment.py -- a 24 ms misalignment silently destroys
STOI and SI-SDR while PESQ, which aligns internally, still looks fine).
"""
from __future__ import annotations

import numpy as np

FS = 16000


def _trim(ref: np.ndarray, est: np.ndarray):
    n = min(len(ref), len(est))
    return ref[:n].astype(np.float64), est[:n].astype(np.float64)


def si_sdr(ref: np.ndarray, est: np.ndarray, eps: float = 1e-9) -> float:
    """Scale-invariant SDR in dB (Le Roux et al., 2019)."""
    ref, est = _trim(ref, est)
    ref = ref - ref.mean()
    est = est - est.mean()
    alpha = np.dot(est, ref) / (np.dot(ref, ref) + eps)
    target = alpha * ref
    err = est - target
    return float(10 * np.log10((target @ target + eps) / (err @ err + eps)))


def snr(ref: np.ndarray, est: np.ndarray, eps: float = 1e-9) -> float:
    """Plain SNR in dB, treating (est - ref) as noise."""
    ref, est = _trim(ref, est)
    noise = est - ref
    return float(10 * np.log10((ref @ ref + eps) / (noise @ noise + eps)))


def pesq_wb(ref: np.ndarray, est: np.ndarray, fs: int = FS) -> float:
    from pesq import pesq

    ref, est = _trim(ref, est)
    try:
        return float(pesq(fs, ref, est, "wb"))
    except Exception:  # e.g. no utterance detected
        return float("nan")


def stoi(ref: np.ndarray, est: np.ndarray, fs: int = FS, extended: bool = False) -> float:
    from pystoi import stoi as _stoi

    ref, est = _trim(ref, est)
    return float(_stoi(ref, est, fs, extended=extended))


def all_metrics(ref: np.ndarray, est: np.ndarray, fs: int = FS) -> dict:
    return {
        "pesq": pesq_wb(ref, est, fs),
        "stoi": stoi(ref, est, fs),
        "estoi": stoi(ref, est, fs, extended=True),
        "sisdr": si_sdr(ref, est),
    }
