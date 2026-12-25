"""Training data: VoiceBank-DEMAND pairs with the augmentations of the ablation.

Variants (docs/PLAN.md §3.1):
  S3  plain VB-DEMAND pairs
  S4  + clean->clean examples and high-SNR (15-25 dB) re-mixes   (fixes F3)
  S5  + DNS-5 noise replacing the DEMAND noise for part of the batch (fixes F4)
  S6  + random band-edge filtering of the pair (fixes the resampler sensitivity
        found on 25 Dec 2026, results/report/resampler_sensitivity.md)

The noise of a VB pair is recovered exactly as (noisy - clean), so re-mixing
at a new SNR keeps the original recording conditions.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

FS = 16000


@dataclass
class AugConfig:
    p_clean: float = 0.0          # input = target = clean speech
    p_high_snr: float = 0.0       # VB noise re-scaled to SNR ~ U(high_snr)
    high_snr: tuple = (15.0, 25.0)
    p_dns: float = 0.0            # DNS-5 training noise at SNR ~ U(dns_snr)
    dns_snr: tuple = (-5.0, 20.0)
    gain_db: tuple = (0.0, 0.0)   # random level change applied to the pair
    p_band: float = 0.0           # same random band-edge filter on clean and noisy


VARIANTS = {
    "S3": AugConfig(),
    "S4": AugConfig(p_clean=0.10, p_high_snr=0.15),
    "S5": AugConfig(p_clean=0.10, p_high_snr=0.15, p_dns=0.40),
    "S6": AugConfig(p_clean=0.10, p_high_snr=0.15, p_dns=0.40, p_band=0.50),
}


def band_edge(x: np.ndarray, rng: np.random.Generator, how: str | None = None) -> np.ndarray:
    """Change what the 6-8 kHz band edge looks like, as a different 48->16 kHz
    pipeline would. Applied identically to clean and noisy (every mode is a
    linear filter), so the target stays consistent and the model learns not to
    rely on that band's exact shape.

    'lowpass':    zero-phase FIR, cutoff U(6.5, 7.9) kHz, 33-129 taps (sharper or
                  earlier roll-off than the training data).
    'reresample': 16->48->16 kHz with random Kaiser windows (beta 2-10).
    'alias':      a cheap resampler folding 8-10 kHz content back below 8 kHz:
                  the 6-8 kHz band is shifted up by U(1.5, 2.5) kHz at 48 kHz,
                  added at U(-6, +3) dB and decimated with a weak Kaiser filter.
                  Adds up to ~30 dB in 7.8-8 kHz, matching what scipy's
                  polyphase resampler does to the original 48 kHz files.
    """
    from scipy.signal import firwin, oaconvolve, resample_poly
    how = how or ("lowpass", "reresample", "alias")[int(rng.integers(3))]
    if how == "lowpass":
        taps = 2 * int(rng.integers(16, 65)) + 1
        h = firwin(taps, rng.uniform(6500, 7900), fs=FS, window=("kaiser", rng.uniform(4, 10)))
        return np.convolve(x, h, mode="same").astype(np.float32)
    if how == "reresample":
        up = resample_poly(x, 3, 1, window=("kaiser", rng.uniform(2, 10)))
        return resample_poly(up, 1, 3, window=("kaiser", rng.uniform(2, 10)))[: len(x)].astype(np.float32)
    x48 = resample_poly(x, 3, 1)
    hb = oaconvolve(x48, firwin(255, [6000, 7900], pass_zero=False, fs=3 * FS), mode="same")
    t = np.arange(len(x48)) / (3 * FS)
    ext = hb * 2 * np.cos(2 * np.pi * rng.uniform(1500, 2500) * t)
    ext = oaconvolve(ext, firwin(255, 8100, pass_zero=False, fs=3 * FS), mode="same")
    g = 10 ** (rng.uniform(-6, 3) / 20)
    y = resample_poly(x48 + g * ext, 1, 3, window=("kaiser", rng.uniform(2, 6)))
    return y[: len(x)].astype(np.float32)


def _read16(path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="int16")
    assert sr == FS, f"{path}: {sr} Hz (run prepare_data.py first)"
    return x


def _mix(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    pc = float(np.mean(clean**2)) + 1e-10
    pn = float(np.mean(noise**2)) + 1e-10
    return clean + noise * np.sqrt(pc / pn / 10 ** (snr_db / 10))


class VBPairs(Dataset):
    """Random fixed-length segments of VB-DEMAND (clean, noisy) pairs, held in RAM as int16."""

    def __init__(self, vbd_dir, split: str = "train", seg_sec: float = 4.0,
                 aug: AugConfig | None = None, dns_noise_dir=None, train: bool = True,
                 limit: int = 0):
        vbd = Path(vbd_dir)
        with open(vbd / "train_val_split.csv") as f:
            names = [r["file"] for r in csv.DictReader(f) if r["split"] == split]
        if limit:
            names = names[:limit]
        self.names = names
        self.clean = [_read16(vbd / "clean_trainset_wav" / n) for n in names]
        self.noisy = [_read16(vbd / "noisy_trainset_wav" / n) for n in names]
        self.seg = int(seg_sec * FS)
        self.aug = aug or AugConfig()
        self.train = train
        self.dns = sorted(Path(dns_noise_dir).glob("*.wav")) if dns_noise_dir else []
        if self.aug.p_dns > 0:
            assert self.dns, "p_dns > 0 needs --dns-noise pointing at dns_noise16/train"
        self.rng = np.random.default_rng()

    def __len__(self):
        return len(self.names)

    def _crop(self, n: int):
        if n <= self.seg:
            return 0, n
        start = int(self.rng.integers(0, n - self.seg + 1)) if self.train else 0
        return start, start + self.seg

    def _dns_noise(self, n: int) -> np.ndarray:
        path = self.dns[int(self.rng.integers(len(self.dns)))]
        info = sf.info(str(path))
        if info.frames > n:
            start = int(self.rng.integers(0, info.frames - n))
            x, _ = sf.read(str(path), start=start, frames=n, dtype="float32")
        else:
            x, _ = sf.read(str(path), dtype="float32")
            x = np.tile(x, int(np.ceil(n / max(len(x), 1))))[:n]
        return x if x.ndim == 1 else x.mean(1)

    def __getitem__(self, i):
        c = self.clean[i].astype(np.float32) / 32768
        y = self.noisy[i].astype(np.float32) / 32768
        n = min(len(c), len(y))
        a, b = self._crop(n)
        c, y = c[a:b], y[a:b]

        if self.train:
            u = self.rng.random()
            A = self.aug
            if u < A.p_clean:
                y = c.copy()
            elif u < A.p_clean + A.p_high_snr:
                y = _mix(c, y - c, self.rng.uniform(*A.high_snr))
            elif u < A.p_clean + A.p_high_snr + A.p_dns:
                y = _mix(c, self._dns_noise(len(c)), self.rng.uniform(*A.dns_snr))
            if A.p_band and self.rng.random() < A.p_band:
                seed = int(self.rng.integers(2**31))  # same filter for both signals
                c = band_edge(c, np.random.default_rng(seed))
                y = band_edge(y, np.random.default_rng(seed))
            if A.gain_db != (0.0, 0.0):
                g = 10 ** (self.rng.uniform(*A.gain_db) / 20)
                c, y = c * g, y * g
            peak = np.abs(y).max()
            if peak > 0.99:  # keep the pair consistent: scale both
                c, y = c * 0.99 / peak, y * 0.99 / peak

        pad = self.seg - len(c)
        if pad > 0:
            c = np.pad(c, (0, pad))
            y = np.pad(y, (0, pad))
        return torch.from_numpy(y.astype(np.float32)), torch.from_numpy(c.astype(np.float32))


def worker_init(worker_id: int):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % 2**32)
