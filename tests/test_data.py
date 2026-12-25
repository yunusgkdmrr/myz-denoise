"""Augmentations do what the ablation table claims they do."""
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from denoise.data import AugConfig, VBPairs  # noqa: E402
from denoise.metrics import snr  # noqa: E402

FS = 16000


def make_vbd(root: Path, n=6, sec=1.5):
    rng = np.random.default_rng(0)
    t = np.arange(int(sec * FS)) / FS
    rows = []
    for k in ("clean", "noisy"):
        (root / f"{k}_trainset_wav").mkdir(parents=True)
    for i in range(n):
        name = f"p300_{i:03d}.wav"
        c = (0.3 * np.sin(2 * np.pi * 200 * t) * (np.sin(2 * np.pi * 3 * t) > 0)).astype(np.float32)
        y = c + 0.1 * rng.standard_normal(len(c)).astype(np.float32)  # ~5 dB
        sf.write(root / "clean_trainset_wav" / name, c, FS, subtype="PCM_16")
        sf.write(root / "noisy_trainset_wav" / name, y, FS, subtype="PCM_16")
        rows.append({"file": name, "speaker": "p300", "split": "train"})
    with open(root / "train_val_split.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "speaker", "split"])
        w.writeheader()
        w.writerows(rows)


def test_plain_pairs_and_padding(tmp_path):
    make_vbd(tmp_path)
    ds = VBPairs(tmp_path, seg_sec=2.0, aug=AugConfig())
    y, c = ds[0]
    assert y.shape == c.shape == (2 * FS,)       # padded to segment
    assert abs(snr(c.numpy()[:FS], y.numpy()[:FS]) - 5) < 1.5


def test_clean_through_augmentation(tmp_path):
    make_vbd(tmp_path)
    ds = VBPairs(tmp_path, seg_sec=1.0, aug=AugConfig(p_clean=1.0))
    y, c = ds[0]
    assert np.allclose(y.numpy(), c.numpy())


def test_high_snr_remix_hits_range(tmp_path):
    make_vbd(tmp_path)
    ds = VBPairs(tmp_path, seg_sec=1.0, aug=AugConfig(p_high_snr=1.0))
    vals = [snr(*(t.numpy() for t in ds[i % len(ds)][::-1])) for i in range(30)]
    assert 14.5 < min(vals) and max(vals) < 25.5


def test_dns_noise_replacement(tmp_path):
    make_vbd(tmp_path / "vbd16")
    nd = tmp_path / "noise"
    nd.mkdir()
    sf.write(nd / "n.wav", np.random.default_rng(1).standard_normal(3 * FS).astype(np.float32) * 0.2,
             FS)
    ds = VBPairs(tmp_path / "vbd16", seg_sec=1.0, aug=AugConfig(p_dns=1.0, dns_snr=(0.0, 0.0)),
                 dns_noise_dir=nd)
    y, c = ds[0]
    assert abs(snr(c.numpy(), y.numpy())) < 0.3   # mixed at exactly 0 dB


def test_band_edge_filter_is_linear_aligned_and_touches_only_the_top_band():
    from denoise.data import band_edge
    rng = np.random.default_rng(1)
    x = rng.standard_normal(4 * FS).astype(np.float32) * 0.1
    n = rng.standard_normal(4 * FS).astype(np.float32) * 0.05
    for how in ("lowpass", "reresample", "alias"):
        for seed in range(5):
            f = lambda z: band_edge(z, np.random.default_rng(seed), how)
            fx = f(x)
            assert fx.shape == x.shape
            assert np.allclose(f(x + n), fx + f(n), atol=1e-5)          # same linear filter
            X, F = np.abs(np.fft.rfft(x)), np.abs(np.fft.rfft(fx))
            k = np.fft.rfftfreq(len(x), 1 / FS)
            low = k < 5000
            assert np.median(F[low] / X[low]) > 0.97                     # speech band kept
            assert np.corrcoef(x, fx)[0, 1] > 0.9                        # no time shift
            top = k > 7800
            change_db = 10 * np.log10((F[top] ** 2).sum() / (X[top] ** 2).sum())
            assert abs(change_db) > 1.0                                  # edge changed


def test_s6_applies_identical_filter_to_clean_and_noisy(tmp_path):
    from denoise.data import band_edge
    make_vbd(tmp_path)
    ds = VBPairs(tmp_path, seg_sec=1.0, aug=AugConfig(p_band=1.0))
    raw_c = sf.read(tmp_path / "clean_trainset_wav" / ds.names[0], dtype="float32")[0]
    raw_y = sf.read(tmp_path / "noisy_trainset_wav" / ds.names[0], dtype="float32")[0]
    for trial in range(6):
        ds.rng, mirror = np.random.default_rng(trial), np.random.default_rng(trial)
        y, c = (t.numpy() for t in ds[0])
        a = int(mirror.integers(0, len(raw_c) - FS + 1))   # crop
        mirror.random(); mirror.random()                   # aug choice, p_band draw
        seed = int(mirror.integers(2**31))
        want_c = band_edge(raw_c[a:a + FS], np.random.default_rng(seed))
        want_y = band_edge(raw_y[a:a + FS], np.random.default_rng(seed))
        assert np.allclose(c, want_c, atol=1e-6) and np.allclose(y, want_y, atol=1e-6)
