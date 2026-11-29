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
