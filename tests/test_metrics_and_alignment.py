"""Sanity tests that guard against the silent failures we hit in the
feasibility study (a 24 ms streaming delay turned SI-SDR from +18 dB into
-27 dB while PESQ still looked fine)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from denoise.audio import mix_at_snr  # noqa: E402
from denoise.baselines.wiener import wiener  # noqa: E402
from denoise.metrics import si_sdr, snr, stoi  # noqa: E402

FS = 16000
rng = np.random.default_rng(0)


def speechlike(sec=2.0):
    t = np.arange(int(sec * FS)) / FS
    env = (np.sin(2 * np.pi * 3 * t) > 0).astype(float)  # syllable-rate on/off
    x = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate([180, 360, 720, 1440], 1))
    return (0.3 * env * x).astype(np.float32)


def test_si_sdr_identity_and_scale_invariance():
    x = speechlike()
    assert si_sdr(x, x) > 80
    est = x + 0.1 * rng.standard_normal(len(x)).astype(np.float32)
    assert abs(si_sdr(x, 0.3 * est) - si_sdr(x, est)) < 1e-3


def test_mix_hits_requested_snr():
    x = speechlike()
    n = rng.standard_normal(3 * FS).astype(np.float32)
    for target in (-5, 0, 10, 20):
        assert abs(snr(x, mix_at_snr(x, n, target, rng)) - target) < 0.05


def test_misalignment_is_detected():
    """24 ms delay must wreck STOI/SI-SDR; this is why streaming output is re-aligned."""
    x = speechlike()
    delayed = np.concatenate([np.zeros(384, np.float32), x])[: len(x)]
    assert si_sdr(x, delayed) < 0
    assert stoi(x, delayed, FS) < stoi(x, x, FS) - 0.2


def test_wiener_improves_white_noise_snr():
    x = speechlike()
    noisy = mix_at_snr(x, rng.standard_normal(3 * FS).astype(np.float32), 0, rng)
    assert si_sdr(x, wiener(noisy)) > si_sdr(x, noisy) + 2


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "pretrained/dtln/model_1.onnx").exists(),
                    reason="run scripts/fetch_pretrained_dtln.sh first")
def test_dtln_streaming_is_sample_aligned():
    from scipy.signal import correlate

    from denoise.models.dtln_onnx import DTLNStreamer

    st = DTLNStreamer(Path(__file__).resolve().parents[1] / "pretrained/dtln")
    x = speechlike()
    y = st.enhance(x)
    assert len(y) == len(x)
    lag = correlate(y, x, "full").argmax() - (len(x) - 1)
    assert lag == 0
