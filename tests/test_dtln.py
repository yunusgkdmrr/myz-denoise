"""DTLN correctness: size, causality, streaming == offline, ONNX == PyTorch, it can learn."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from denoise.models.dtln import (DTLN, Stage1Step, Stage2Step, capped_snr_loss,  # noqa: E402
                                 count_params, negative_snr_loss)

torch.manual_seed(0)
FS = 16000


def test_size_and_shape():
    m = DTLN()
    assert count_params(m) < 1_000_000
    y = m(torch.randn(3, FS))
    T = (FS - 512) // 128 + 1
    assert y.shape == (3, (T - 1) * 128 + 512)


def test_causal():
    """Changing the future must not change the past."""
    m = DTLN().eval()
    x = torch.randn(1, FS)
    x2 = x.clone()
    x2[:, 8000:] = torch.randn(1, FS - 8000)
    with torch.no_grad():
        y, y2 = m(x), m(x2)
    # samples whose frames lie entirely before 8000 are untouched
    assert torch.allclose(y[:, :8000 - 512], y2[:, :8000 - 512], atol=1e-6)


def test_streaming_equals_offline():
    m = DTLN().eval()
    x = torch.randn(1, FS // 2)
    s1, s2 = Stage1Step(m), Stage2Step(m)
    c = m.cfg
    st1 = torch.zeros(1, c.layers, c.units, 2)
    st2 = torch.zeros(1, c.layers, c.units, 2)
    outs = []
    with torch.no_grad():
        y_off = m(x)
        for fr in m.frame(x)[0]:
            spec = torch.fft.rfft(fr)
            mask, st1 = s1(spec.abs().view(1, 1, -1), st1)
            est = torch.fft.irfft(torch.polar(spec.abs() * mask.view(-1), torch.angle(spec)), n=512)
            o, st2 = s2(est.view(1, 1, -1), st2)
            outs.append(o.view(-1))
        y_str = m.overlap_add(torch.stack(outs)[None])
    assert torch.allclose(y_off, y_str, atol=1e-5)


def test_enhance_keeps_length():
    m = DTLN().eval()
    for n in (1000, 16000, 16001, 23456):
        assert m.enhance(torch.randn(n)).shape[-1] == n


def test_onnx_streamer_matches_pytorch(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from denoise.models.dtln import export_onnx
    from denoise.models.dtln_onnx import DTLNStreamer

    m = DTLN().eval()
    export_onnx(m, tmp_path)
    x = (0.1 * torch.randn(FS)).numpy().astype(np.float32)
    y_onnx = DTLNStreamer(tmp_path).enhance(x)
    assert y_onnx.shape == x.shape
    # The streamer starts from 768 samples of zero history (384 buffer + 384 pad) and
    # compensates the 24 ms delay, so it must equal the offline model run on the same
    # zero-prefixed input, sample by sample, over the WHOLE clip (tail included).
    h = 2 * (m.cfg.block_len - m.cfg.block_shift)
    xp = np.concatenate([np.zeros(h, np.float32), x, np.zeros(2 * m.cfg.block_len, np.float32)])
    with torch.no_grad():
        y_off = m(torch.from_numpy(xp)[None])[0].numpy()[h:h + len(x)]
    err = np.abs(y_onnx - y_off).max()
    assert err < 1e-4, err


def test_can_overfit_a_tiny_batch():
    """Loss must fall clearly within a few dozen steps -- catches wiring bugs."""
    g = torch.Generator().manual_seed(1)
    t = torch.arange(FS) / FS
    clean = torch.stack([0.3 * torch.sin(2 * np.pi * f * t) * (torch.sin(2 * np.pi * 3 * t) > 0)
                         for f in (220, 330, 440, 550)])
    noisy = clean + 0.1 * torch.randn(clean.shape, generator=g)
    m = DTLN()
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    first = None
    for step in range(60):
        loss = negative_snr_loss(m(noisy), clean)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 3.0)
        opt.step()
        first = loss.item() if first is None else first
    assert loss.item() < first - 5, (first, loss.item())


def test_capped_snr_loss_is_bounded_and_matches_plain_at_low_snr():
    ref = torch.randn(4, FS)
    perfect = capped_snr_loss(ref.clone(), ref, 30.0)
    assert abs(perfect.item() + 30.0) < 0.01            # ceiling at -30 dB
    noisy = ref + 0.3 * torch.randn_like(ref)          # ~10 dB
    assert abs(capped_snr_loss(noisy, ref).item() - negative_snr_loss(noisy, ref).item()) < 0.5
