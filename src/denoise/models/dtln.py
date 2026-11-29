"""PyTorch re-implementation of DTLN (Westhausen & Meyer, INTERSPEECH 2020).

Mirrors the authors' Keras "DTLN norm" model (breizhn/DTLN, DTLN_model.py):

  stage 1  frames(512, hop 128) -> rFFT -> |X| -> log + instant layer norm
           -> 2x LSTM(128) -> Dense(257) -> sigmoid mask on |X|
           -> iFFT with the noisy phase                        (STFT domain)
  stage 2  Conv1x1(512->256, no bias) -> instant layer norm
           -> 2x LSTM(128) -> Dense(256) -> sigmoid mask
           -> Conv1x1(256->512, no bias) -> overlap-add         (learned domain)

No analysis window, as in the original. Fully causal: every frame depends
only on past frames, so the same weights run offline (whole clip) or
streaming (one 8 ms frame at a time with carried LSTM states).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DTLNConfig:
    block_len: int = 512
    block_shift: int = 128
    units: int = 128
    layers: int = 2
    encoder_size: int = 256
    dropout: float = 0.25
    norm_stft: bool = True


class InstantLayerNorm(nn.Module):
    """Per-frame normalisation over the feature axis (Luo & Mesgarani)."""

    def __init__(self, dim: int, eps: float = 1e-7):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = ((x - mean) ** 2).mean(-1, keepdim=True)
        return (x - mean) / torch.sqrt(var + self.eps) * self.gamma + self.beta


class SeparationKernel(nn.Module):
    """Stacked LSTMs + Dense + sigmoid -> mask. Keeps explicit (h, c) states."""

    def __init__(self, in_dim, mask_dim, units, layers, dropout):
        super().__init__()
        self.lstms = nn.ModuleList(
            [nn.LSTM(in_dim if i == 0 else units, units, batch_first=True) for i in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.dense = nn.Linear(units, mask_dim)

    def forward(self, x, states=None):
        """x: (B, T, F). states: list of (h, c) per layer or None. Returns mask, new states."""
        new_states = []
        for i, lstm in enumerate(self.lstms):
            x, st = lstm(x, None if states is None else states[i])
            new_states.append(st)
            if i < len(self.lstms) - 1:
                x = self.drop(x)
        return torch.sigmoid(self.dense(x)), new_states


class DTLN(nn.Module):
    def __init__(self, cfg: DTLNConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or DTLNConfig()
        nbin = cfg.block_len // 2 + 1
        self.norm1 = InstantLayerNorm(nbin) if cfg.norm_stft else None
        self.sep1 = SeparationKernel(nbin, nbin, cfg.units, cfg.layers, cfg.dropout)
        self.encoder = nn.Linear(cfg.block_len, cfg.encoder_size, bias=False)
        self.norm2 = InstantLayerNorm(cfg.encoder_size)
        self.sep2 = SeparationKernel(cfg.encoder_size, cfg.encoder_size, cfg.units, cfg.layers,
                                     cfg.dropout)
        self.decoder = nn.Linear(cfg.encoder_size, cfg.block_len, bias=False)

    # ---------------------------------------------------------------- stages
    def stage1(self, mag, states=None):
        feat = self.norm1(torch.log(mag + 1e-7)) if self.norm1 is not None else mag
        return self.sep1(feat, states)

    def stage2(self, frames, states=None):
        enc = self.encoder(frames)
        mask, states = self.sep2(self.norm2(enc), states)
        return self.decoder(enc * mask), states

    # ---------------------------------------------------------------- offline
    def frame(self, x):
        return x.unfold(-1, self.cfg.block_len, self.cfg.block_shift)  # (B, T, L)

    def overlap_add(self, frames):
        B, T, L = frames.shape
        hop = self.cfg.block_shift
        out = F.fold(frames.transpose(1, 2), output_size=(1, (T - 1) * hop + L),
                     kernel_size=(1, L), stride=(1, hop))
        return out.reshape(B, -1)

    def forward(self, x):
        """x: (B, N) waveform at 16 kHz -> (B, N') enhanced, N' = (T-1)*hop + block_len <= N."""
        frames = self.frame(x)
        spec = torch.fft.rfft(frames)
        mag, phase = spec.abs(), torch.angle(spec)
        mask1, _ = self.stage1(mag)
        est1 = torch.fft.irfft(torch.polar(mag * mask1, phase), n=self.cfg.block_len)
        out_frames, _ = self.stage2(est1)
        return self.overlap_add(out_frames)

    @torch.no_grad()
    def enhance(self, x: torch.Tensor) -> torch.Tensor:
        """Offline inference on a 1-D clip; zero-pads so the output length equals the input."""
        L, hop = self.cfg.block_len, self.cfg.block_shift
        n = x.shape[-1]
        pad_end = L + (-(n + L) % hop)  # tail so the last samples are fully covered
        y = self.forward(F.pad(x.reshape(1, -1), (0, pad_end)))
        return y[0, :n]


def negative_snr_loss(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Original DTLN cost: -10 log10( mean(s^2) / mean((s - s_hat)^2) ), averaged over batch."""
    n = min(est.shape[-1], ref.shape[-1])
    est, ref = est[..., :n], ref[..., :n]
    snr = ref.pow(2).mean(-1) / ((ref - est).pow(2).mean(-1) + eps)
    return (-10 * torch.log10(snr + eps)).mean()


def capped_snr_loss(est: torch.Tensor, ref: torch.Tensor, max_snr_db: float = 30.0,
                    eps: float = 1e-8) -> torch.Tensor:
    """Negative SNR with a soft ceiling (Wisdom et al., MixIT, 2020):

        -10 log10( |s|^2 / (|s - s_hat|^2 + tau |s|^2) ),  tau = 10^(-max_snr_db / 10)

    The plain SNR loss is unbounded below, so near-identity examples (clean
    input, high SNR) can reach -40 dB and dominate the batch mean; the
    ceiling stops rewarding them beyond max_snr_db.
    """
    n = min(est.shape[-1], ref.shape[-1])
    est, ref = est[..., :n], ref[..., :n]
    tau = 10 ** (-max_snr_db / 10)
    num = ref.pow(2).sum(-1)
    den = (ref - est).pow(2).sum(-1) + tau * num + eps
    return (-10 * torch.log10(num / den + eps)).mean()


def neg_si_sdr_loss(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    n = min(est.shape[-1], ref.shape[-1])
    est, ref = est[..., :n], ref[..., :n]
    est = est - est.mean(-1, keepdim=True)
    ref = ref - ref.mean(-1, keepdim=True)
    alpha = (est * ref).sum(-1, keepdim=True) / (ref.pow(2).sum(-1, keepdim=True) + eps)
    t = alpha * ref
    return (-10 * torch.log10(t.pow(2).sum(-1) / ((t - est).pow(2).sum(-1) + eps) + eps)).mean()


# -------------------------------------------------------------------- streaming / export
def _states_to_tensor(states):
    """list[(h(1,B,U), c(1,B,U))] -> (B, layers, U, 2), the original ONNX layout."""
    return torch.stack([torch.stack([h[0], c[0]], -1) for h, c in states], 1)


def _tensor_to_states(t):
    return [(t[:, i, :, 0].unsqueeze(0).contiguous(), t[:, i, :, 1].unsqueeze(0).contiguous())
            for i in range(t.shape[1])]


class Stage1Step(nn.Module):
    """(mag (1,1,257), states (1,L,U,2)) -> (mask (1,1,257), states). Same I/O as the authors' model_1.onnx."""

    def __init__(self, m: DTLN):
        super().__init__()
        self.m = m

    def forward(self, mag, states):
        mask, st = self.m.stage1(mag, _tensor_to_states(states))
        return mask, _states_to_tensor(st)


class Stage2Step(nn.Module):
    """(frame (1,1,512), states) -> (out frame (1,1,512), states). Same I/O as model_2.onnx."""

    def __init__(self, m: DTLN):
        super().__init__()
        self.m = m

    def forward(self, frame, states):
        out, st = self.m.stage2(frame, _tensor_to_states(states))
        return out, _states_to_tensor(st)


def export_onnx(model: DTLN, out_dir, opset: int = 17):
    """Write model_1.onnx / model_2.onnx usable by denoise.models.dtln_onnx.DTLNStreamer."""
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # wrappers must be in eval mode too: a wrapper left in training mode makes the
    # legacy exporter bake *active* dropout into the graph (caught by tests/test_dtln.py)
    model = model.eval().cpu()
    c = model.cfg
    st = torch.zeros(1, c.layers, c.units, 2)
    with torch.no_grad():
        torch.onnx.export(Stage1Step(model).eval(), (torch.rand(1, 1, c.block_len // 2 + 1), st),
                          str(out / "model_1.onnx"), input_names=["mag", "states_in"],
                          output_names=["mask", "states_out"], opset_version=opset, dynamo=False)
        torch.onnx.export(Stage2Step(model).eval(), (torch.randn(1, 1, c.block_len), st),
                          str(out / "model_2.onnx"), input_names=["frame", "states_in"],
                          output_names=["frame_out", "states_out"], opset_version=opset,
                          dynamo=False)
    return out


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
