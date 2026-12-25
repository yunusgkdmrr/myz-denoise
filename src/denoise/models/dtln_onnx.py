"""Frame-by-frame (streaming) inference for DTLN exported as two ONNX models.

Used for two things:
  * the external reference: the authors' pretrained DTLN (trained on 500 h of
    DNS-Challenge data, https://github.com/breizhn/DTLN, MIT license);
  * later, our own PyTorch DTLN exported to the same two-stage ONNX layout.

The streaming loop has an algorithmic delay of (block_len - block_shift)
samples = 384 samples = 24 ms. `enhance` compensates it so the output is
sample-aligned with the input (see tests/test_alignment.py).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np


class DTLNStreamer:
    def __init__(self, model_dir: str | Path, block_len: int = 512, block_shift: int = 128,
                 threads: int = 1):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        d = Path(model_dir)
        prov = ["CPUExecutionProvider"]
        self.s1 = ort.InferenceSession(str(d / "model_1.onnx"), so, providers=prov)
        self.s2 = ort.InferenceSession(str(d / "model_2.onnx"), so, providers=prov)
        self.n1 = [i.name for i in self.s1.get_inputs()]
        self.n2 = [i.name for i in self.s2.get_inputs()]
        self.BL, self.BS = block_len, block_shift

    @staticmethod
    def _zeros(sess):
        return {i.name: np.zeros([d if isinstance(d, int) else 1 for d in i.shape], np.float32)
                for i in sess.get_inputs()}

    @property
    def delay(self) -> int:
        return self.BL - self.BS

    def reset(self):
        """Clear LSTM states and buffers (start of a new stream)."""
        self._in1, self._in2 = self._zeros(self.s1), self._zeros(self.s2)
        self._ib = np.zeros(self.BL, np.float32)
        self._ob = np.zeros(self.BL, np.float32)

    def process_block(self, block: np.ndarray) -> np.ndarray:
        """Real-time step: take block_shift (128) new samples, return 128 enhanced samples.
        The output lags the input by `delay` (384 samples = 24 ms). Call reset() first."""
        BL, BS = self.BL, self.BS
        ib, ob, in1, in2 = self._ib, self._ob, self._in1, self._in2
        ib[:-BS] = ib[BS:]
        ib[-BS:] = block
        F = np.fft.rfft(ib)
        mag = np.abs(F)
        in1[self.n1[0]] = mag.reshape(1, 1, -1).astype(np.float32)
        o1 = self.s1.run(None, in1)
        in1[self.n1[1]] = o1[1]
        est = np.fft.irfft(mag * o1[0].squeeze() * np.exp(1j * np.angle(F))).astype(np.float32)
        in2[self.n2[0]] = est.reshape(1, 1, -1)
        o2 = self.s2.run(None, in2)
        in2[self.n2[1]] = o2[1]
        ob[:-BS] = ob[BS:]
        ob[-BS:] = 0
        ob += o2[0].squeeze()
        return ob[:BS].copy()

    def enhance(self, x: np.ndarray, frame_times: list | None = None) -> np.ndarray:
        """Offline use of the exact real-time path; output is re-aligned to the input."""
        BL, BS = self.BL, self.BS
        self.reset()
        # tail of 2*BL zeros so the last input samples are fully overlap-added
        xp = np.concatenate([np.zeros(BL - BS, np.float32), x.astype(np.float32),
                             np.zeros(2 * BL, np.float32)])
        out = np.zeros(len(xp), np.float32)
        for i in range((len(xp) - (BL - BS)) // BS):
            t0 = time.perf_counter()
            out[i * BS:(i + 1) * BS] = self.process_block(xp[i * BS:(i + 1) * BS])
            if frame_times is not None:
                frame_times.append(time.perf_counter() - t0)
        start = 2 * (BL - BS)  # input pre-padding + algorithmic delay
        return out[start:start + len(x)]
