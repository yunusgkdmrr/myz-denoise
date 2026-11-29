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

    def enhance(self, x: np.ndarray, frame_times: list | None = None) -> np.ndarray:
        BL, BS = self.BL, self.BS
        in1, in2 = self._zeros(self.s1), self._zeros(self.s2)
        # tail of 2*BL zeros so the last input samples are fully overlap-added
        xp = np.concatenate([np.zeros(BL - BS, np.float32), x.astype(np.float32),
                             np.zeros(2 * BL, np.float32)])
        out = np.zeros(len(xp), np.float32)
        ib = np.zeros(BL, np.float32)
        ob = np.zeros(BL, np.float32)
        for i in range((len(xp) - (BL - BS)) // BS):
            t0 = time.perf_counter()
            ib[:-BS] = ib[BS:]
            ib[-BS:] = xp[i * BS:(i + 1) * BS]
            F = np.fft.rfft(ib)
            mag = np.abs(F)
            in1[self.n1[0]] = mag.reshape(1, 1, -1).astype(np.float32)
            o1 = self.s1.run(None, in1)
            in1[self.n1[1]] = o1[1]
            blk = np.fft.irfft(mag * o1[0].squeeze() * np.exp(1j * np.angle(F))).astype(np.float32)
            in2[self.n2[0]] = blk.reshape(1, 1, -1)
            o2 = self.s2.run(None, in2)
            in2[self.n2[1]] = o2[1]
            ob[:-BS] = ob[BS:]
            ob[-BS:] = 0
            ob += o2[0].squeeze()
            out[i * BS:(i + 1) * BS] = ob[:BS]
            if frame_times is not None:
                frame_times.append(time.perf_counter() - t0)
        start = 2 * (BL - BS)  # input pre-padding + algorithmic delay
        return out[start:start + len(x)]
