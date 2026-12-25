"""Real-time noise suppression demo: microphone -> DTLN (ONNX) -> headphones.

Runs the exact streaming code that produced the reported results
(DTLNStreamer.process_block, 8 ms blocks, 24 ms algorithmic delay).

    pip install sounddevice soundfile numpy scipy onnxruntime
    python scripts/live_demo.py --model models/S5cap
    python scripts/live_demo.py --model models/S5cap --add-noise noise.wav --snr 0 --record demo

Keys while running (type the letter, then Enter):
    d  toggle denoising on/off (A/B comparison for the audience)
    n  toggle the added noise on/off (only with --add-noise)
    q  quit

--add-noise mixes a noise recording into the microphone signal digitally, so the
demo works in a quiet room. --record writes <prefix>_input.wav and
<prefix>_output.wav (what went in, what you heard) for the video.
--file runs the same block-by-block loop on a WAV file instead of the microphone.
USE HEADPHONES: speakers feed the output back into the microphone.
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from denoise.audio import load  # noqa: E402
from denoise.models.dtln_onnx import DTLNStreamer  # noqa: E402

FS = 16000
BS = 128  # 8 ms block


class Engine:
    """Block processor shared by the microphone callback and the file mode."""

    def __init__(self, model_dir, noise=None, snr_db=0.0):
        self.st = DTLNStreamer(model_dir, threads=1)
        self.st.reset()
        self.denoise = True
        self.noise = noise
        self.noise_on = noise is not None
        self.noise_pos = 0
        self.noise_gain = None
        self.snr_db = snr_db
        self.speech_pow = 1e-4  # running estimate of microphone level
        self.times = []
        self.rec_in, self.rec_out = [], []

    def _next_noise(self, n):
        idx = (self.noise_pos + np.arange(n)) % len(self.noise)
        self.noise_pos = (self.noise_pos + n) % len(self.noise)
        return self.noise[idx]

    def step(self, x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float32)
        if self.noise is not None:
            # track speech level (louder blocks only) and scale noise to the target SNR
            p = float(np.mean(x ** 2))
            if p > 0.5 * self.speech_pow:
                self.speech_pow = 0.98 * self.speech_pow + 0.02 * p
            if self.noise_on:
                nz = self._next_noise(len(x))
                g = np.sqrt(self.speech_pow / (np.mean(self.noise ** 2) + 1e-12)
                            / 10 ** (self.snr_db / 10))
                x = x + g * nz
        t0 = time.perf_counter()
        y = self.st.process_block(x)  # always run, so states stay continuous
        self.times.append(time.perf_counter() - t0)
        out = y if self.denoise else x
        self.rec_in.append(x.copy())
        self.rec_out.append(out.copy())
        return np.clip(out, -1, 1)

    def stats(self) -> str:
        t = np.array(self.times[-2000:]) * 1000
        if len(t) < 10:
            return ""
        return (f"frame time mean {t.mean():.2f} ms, p99 {np.percentile(t, 99):.2f} ms "
                f"(budget 8 ms, RTF {t.mean() / 8:.3f})")


def save_recordings(eng: Engine, prefix: str):
    import soundfile as sf

    if not eng.rec_in:
        return
    sf.write(f"{prefix}_input.wav", np.concatenate(eng.rec_in), FS)
    sf.write(f"{prefix}_output.wav", np.concatenate(eng.rec_out), FS)
    print(f"saved {prefix}_input.wav and {prefix}_output.wav")


def run_file(eng: Engine, path: str, out_path: str):
    import soundfile as sf

    x = load(path)
    x = np.concatenate([x, np.zeros(-len(x) % BS, np.float32)])
    y = np.concatenate([eng.step(x[i:i + BS]) for i in range(0, len(x), BS)])
    sf.write(out_path, y, FS)
    print(f"{path} -> {out_path} ({len(x) / FS:.1f} s). {eng.stats()}")


def run_live(eng: Engine, device=None):
    import sounddevice as sd

    status_q: queue.Queue = queue.Queue()

    def callback(indata, outdata, frames, t, status):
        if status:
            status_q.put(str(status))
        outdata[:, 0] = eng.step(indata[:, 0])

    def keys():
        for line in sys.stdin:
            c = line.strip().lower()
            if c == "d":
                eng.denoise = not eng.denoise
            elif c == "n" and eng.noise is not None:
                eng.noise_on = not eng.noise_on
            elif c == "q":
                status_q.put("quit")
                return

    print(__doc__.split("Keys")[1].split("--add-noise")[0])
    threading.Thread(target=keys, daemon=True).start()
    with sd.Stream(samplerate=FS, blocksize=BS, channels=1, dtype="float32",
                   latency="low", callback=callback, device=device):
        last = 0.0
        while True:
            try:
                msg = status_q.get(timeout=0.5)
                if msg == "quit":
                    break
                print("audio:", msg)
            except queue.Empty:
                pass
            if time.time() - last > 2:
                last = time.time()
                mode = "DENOISE ON " if eng.denoise else "denoise OFF"
                nz = ("" if eng.noise is None else
                      f" | added noise {'ON' if eng.noise_on else 'off'} at {eng.snr_db:+.0f} dB")
                print(f"[{mode}{nz}] {eng.stats()}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/S5cap", help="folder with model_1.onnx, model_2.onnx")
    ap.add_argument("--add-noise", help="WAV file mixed into the microphone signal")
    ap.add_argument("--snr", type=float, default=0.0, help="SNR of the added noise (dB)")
    ap.add_argument("--record", help="prefix for <prefix>_input.wav / _output.wav")
    ap.add_argument("--file", help="process this WAV file instead of the microphone")
    ap.add_argument("--out", default="denoised.wav", help="output for --file")
    ap.add_argument("--device", default=None, help="sounddevice device id or name")
    ap.add_argument("--list-devices", action="store_true")
    a = ap.parse_args()

    if a.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return
    noise = load(a.add_noise) if a.add_noise else None
    eng = Engine(a.model, noise, a.snr)
    try:
        if a.file:
            run_file(eng, a.file, a.out)
        else:
            run_live(eng, a.device)
    except KeyboardInterrupt:
        pass
    finally:
        print(eng.stats())
        if a.record:
            save_recordings(eng, a.record)


if __name__ == "__main__":
    main()
