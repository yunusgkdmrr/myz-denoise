"""INT8 dynamic quantization of a streaming DTLN model, and what it costs.

    python scripts/quantize.py --model models/S5cap --out models/S5cap_int8 \
        --vbd48 <folder with clean_testset_wav/ and noisy_testset_wav/ at 48 kHz> \
        --report results/quantization

Weights of the LSTM and dense layers are stored as int8 (activations stay float and are
quantized on the fly). Quality is measured on VoiceBank-DEMAND test pairs resampled
48 -> 16 kHz with soxr (the resampler of our training data; see
results/report/resampler_sensitivity.md), speed with single-threaded ONNX Runtime.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from denoise.metrics import all_metrics  # noqa: E402
from denoise.models.dtln_onnx import DTLNStreamer  # noqa: E402


SCHEMES = {  # name -> (op types quantized, per-channel weights, which models, nodes kept FP32)
    "all": (None, False, (1, 2)),
    "lstm_masks": (["LSTM", "MatMul"], True, (1, 2), ["/encoder/MatMul", "/decoder/MatMul"]),
    "all_perchannel": (None, True, (1, 2)),
    "matmul_only": (["MatMul"], True, (1, 2)),
    "lstm_only": (["LSTM"], False, (1, 2)),
    "stage2_only": (None, False, (2,)),
}


def quantize(src: Path, dst: Path, scheme: str = "all"):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    ops, per_channel, which, *rest = SCHEMES[scheme]
    keep = rest[0] if rest else None
    dst.mkdir(parents=True, exist_ok=True)
    for k in (1, 2):
        f = f"model_{k}.onnx"
        if k in which:
            quantize_dynamic(str(src / f), str(dst / f), weight_type=QuantType.QInt8,
                             op_types_to_quantize=ops, per_channel=per_channel,
                             nodes_to_exclude=keep)
        else:
            shutil.copy(src / f, dst / f)
    if (src / "config.json").exists():
        shutil.copy(src / "config.json", dst / "config.json")


def load48(path: Path) -> np.ndarray:
    import soxr
    x, sr = sf.read(str(path), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    return soxr.resample(x, sr, 16000, quality="HQ").astype(np.float32) if sr != 16000 else x


def size_kb(d: Path) -> float:
    return sum((d / f).stat().st_size for f in ("model_1.onnx", "model_2.onnx")) / 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vbd48", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--scheme", choices=list(SCHEMES), default="all")
    a = ap.parse_args()

    quantize(a.model, a.out, a.scheme)
    files = sorted((a.vbd48 / "clean_testset_wav").glob("*.wav"))
    if a.limit:
        files = files[:a.limit]
    assert files, f"no wav files in {a.vbd48 / 'clean_testset_wav'}"
    systems = {"fp32": DTLNStreamer(a.model), "int8": DTLNStreamer(a.out)}
    rows, times = [], {k: [] for k in systems}
    for f in files:
        c = load48(f)
        y = load48(a.vbd48 / "noisy_testset_wav" / f.name)
        outs = {}
        for k, st in systems.items():
            ft: list = []
            outs[k] = st.enhance(y, ft)
            times[k] += ft
            rows.append({"file": f.name, "sys": k, **all_metrics(c, outs[k])})
        rows.append({"file": f.name, "sys": "noisy", **all_metrics(c, y)})
        d = outs["int8"] - outs["fp32"]
        rows[-2]["diff_snr_db"] = float(10 * np.log10(np.sum(outs["fp32"] ** 2) / (np.sum(d ** 2) + 1e-12)))

    import pandas as pd
    df = pd.DataFrame(rows)
    a.report.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.report / "rows.csv", index=False)
    mets = [m for m in ("pesq", "stoi", "estoi", "si_sdr", "sisdr") if m in df.columns]
    fp = df[df.sys == "fp32"].set_index("file")
    q = df[df.sys == "int8"].set_index("file")
    summary = {"n_files": len(files), "model": str(a.model),
               "size_kb": {"fp32": size_kb(a.model), "int8": size_kb(a.out)},
               "ms_per_frame_mean": {k: 1000 * float(np.mean(v)) for k, v in times.items()},
               "ms_per_frame_p99": {k: 1000 * float(np.percentile(v, 99)) for k, v in times.items()},
               "int8_vs_fp32_output_snr_db_median": float(q["diff_snr_db"].median())}
    summary["scheme"] = a.scheme
    lines = [f"# INT8 dynamic quantization of `{a.model}` (scheme `{a.scheme}`)", "",
             f"{len(files)} VoiceBank-DEMAND test pairs (48 kHz originals, soxr to 16 kHz). "
             "Single-threaded ONNX Runtime on the cloud workspace CPU.", "",
             "| | FP32 | INT8 | Δ (INT8 − FP32) |", "|---|---|---|---|",
             f"| size (both ONNX files) | {summary['size_kb']['fp32']:.0f} kB | {summary['size_kb']['int8']:.0f} kB | "
             f"{100 * (summary['size_kb']['int8'] / summary['size_kb']['fp32'] - 1):+.0f}% |",
             f"| time per 8 ms frame (mean) | {summary['ms_per_frame_mean']['fp32']:.3f} ms | "
             f"{summary['ms_per_frame_mean']['int8']:.3f} ms | "
             f"{100 * (summary['ms_per_frame_mean']['int8'] / summary['ms_per_frame_mean']['fp32'] - 1):+.0f}% |",
             f"| time per frame (p99) | {summary['ms_per_frame_p99']['fp32']:.3f} ms | "
             f"{summary['ms_per_frame_p99']['int8']:.3f} ms | |"]
    rng = np.random.default_rng(0)
    for m in mets:
        dd = (q[m] - fp[m]).dropna().to_numpy()
        boot = [rng.choice(dd, len(dd)).mean() for _ in range(2000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        summary[m] = {"fp32": float(fp[m].mean()), "int8": float(q[m].mean()),
                      "delta_mean": float(dd.mean()), "delta_ci": [float(lo), float(hi)],
                      "noisy": float(df[df.sys == "noisy"][m].mean())}
        lines.append(f"| {m.upper().replace('_', '-')} (noisy {summary[m]['noisy']:.3f}) | {fp[m].mean():.3f} | "
                     f"{q[m].mean():.3f} | {dd.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] |")
    lines += ["", f"Median SNR of the INT8 output against the FP32 output: "
              f"{summary['int8_vs_fp32_output_snr_db_median']:.1f} dB.", ""]
    (a.report / "summary.md").write_text("\n".join(lines))
    (a.report / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
