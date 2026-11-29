"""Evaluate enhancement systems on paired clean/noisy WAV folders.

Example (VoiceBank-DEMAND test set):
    python scripts/evaluate.py \
        --clean data/vbd/clean_testset_wav --noisy data/vbd/noisy_testset_wav \
        --systems noisy wiener dtln_pretrained \
        --dtln-dir pretrained/dtln --out results/vbd_test

Writes per-file rows (rows.csv), a summary with input-SNR bins (summary.md)
and, if a DTLN system is included, per-frame latency stats (latency.json).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from denoise.audio import load  # noqa: E402
from denoise.baselines.wiener import wiener  # noqa: E402
from denoise.metrics import all_metrics, snr  # noqa: E402

SNR_BINS = [-np.inf, 0, 5, 10, 15, np.inf]
BIN_LABELS = ["<0", "0-5", "5-10", "10-15", ">15"]


def build_systems(names, dtln_dir, frame_times: dict | None = None):
    systems = {}
    for n in names:
        if n == "noisy":
            systems[n] = lambda x: x
        elif n == "wiener":
            systems[n] = wiener
        elif n == "dtln_pretrained" or "=" in n:
            # "dtln_pretrained" or "<label>=<onnx dir>" for our own exported models
            from denoise.models.dtln_onnx import DTLNStreamer

            label, path = (n, dtln_dir) if n == "dtln_pretrained" else n.split("=", 1)
            st = DTLNStreamer(path, threads=1)
            ft = None if frame_times is None else frame_times.setdefault(label, [])
            systems[label] = lambda x, st=st, ft=ft: st.enhance(x, ft)
        else:
            raise ValueError(f"unknown system {n}")
    return systems


# ---- per-process worker state (each process builds its own ONNX sessions)
_W = {}


def _init_worker(names, dtln_dir, noisy_dir, clean_through):
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _W.update(systems=build_systems(names, dtln_dir), noisy_dir=Path(noisy_dir),
              clean_through=clean_through)


def _eval_file(cf):
    cf = Path(cf)
    clean = load(cf)
    noisy = load(_W["noisy_dir"] / cf.name)
    n = min(len(clean), len(noisy))
    clean, noisy = clean[:n], noisy[:n]
    in_snr = snr(clean, noisy)
    rows = []
    for s, fn in _W["systems"].items():
        rows.append({"file": cf.name, "cond": "noisy", "in_snr": in_snr, "sys": s,
                     **all_metrics(clean, fn(noisy))})
        if _W["clean_through"] and s != "noisy":
            rows.append({"file": cf.name, "cond": "clean_through", "in_snr": np.inf,
                         "sys": s, **all_metrics(clean, fn(clean))})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True)
    ap.add_argument("--noisy", required=True)
    ap.add_argument("--systems", nargs="+", default=["noisy", "wiener"])
    ap.add_argument("--dtln-dir", default="pretrained/dtln")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--clean-through", action="store_true",
                    help="also feed clean speech to each system (distortion test)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1,
                    help="parallel worker processes for quality metrics")
    ap.add_argument("--latency-files", type=int, default=40,
                    help="files used for the single-process latency measurement")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.clean).glob("*.wav"))
    if a.limit:
        files = files[: a.limit]
    if not files:
        raise SystemExit(f"no .wav files in {a.clean} -- is the data prepared/unpacked?")

    # quality metrics: parallel over files
    init = (a.systems, a.dtln_dir, a.noisy, a.clean_through)
    rows = []
    if a.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(a.jobs, initializer=_init_worker, initargs=init) as ex:
            for i, r in enumerate(ex.map(_eval_file, map(str, files), chunksize=4)):
                rows += r
                if (i + 1) % 100 == 0:
                    print(f"{i + 1}/{len(files)}", file=sys.stderr)
    else:
        _init_worker(*init)
        for i, cf in enumerate(files):
            rows += _eval_file(cf)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(files)}", file=sys.stderr)

    # latency: separate single-process pass so parallel workers don't distort timings
    frame_times = {}
    streamers = [n for n in a.systems if n == "dtln_pretrained" or "=" in n]
    if streamers:
        lat_sys = build_systems(streamers, a.dtln_dir, frame_times)
        for cf in files[: a.latency_files]:
            x = load(Path(a.noisy) / cf.name)
            for fn in lat_sys.values():
                fn(x)
    systems = [n.split("=", 1)[0] for n in a.systems]

    with open(out / "rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    import pandas as pd

    df = pd.DataFrame(rows)
    nz = df[df.cond == "noisy"].copy()
    nz["bin"] = pd.cut(nz.in_snr, SNR_BINS, labels=BIN_LABELS)
    lines = ["## Mean metrics", "", nz.groupby("sys")[["pesq", "stoi", "estoi", "sisdr"]]
             .mean().round(3).to_markdown(), ""]
    base = nz[nz.sys == "noisy"].set_index("file")
    for s in systems:
        if s == "noisy":
            continue
        x = nz[nz.sys == s].set_index("file")
        d = pd.DataFrame({"bin": base.bin, "dPESQ": x.pesq - base.pesq,
                          "dSTOI": x.stoi - base.stoi, "dSISDR": x.sisdr - base.sisdr})
        g = d.groupby("bin", observed=True).mean().round(3)
        g["n"] = d.groupby("bin", observed=True).size()
        lines += [f"## {s}: improvement over noisy by input-SNR bin", "", g.to_markdown(), "",
                  f"files with negative dSI-SDR: {(d.dSISDR < 0).sum()} / {len(d)}", ""]
    if a.clean_through:
        ct = df[df.cond == "clean_through"]
        lines += ["## Clean-through (identity would be PESQ 4.64, STOI 1.0)", "",
                  ct.groupby("sys")[["pesq", "stoi", "sisdr"]].mean().round(3).to_markdown(), ""]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))

    if frame_times:
        budget = 128 / 16000 * 1000
        lat = {}
        for label, ft in frame_times.items():
            t = np.array(ft[50:]) * 1000
            lat[label] = {"mean_ms": float(t.mean()), "p99_ms": float(np.percentile(t, 99)),
                          "max_ms": float(t.max()), "budget_ms": budget,
                          "rtf": float(t.mean() / budget), "frames": int(len(t))}
        (out / "latency.json").write_text(json.dumps(lat, indent=1))
        print(json.dumps(lat, indent=1))


if __name__ == "__main__":
    main()
