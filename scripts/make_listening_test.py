"""Build the stimuli of the MUSHRA-style listening test.

For each selected scene (one noisy utterance) every system's output is
rendered, plus the clean signal twice: once as the labelled reference and
once hidden among the versions (listener screening, ITU-R BS.1534 style).
A 3.5 kHz low-pass copy of the clean signal is added as the standard low
anchor. Clips are loudness-equalised and encoded as small MP3s with anonymous ids.

    python scripts/make_listening_test.py \
        --set vbd:/content/work/vbd16/clean_testset_wav:/content/work/vbd16/noisy_testset_wav:4 \
        --set ood:/content/work/ood16/clean:/content/work/ood16/noisy:4 \
        --systems noisy wiener dtln_pretrained S3=runs/S3/onnx S5=runs/S5/onnx \
        --out listening_test

Writes
  out/clips/<id>.mp3     anonymous stimuli (published with the web page)
  out/manifest.json      scenes -> reference + shuffled clip ids (no system names)
  out/key.csv            clip id -> scene, system   (keep private; for analysis)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from denoise.audio import load  # noqa: E402
from denoise.metrics import snr  # noqa: E402
from evaluate import build_systems  # noqa: E402

FS = 16000
TARGET_DBFS = -26.0


def pick_scenes(clean_dir: Path, noisy_dir: Path, n: int, seed: int, lo_snr=-99.0, hi_snr=99.0,
                min_s=2.0, max_s=6.0):
    """n utterances spread evenly over the input-SNR range [lo_snr, hi_snr], mid-length only."""
    cand = []
    for cf in sorted(clean_dir.glob("*.wav")):
        c, y = load(cf), load(noisy_dir / cf.name)
        if not (min_s <= len(c) / FS <= max_s):
            continue
        v = snr(c, y)
        if lo_snr <= v <= hi_snr:
            cand.append((v, cf.name))
    cand.sort()
    if len(cand) <= n:
        return [name for _, name in cand]
    rng = np.random.default_rng(seed)
    edges = np.linspace(0, len(cand), n + 1).astype(int)
    return [cand[int(rng.integers(a, b))][1] for a, b in zip(edges[:-1], edges[1:])]


def level(x: np.ndarray) -> np.ndarray:
    """Equalise loudness: RMS over the louder half of 20 ms frames (speech-active proxy)."""
    f = 320
    fr = x[: len(x) // f * f].reshape(-1, f)
    e = (fr**2).mean(1)
    active = e[e >= np.median(e)]
    rms = np.sqrt(active.mean() + 1e-12)
    y = x * (10 ** (TARGET_DBFS / 20) / rms)
    peak = np.abs(y).max()
    return y * (0.98 / peak) if peak > 0.98 else y


def anchor_lp35(x: np.ndarray) -> np.ndarray:
    """ITU-R BS.1534 low anchor: the reference low-pass filtered at 3.5 kHz."""
    from scipy.signal import butter, sosfiltfilt

    return sosfiltfilt(butter(8, 3500, fs=FS, output="sos"), x).astype(np.float32)


def to_mp3(x: np.ndarray, path: Path):
    import soundfile as sf

    with tempfile.NamedTemporaryFile(suffix=".wav") as t:
        sf.write(t.name, x.astype(np.float32), FS, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", t.name, "-ac", "1",
                        "-b:a", "64k", str(path)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True,
                    metavar="NAME:CLEAN:NOISY:N[:MIN_SNR:MAX_SNR]")
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--dtln-dir", default="pretrained/dtln")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    systems = build_systems(a.systems, a.dtln_dir)
    clips_dir = a.out / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    scenes, key = [], []

    def clip_id(*parts):
        return hashlib.sha1("|".join(map(str, parts + (a.seed,))).encode()).hexdigest()[:10]

    for spec in a.set:
        parts = spec.split(":")
        name, cdir, ndir, n = parts[:4]
        lo, hi = (float(parts[4]), float(parts[5])) if len(parts) == 6 else (-99.0, 99.0)
        for f in pick_scenes(Path(cdir), Path(ndir), int(n), a.seed, lo, hi):
            clean, noisy = load(Path(cdir) / f), load(Path(ndir) / f)
            L = min(len(clean), len(noisy))
            clean, noisy = clean[:L], noisy[:L]
            sid = f"{name}-{Path(f).stem}"
            ref_id = clip_id(sid, "reference")
            to_mp3(level(clean), clips_dir / f"{ref_id}.mp3")
            versions = [("hidden_ref", clean), ("anchor_lp35", anchor_lp35(clean))] + \
                [(s, fn(noisy)[:L]) for s, fn in systems.items()]
            ids = []
            for s, y in versions:
                cid = clip_id(sid, s)
                to_mp3(level(y), clips_dir / f"{cid}.mp3")
                key.append({"clip": cid, "scene": sid, "set": name, "file": f,
                            "in_snr": round(snr(clean, noisy), 2), "system": s})
                ids.append(cid)
            rng.shuffle(ids)
            scenes.append({"id": sid, "ref": ref_id, "clips": ids})
            print(f"{sid}: {len(ids)} versions", flush=True)

    order = rng.permutation(len(scenes))
    all_ids = sorted(c for sc in scenes for c in sc["clips"] + [sc["ref"]])
    version = hashlib.sha1("|".join(all_ids).encode()).hexdigest()[:10]
    manifest = {"version": version, "scenes": [scenes[i] for i in order]}
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    with open(a.out / "key.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key[0].keys()))
        w.writeheader()
        w.writerows(key)
    size = sum(p.stat().st_size for p in clips_dir.glob("*.mp3"))
    print(f"{len(scenes)} scenes, {len(key) + len(scenes)} clips, {size / 1e6:.1f} MB -> {a.out}")


if __name__ == "__main__":
    main()
