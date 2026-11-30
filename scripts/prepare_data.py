"""Download and prepare all datasets at 16 kHz mono (PCM16).

Designed for Colab: work happens on the fast local disk (--work, default
/content/work) and only a few large .tar files are written to Google Drive
(--store), because writing thousands of small files to Drive is very slow.

Subcommands (run in this order):
  vbd        VoiceBank-DEMAND 28-spk train + test   -> vbd16.tar
  dns-noise  one DNS-5 noise archive, split train/test by file hash
                                                     -> dns_noise16.tar
  ood        unseen-noise test set: VB test speech + DNS *test* noises at
             -5..20 dB, fixed seed                   -> ood16.tar
  unpack     copy the .tar files from --store to --work and extract
             (run at the start of every Colab session)

Splits are deterministic and defined in code (VAL_SPEAKERS, hash split,
seed), so they are reproducible without storing file lists.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FS = 16000

VBD_URLS = {
    "clean_trainset_28spk_wav": "https://datashare.ed.ac.uk/bitstreams/245452b6-6235-44b6-a6f9-e7eb19797769/download",
    "noisy_trainset_28spk_wav": "https://datashare.ed.ac.uk/bitstreams/ecb5a102-bb00-46d3-8af5-40c79823b837/download",
    "clean_testset_wav": "https://datashare.ed.ac.uk/bitstreams/dec213d3-bf57-4777-9663-c24bdce92d5e/download",
    "noisy_testset_wav": "https://datashare.ed.ac.uk/bitstreams/13c1bfbf-14a6-41db-9b41-8f7310f01ad5/download",
}
# mirror used when datashare refuses scripted downloads (HTTP 403 seen from Colab)
VBD_HF_REPO = "JacobLinCool/VoiceBank-DEMAND-16k"
# two training speakers held out for validation (speaker-disjoint; our choice)
VAL_SPEAKERS = {"p226", "p287"}

DNS_URL = "https://dnschallengepublic.blob.core.windows.net/dns5archive/V5_training_dataset/noise_fullband/datasets_fullband.noise_fullband.{name}.tar.bz2"
DNS_TEST_FRACTION = 0.15   # share of noise clips reserved for the unseen-noise test
OOD_SNRS = (-5, 0, 5, 10, 15, 20)
OOD_UTTERANCES = 200
OOD_SEED = 2026


# ---------------------------------------------------------------- helpers
def sh(cmd: str):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def download(url: str, dst: Path):
    if dst.exists() and dst.stat().st_size > 0:
        print(f"exists: {dst}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    sh(f'curl -L --fail --retry 5 --progress-bar -C - -o "{tmp}" "{url}"')
    tmp.rename(dst)


def to16k(src_dst):
    """Read any WAV, downmix, resample to 16 kHz, write PCM16. Returns duration or None."""
    import soundfile as sf
    from scipy.signal import resample_poly

    src, dst = src_dst
    try:
        x, sr = sf.read(src, dtype="float32", always_2d=True)
    except Exception as e:  # corrupt file
        return (str(src), None, repr(e))
    x = x.mean(1)
    if sr != FS:
        g = np.gcd(sr, FS)
        x = resample_poly(x, FS // g, sr // g).astype(np.float32)
    peak = np.abs(x).max()
    if peak > 1.0:
        x = x / peak
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, x, FS, subtype="PCM_16")
    return (str(src), len(x) / FS, None)


def convert_dir(src_dir: Path, dst_dir: Path, jobs: int) -> list:
    files = sorted(f for f in src_dir.rglob("*.wav") if not f.name.startswith("._"))
    pairs = [(f, dst_dir / f.relative_to(src_dir)) for f in files]
    with ProcessPoolExecutor(jobs) as ex:
        res = list(ex.map(to16k, pairs, chunksize=32))
    bad = [r for r in res if r[1] is None]
    if bad:
        print(f"WARNING: {len(bad)} unreadable files skipped, e.g. {bad[0]}")
    print(f"{dst_dir}: {len(res) - len(bad)} files, {sum(r[1] or 0 for r in res) / 3600:.2f} h")
    return res


def pack(src: Path, tar_path: Path):
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_suffix(".tar.part")
    with tarfile.open(tmp, "w") as t:
        t.add(src, arcname=src.name)
    shutil.move(tmp, tar_path)
    print(f"packed {src} -> {tar_path} ({tar_path.stat().st_size / 1e9:.2f} GB)")


def recording_id(name: str) -> str:
    """DNS-5 noise files are numbered segments of one source recording,
    e.g. door_Freesound_validated_264889_7.wav -> door_Freesound_validated_264889."""
    import re

    return re.sub(r"_\d+$", "", Path(name).stem)


def hash_unit(name: str) -> float:
    return int(hashlib.md5(name.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


# ---------------------------------------------------------------- vbd
def _vbd_from_datashare(a, out: Path):
    raw = a.work / "raw" / "vbd"
    for name, url in VBD_URLS.items():
        z = raw / f"{name}.zip"
        download(a.url_override.get(name, url), z)
        if not (raw / name).exists():
            with zipfile.ZipFile(z) as zf:
                zf.extractall(raw)
    for name in VBD_URLS:
        convert_dir(raw / name, out / name.replace("_28spk", ""), a.jobs)


def _pick(cols, *keys):
    for k in keys:
        for c in cols:
            if k in c.lower():
                return c
    raise KeyError(f"none of {keys} in columns {cols}")


def write_hf_rows(rows, cols, out: Path, part: str) -> int:
    """Write (clean, noisy) audio of HF rows as <id>.wav into out/{clean,noisy}_<part>set_wav."""
    import io

    import soundfile as sf

    c_col, n_col = _pick(cols, "clean"), _pick(cols, "noisy")
    id_col = next((c for c in cols if c.lower() in ("id", "name", "file", "filename", "utt_id")), None)
    count = 0
    for r in rows:
        name = Path(r[id_col]).stem if id_col else Path(r[c_col]["path"]).stem
        for col, kind in ((c_col, "clean"), (n_col, "noisy")):
            x, sr = sf.read(io.BytesIO(r[col]["bytes"]), dtype="float32", always_2d=True)
            x = x.mean(1)
            if sr != FS:
                from scipy.signal import resample_poly

                g = np.gcd(sr, FS)
                x = resample_poly(x, FS // g, sr // g).astype(np.float32)
            d = out / f"{kind}_{part}set_wav"
            d.mkdir(parents=True, exist_ok=True)
            sf.write(d / f"{name}.wav", x, FS, subtype="PCM_16")
        count += 1
    return count


def _vbd_from_hf(a, out: Path):
    from datasets import Audio, load_dataset

    for split, part in (("train", "train"), ("test", "test")):
        ds = load_dataset(a.url_override.get("hf", VBD_HF_REPO), split=split)
        cols = ds.column_names
        for c in (_pick(cols, "clean"), _pick(cols, "noisy")):
            ds = ds.cast_column(c, Audio(decode=False))
        n = write_hf_rows(ds, cols, out, part)
        print(f"hf {split}: {n} pairs (columns {cols})")


def cmd_vbd(a):
    out = a.work / "vbd16"
    src = a.vbd_source
    if src in ("auto", "datashare"):
        try:
            _vbd_from_datashare(a, out)
            src = "datashare"
        except subprocess.CalledProcessError:
            if src == "datashare":
                raise
            print("datashare download refused -> falling back to Hugging Face mirror "
                  f"{VBD_HF_REPO}")
            src = "hf"
    if src == "hf":
        _vbd_from_hf(a, out)
    n_tr = len(list((out / "clean_trainset_wav").glob("*.wav")))
    n_te = len(list((out / "clean_testset_wav").glob("*.wav")))
    print(f"vbd16 from {src}: {n_tr} train, {n_te} test pairs (expected 11572 / 824)")
    if (n_tr, n_te) != (11572, 824):
        print("WARNING: unexpected file counts -- check before training")

    # speaker-disjoint validation split, as a CSV manifest
    rows = []
    for f in sorted((out / "clean_trainset_wav").glob("*.wav")):
        spk = f.name.split("_")[0]
        rows.append({"file": f.name, "speaker": spk,
                     "split": "val" if spk in VAL_SPEAKERS else "train"})
    with open(out / "train_val_split.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "speaker", "split"])
        w.writeheader()
        w.writerows(rows)
    n_val = sum(r["split"] == "val" for r in rows)
    print(f"split: {len(rows) - n_val} train / {n_val} val utterances")
    if n_val == 0:
        raise SystemExit(f"no validation speakers {VAL_SPEAKERS} found -- file names "
                         f"look like {rows[0]['file'] if rows else '?'}; fix the naming first")
    pack(out, a.store / "vbd16.tar")


# ---------------------------------------------------------------- dns noise
def cmd_dns_noise(a):
    raw = a.work / "raw" / "dns" / a.archive
    out = a.work / "dns_noise16"
    if not raw.exists():
        raw.mkdir(parents=True)
        url = a.url_override.get("dns", DNS_URL.format(name=a.archive))
        sh(f'curl -L --fail --retry 5 --progress-bar "{url}" | tar -C "{raw}" -x -j')
    files = sorted(f for f in raw.rglob("*.wav") if not f.name.startswith("._"))
    pairs = []
    for f in files:
        # split by SOURCE RECORDING, not by file: segments of one recording must not
        # land on both sides (independent review found 63% of OOD pairs affected
        # when splitting by file name)
        split = "test" if hash_unit(recording_id(f.name)) < DNS_TEST_FRACTION else "train"
        pairs.append((f, out / split / f.name))
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(to16k, pairs, chunksize=32))
    ok = [r for r in res if r[1] is not None]
    print(f"dns noise: {len(ok)} clips, {sum(r[1] for r in ok) / 3600:.2f} h "
          f"(train {len(list((out / 'train').glob('*.wav')))}, "
          f"test {len(list((out / 'test').glob('*.wav')))})")
    pack(out, a.store / "dns_noise16.tar")


# ---------------------------------------------------------------- ood test
def cmd_ood(a):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import soundfile as sf

    from denoise.audio import mix_at_snr
    from denoise.metrics import snr

    vb = a.work / "vbd16" / "clean_testset_wav"
    noises = sorted((a.work / "dns_noise16" / "test").glob("*.wav"))
    if not noises:
        raise SystemExit("no DNS test noises -- run dns-noise first (and unpack)")
    if not any(vb.glob("*.wav")):
        raise SystemExit("no VB-DEMAND test speech -- run vbd first (and unpack)")
    rng = np.random.default_rng(OOD_SEED)
    utts = sorted(vb.glob("*.wav"))
    utts = [utts[i] for i in sorted(rng.choice(len(utts), min(OOD_UTTERANCES, len(utts)), replace=False))]
    out = a.work / "ood16"
    (out / "clean").mkdir(parents=True, exist_ok=True)
    (out / "noisy").mkdir(parents=True, exist_ok=True)
    rows = []
    for u in utts:
        clean, _ = sf.read(u, dtype="float32")
        for snr_db in OOD_SNRS:
            nf = noises[rng.integers(len(noises))]
            noise, _ = sf.read(nf, dtype="float32")
            if np.sqrt(np.mean(noise**2)) < 1e-4:  # skip near-silent noise clips
                continue
            noisy = mix_at_snr(clean, noise, snr_db, rng)
            if abs(snr(clean, noisy) - snr_db) > 0.5:  # silent excerpt of the noise clip
                continue
            peak = np.abs(noisy).max()
            scale = 0.99 / peak if peak > 0.99 else 1.0  # avoid clipping, keep SNR
            name = f"{u.stem}_snr{snr_db:+d}.wav"
            sf.write(out / "clean" / name, clean * scale, FS, subtype="PCM_16")
            sf.write(out / "noisy" / name, noisy * scale, FS, subtype="PCM_16")
            rows.append({"file": name, "utt": u.name, "noise": nf.name, "snr_db": snr_db})
    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "utt", "noise", "snr_db"])
        w.writeheader()
        w.writerows(rows)
    print(f"ood: {len(rows)} pairs from {len(utts)} utterances, "
          f"{len({r['noise'] for r in rows})} distinct test noises")
    pack(out, a.store / "ood16.tar")


# ---------------------------------------------------------------- disjoint OOD subset
def cmd_ood_disjoint(a):
    """List OOD pairs whose noise recording has no segment in the training noise.
    Needed for data prepared before the recording-level split was introduced."""
    train = {recording_id(f.name) for f in (a.work / "dns_noise16" / "train").glob("*.wav")}
    with open(a.work / "ood16" / "manifest.csv") as fh:
        rows = list(csv.DictReader(fh))
    keep = [r["file"] for r in rows if recording_id(r["noise"]) not in train]
    test_recs = {recording_id(r["noise"]) for r in rows}
    out = Path(a.list_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(keep) + "\n")
    print(f"{len(train)} training noise recordings; {len(test_recs & train)} of "
          f"{len(test_recs)} OOD noise recordings also appear in training; "
          f"{len(keep)} of {len(rows)} OOD pairs are recording-disjoint -> {out}")


# ---------------------------------------------------------------- unpack
def cmd_unpack(a):
    a.work.mkdir(parents=True, exist_ok=True)
    for t in sorted(a.store.glob("*.tar")):
        target = a.work / t.stem
        if target.exists():
            print(f"exists: {target}")
            continue
        local = a.work / t.name
        shutil.copy(t, local)
        with tarfile.open(local) as tf:
            try:
                tf.extractall(a.work, filter="data")
            except TypeError:  # Python < 3.11.4
                tf.extractall(a.work)
        local.unlink()
        print(f"unpacked {t.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["vbd", "dns-noise", "ood", "ood-disjoint", "unpack"])
    ap.add_argument("--list-out", default="results/baselines/ood/disjoint_files.txt")
    ap.add_argument("--work", type=Path, default=Path("/content/work"))
    ap.add_argument("--store", type=Path, default=Path("/content/drive/MyDrive/myz-denoise/data"))
    ap.add_argument("--archive", default="freesound_000",
                    help="DNS-5 noise archive name, e.g. freesound_000 or audioset_000")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--vbd-source", choices=["auto", "datashare", "hf"], default="auto")
    ap.add_argument("--url", action="append", default=[], metavar="KEY=URL",
                    help="override a download URL (testing)")
    a = ap.parse_args()
    a.url_override = dict(kv.split("=", 1) for kv in a.url)
    {"vbd": cmd_vbd, "dns-noise": cmd_dns_noise, "ood": cmd_ood, "ood-disjoint": cmd_ood_disjoint,
     "unpack": cmd_unpack}[a.cmd](a)


if __name__ == "__main__":
    main()
