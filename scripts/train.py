"""Train DTLN on VoiceBank-DEMAND (variants S3/S4/S5), resumable, Colab-friendly.

    python scripts/train.py --variant S3 --data /content/work \
        --run-dir /content/drive/MyDrive/myz-denoise/runs/S3

Everything needed to continue after a disconnect lives in --run-dir:
  last.pt (model+optimizer+scheduler+epoch), best.pt, log.csv, config.json,
  and at the end onnx/ (streaming model for scripts/evaluate.py).
Re-running the same command resumes automatically.

Defaults follow the DTLN paper/code: Adam lr 1e-3, grad-norm clip 3,
batch 32, negative-SNR loss, LR halved after 3 epochs without improvement,
early stop after 10.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from denoise.data import VARIANTS, VBPairs, worker_init  # noqa: E402
from denoise.metrics import pesq_wb  # noqa: E402
from denoise.models.dtln import (DTLN, DTLNConfig, capped_snr_loss,  # noqa: E402
                                 count_params, export_onnx, neg_si_sdr_loss,
                                 negative_snr_loss)

LOSSES = {"snr": negative_snr_loss, "sisdr": neg_si_sdr_loss,
          "snr_cap30": lambda e, r: capped_snr_loss(e, r, 30.0)}


def evaluate(model, loader, device, loss_fn, pesq_n: int):
    model.eval()
    tot, si, n, pq = 0.0, 0.0, 0, []
    with torch.no_grad():
        for noisy, clean in loader:
            noisy, clean = noisy.to(device), clean.to(device)
            est = model(noisy)
            b = noisy.shape[0]
            tot += loss_fn(est, clean).item() * b
            si += -neg_si_sdr_loss(est, clean).item() * b
            n += b
            if len(pq) < pesq_n:
                L = est.shape[-1]
                for e, c in zip(est.cpu().numpy(), clean[:, :L].cpu().numpy()):
                    if len(pq) < pesq_n and np.abs(c).max() > 0:
                        pq.append(pesq_wb(c, e))
    model.train()
    return tot / n, si / n, float(np.nanmean(pq)) if pq else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), default="S3")
    ap.add_argument("--data", type=Path, default=Path("/content/work"),
                    help="folder containing vbd16/ (and dns_noise16/ for S5)")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seg", type=float, default=4.0, help="training segment length (s)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--loss", choices=list(LOSSES), default="snr")
    ap.add_argument("--lr-patience", type=int, default=3)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-pesq", type=int, default=64, help="val utterances scored with PESQ")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N training files")
    ap.add_argument("--max-steps", type=int, default=0, help="debug: steps per epoch")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a.run_dir.mkdir(parents=True, exist_ok=True)
    aug = VARIANTS[a.variant]
    cfg = DTLNConfig()
    (a.run_dir / "config.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(a).items()}, "aug": dataclasses.asdict(aug),
         "model": dataclasses.asdict(cfg)}, indent=1))

    vbd = a.data / "vbd16"
    dns = a.data / "dns_noise16" / "train" if aug.p_dns > 0 else None
    t0 = time.time()
    tr = VBPairs(vbd, "train", a.seg, aug, dns, train=True, limit=a.limit)
    va = VBPairs(vbd, "val", a.seg, train=False, limit=a.limit // 4 if a.limit else 0)
    print(f"data: {len(tr)} train / {len(va)} val utterances, loaded in {time.time() - t0:.0f}s")
    kw = dict(num_workers=a.workers, pin_memory=device == "cuda",
              persistent_workers=a.workers > 0, worker_init_fn=worker_init)
    tl = DataLoader(tr, a.batch, shuffle=True, drop_last=True, **kw)
    vl = DataLoader(va, a.batch, shuffle=False, **kw)

    model = DTLN(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=a.lr_patience)
    loss_fn = LOSSES[a.loss]
    start, best, bad = 0, float("inf"), 0

    last = a.run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best, bad = ck["epoch"] + 1, ck["best"], ck["bad"]
        print(f"resumed from epoch {ck['epoch']} (best val loss {best:.3f})")
    print(f"device={device} params={count_params(model):,} variant={a.variant} aug={aug}")

    log = a.run_dir / "log.csv"
    new_log = not log.exists()
    with open(log, "a", newline="") as lf:
        w = csv.writer(lf)
        if new_log:
            w.writerow(["epoch", "train_loss", "val_loss", "val_sisdr", "val_pesq", "lr", "sec"])
        for ep in range(start, a.epochs):
            t0, run, k = time.time(), 0.0, 0
            for step, (noisy, clean) in enumerate(tl):
                noisy, clean = noisy.to(device, non_blocking=True), clean.to(device, non_blocking=True)
                loss = loss_fn(model(noisy), clean)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
                run += loss.item()
                k += 1
                if a.max_steps and k >= a.max_steps:
                    break
            vloss, vsi, vpq = evaluate(model, vl, device, loss_fn, a.val_pesq)
            sched.step(vloss)
            lr = opt.param_groups[0]["lr"]
            sec = time.time() - t0
            w.writerow([ep, f"{run / k:.4f}", f"{vloss:.4f}", f"{vsi:.3f}", f"{vpq:.3f}", lr,
                        f"{sec:.0f}"])
            lf.flush()
            improved = vloss < best
            if improved:
                best, bad = vloss, 0
                torch.save({"model": model.state_dict(), "cfg": dataclasses.asdict(cfg),
                            "epoch": ep, "val_loss": vloss}, a.run_dir / "best.pt")
            else:
                bad += 1
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "epoch": ep, "best": best, "bad": bad},
                       a.run_dir / "last.pt.tmp")
            (a.run_dir / "last.pt.tmp").replace(last)
            print(f"ep {ep:3d} train {run / k:7.3f} | val {vloss:7.3f} SI-SDR {vsi:6.2f} "
                  f"PESQ {vpq:.3f} | lr {lr:.1e} | {sec:.0f}s {'*' if improved else ''}",
                  flush=True)
            if bad >= a.patience:
                print(f"early stop: no improvement for {a.patience} epochs")
                break

    ck = torch.load(a.run_dir / "best.pt", map_location="cpu", weights_only=False)
    model = DTLN(DTLNConfig(**ck["cfg"]))
    model.load_state_dict(ck["model"])
    export_onnx(model, a.run_dir / "onnx")
    print(f"best epoch {ck['epoch']} (val loss {ck['val_loss']:.3f}); ONNX -> {a.run_dir / 'onnx'}")


if __name__ == "__main__":
    main()
