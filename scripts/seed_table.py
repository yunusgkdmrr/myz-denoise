"""Seed variance table: S5 and S5cap over seeds 42 (main runs), 1 and 2.

    python scripts/seed_table.py --out results/report/seeds.md

Seed 42 comes from results/<NAME>/, seeds 1 and 2 from results/seeds/<NAME>_seed<k>/.
Missing runs are listed as pending. The last section asks whether the S5cap - S5
difference is larger than the spread between seeds of one variant.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SETS = {"vbd_test": "VoiceBank-DEMAND test (824)", "ood": "Unseen DNS noise (1,187 valid)"}
METRICS = [("pesq", "PESQ-WB", 3), ("sisdr", "SI-SDR (dB)", 2), ("stoi", "STOI", 4)]


def run_dir(name: str, seed: int) -> Path:
    return ROOT / "results" / (name if seed == 42 else f"seeds/{name}_seed{seed}")


def ood_bad_files() -> set:
    """Pairs analyze.py --ood drops: measured input SNR more than 1 dB from every mixing level."""
    p = ROOT / "results/baselines/ood/rows.csv"
    if not p.exists():
        return set()
    d = pd.read_csv(p)
    d = d[(d.cond == "noisy") & (d.sys == "noisy")]
    levels = np.array([-5, 0, 5, 10, 15, 20])
    return set(d[d.in_snr.apply(lambda v: np.abs(levels - v).min() > 1.0)].file)


def means(path: Path, drop: set) -> dict | None:
    if not path.exists():
        return None
    d = pd.read_csv(path)
    if "cond" in d:
        d = d[d.cond == "noisy"]
    d = d[(d.sys != "noisy") & (~d.file.isin(drop))]
    return {m: float(d[m].mean()) for m, _, _ in METRICS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/report/seeds.md")
    a = ap.parse_args()
    drop = ood_bad_files()
    lines = ["# Seed variance: S5 and S5cap", "",
             "Seed 42 is the main run of each variant; seeds 1 and 2 were trained with identical "
             "settings in `notebooks/03_finalize.ipynb`.", ""]
    stats = {}
    for s, title in SETS.items():
        lines += [f"## {title}", "", "| Variant | " + " | ".join(
            f"{lab} seeds 42 / 1 / 2" for _, lab, _ in METRICS) + " | " + " | ".join(
            f"{lab} mean ± sd" for _, lab, _ in METRICS) + " |",
                  "|---" * (1 + 2 * len(METRICS)) + "|"]
        for name in ("S5", "S5cap"):
            vals = {seed: means(run_dir(name, seed) / s / "rows.csv", drop if s == "ood" else set())
                    for seed in (42, 1, 2)}
            stats[(s, name)] = vals
            per, agg = [], []
            for m, _, nd in METRICS:
                xs = [vals[k][m] if vals[k] else None for k in (42, 1, 2)]
                per.append(" / ".join(f"{x:.{nd}f}" if x is not None else "pending" for x in xs))
                got = [x for x in xs if x is not None]
                agg.append(f"{np.mean(got):.{nd}f} ± {np.std(got, ddof=1):.{nd}f}" if len(got) > 1
                           else "—")
            lines.append(f"| {name} | " + " | ".join(per) + " | " + " | ".join(agg) + " |")
        lines.append("")
    lines += ["## Is the capped-loss gain larger than seed noise?", ""]
    for s, title in SETS.items():
        a5 = [v["pesq"] for v in stats[(s, "S5")].values() if v]
        ac = [v["pesq"] for v in stats[(s, "S5cap")].values() if v]
        if len(a5) == 3 and len(ac) == 3:
            gap = np.mean(ac) - np.mean(a5)
            sd = np.sqrt((np.var(a5, ddof=1) + np.var(ac, ddof=1)) / 2)
            lines.append(f"- {title}: S5cap − S5 = {gap:+.3f} PESQ; pooled seed sd {sd:.3f} "
                         f"({gap / sd:.1f} sd). Every S5cap seed above every S5 seed: "
                         f"{'yes' if min(ac) > max(a5) else 'no'}.")
        else:
            lines.append(f"- {title}: pending ({len(a5)}/3 S5 runs, {len(ac)}/3 S5cap runs).")
    lines += ["", "## S5cap seeds against the pretrained DTLN", ""]
    for s, title in SETS.items():
        ac = [v["pesq"] for v in stats[(s, "S5cap")].values() if v]
        p = ROOT / "results/baselines" / s / "rows.csv"
        if not ac or not p.exists():
            continue
        d = pd.read_csv(p)
        d = d[(d.cond == "noisy") & (d.sys == "dtln_pretrained")]
        if s == "ood":
            d = d[~d.file.isin(drop)]
        ref = float(d.pesq.mean())
        lines.append(f"- {title}: pretrained {ref:.3f}; S5cap {np.mean(ac):.3f} (lowest seed "
                     f"{min(ac):.3f}), gap {np.mean(ac) - ref:+.3f}; every S5cap seed above it: "
                     f"{'yes' if min(ac) > ref else 'no'}.")
    lines.append("")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
