"""Combine evaluate.py outputs into report tables and figures.

    python scripts/analyze.py --name vbd_test --ref wiener \
        results/baselines/vbd_test results/S3/vbd_test results/S4/vbd_test \
        --out results/report/vbd_test

For one test set (several rows.csv folders that share the same files):
  table.md       mean +- 95% bootstrap CI per system and metric, improvement
                 over the noisy input, and a paired Wilcoxon signed-rank test
                 against --ref (Holm-corrected over systems)
  snr_bins.md    mean improvement over noisy per input-SNR bin
  snr_bins.png   the same as a figure (dSI-SDR, dPESQ, dSTOI)
  clean.md       clean-through distortion test, if present
  latency.md     per-frame latency, if latency.json files are present

Only files evaluated by *every* system enter the comparison, so all
systems are compared on exactly the same utterances (paired design).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = ["pesq", "stoi", "estoi", "sisdr"]
NAMES = {"pesq": "PESQ-WB", "stoi": "STOI", "estoi": "ESTOI", "sisdr": "SI-SDR (dB)"}
VB_BINS = ([-np.inf, 0, 5, 10, 15, np.inf], ["<0", "0-5", "5-10", "10-15", ">15"])
OOD_LEVELS = [-5, 0, 5, 10, 15, 20]


def load(dirs) -> pd.DataFrame:
    parts = []
    for d in dirs:
        df = pd.read_csv(Path(d) / "rows.csv")
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    dup = df.duplicated(["file", "cond", "sys"], keep="first")
    if dup.any():
        clash = df[dup].groupby("sys").size()
        extra = [s for s in clash.index if s != "noisy"]
        if extra:  # the shared 'noisy' rows are expected; anything else is a label clash
            print(f"WARNING: duplicate rows for systems {extra}: keeping the first folder's",
                  file=sys.stderr)
    df = df[~dup]
    return df


def paired(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """file x system matrix restricted to files every system has."""
    m = df.pivot_table(index="file", columns="sys", values=metric, aggfunc="first")
    return m.dropna()


def boot_ci(x: np.ndarray, n: int = 2000, seed: int = 0, clusters=None):
    """Percentile bootstrap CI of the mean. With `clusters` (one label per item),
    whole clusters are resampled (e.g. the same utterance mixed at several SNRs),
    which keeps the CI honest when items are not independent."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    if clusters is None:
        idx = rng.integers(0, len(x), (n, len(x)))
        return np.percentile(x[idx].mean(1), [2.5, 97.5])
    labels, inv = np.unique(np.asarray(clusters), return_inverse=True)
    sums = np.bincount(inv, weights=x, minlength=len(labels))
    cnts = np.bincount(inv, minlength=len(labels)).astype(float)
    pick = rng.integers(0, len(labels), (n, len(labels)))
    means = sums[pick].sum(1) / cnts[pick].sum(1)
    return np.percentile(means, [2.5, 97.5])


CLUSTER = None  # set in main(): maps file -> cluster label, or None


def ci(x, index):
    return boot_ci(np.asarray(x), clusters=None if CLUSTER is None else [CLUSTER(f) for f in index])


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def fmt_p(p):
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


def order(systems):
    first = [s for s in ("noisy", "wiener", "dtln_pretrained") if s in systems]
    return first + sorted(s for s in systems if s not in first)


def main_table(nz: pd.DataFrame, ref: str) -> str:
    lines = []
    for metric in METRICS:
        if metric not in nz:
            continue
        M = paired(nz, metric)
        systems = order(M.columns)
        pv = {}
        if ref in M:
            for s in systems:
                if s not in (ref, "noisy"):
                    d = M[s] - M[ref]
                    pv[s] = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        pv = holm(pv) if pv else {}
        lines += [f"### {NAMES[metric]}  (n = {len(M)} files)", "",
                  f"| system | mean [95% CI] | Δ vs noisy [95% CI] | vs {ref}: mean Δ / median Δ / "
                  f"files better | p (Wilcoxon, Holm) |",
                  "|---|---|---|---|---|"]
        for s in systems:
            x = M[s].to_numpy()
            lo, hi = ci(x, M.index)
            row = f"| {s} | {x.mean():.3f} [{lo:.3f}, {hi:.3f}] |"
            if "noisy" in M and s != "noisy":
                d = (M[s] - M["noisy"]).to_numpy()
                dlo, dhi = ci(d, M.index)
                row += f" {d.mean():+.3f} [{dlo:+.3f}, {dhi:+.3f}] |"
            else:
                row += " — |"
            if s in pv:
                d = M[s] - M[ref]
                row += (f" {d.mean():+.3f} / {d.median():+.3f} / {100 * (d > 0).mean():.0f}% |"
                        f" {fmt_p(pv[s])} |")
            else:
                row += " — | — |"
            lines.append(row)
        lines.append("")
    return "\n".join(lines)


def add_bins(nz: pd.DataFrame, ood: bool) -> pd.Series:
    base = nz[nz.sys == "noisy"].set_index("file").in_snr
    if ood:  # measured SNR ~ mixing level; snap to the nearest level
        lv = np.array(OOD_LEVELS)
        lab = base.apply(lambda v: f"{lv[np.abs(lv - v).argmin()]:+d} dB")
        cats = [f"{v:+d} dB" for v in OOD_LEVELS]
    else:
        lab = pd.cut(base, VB_BINS[0], labels=VB_BINS[1]).astype(str)
        cats = VB_BINS[1]
    return pd.Categorical(lab, categories=cats, ordered=True), lab.index


def snr_bins(nz: pd.DataFrame, ood: bool):
    cats, idx = add_bins(nz, ood)
    bins = pd.Series(cats, index=idx)
    out = {}
    for metric in ("sisdr", "pesq", "stoi"):
        M = paired(nz, metric)
        D = M.drop(columns="noisy").sub(M["noisy"], axis=0)
        D["bin"] = bins.reindex(D.index)
        out[metric] = D.groupby("bin", observed=True).mean()
    count = bins.reindex(paired(nz, "sisdr").index).value_counts().reindex(bins.cat.categories)
    return out, count


def bins_md(tabs, count) -> str:
    lines = []
    for metric, t in tabs.items():
        t = t.copy()
        t["n"] = count.reindex(t.index).values
        lines += [f"### Δ{NAMES[metric]} over noisy", "", t.round(3).to_markdown(), ""]
    return "\n".join(lines)


def bins_png(tabs, path: Path, title: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    systems = order(list(tabs["sisdr"].columns))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric in zip(axes, ("sisdr", "pesq", "stoi")):
        t = tabs[metric]
        x = np.arange(len(t.index))
        w = 0.8 / max(len(systems), 1)
        for j, s in enumerate(systems):
            scale = 100 if metric == "stoi" else 1
            ax.bar(x + (j - (len(systems) - 1) / 2) * w, t[s] * scale, w, label=s)
        ax.set_xticks(x)
        ax.set_xticklabels(t.index)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"Δ{NAMES[metric]}" + (" ×100" if metric == "stoi" else ""))
        ax.set_xlabel("input SNR")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def clean_md(df: pd.DataFrame) -> str | None:
    ct = df[df.cond == "clean_through"]
    if ct.empty:
        return None
    t = ct.groupby("sys")[[m for m in METRICS if m in ct]].mean()
    t = t.loc[order(t.index)]
    return ("### Clean speech in → out (identity = PESQ 4.64, STOI 1.0)\n\n"
            "Lower values mean the system distorts speech even when there is no noise.\n\n"
            + t.round(3).to_markdown() + "\n")


def latency_md(dirs) -> str | None:
    lat = {}
    for d in dirs:
        p = Path(d) / "latency.json"
        if p.exists():
            j = json.loads(p.read_text())
            if "mean_ms" in j:  # old single-system format
                j = {"dtln_pretrained": j}
            lat.update(j)
    if not lat:
        return None
    t = pd.DataFrame(lat).T
    t = t[[c for c in ("mean_ms", "p99_ms", "max_ms", "budget_ms", "rtf", "frames", "n") if c in t]]
    return ("### Per-frame processing time (1 CPU thread, 8 ms hop)\n\n"
            + t.round(3).to_markdown() + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="evaluate.py output folders for ONE test set")
    ap.add_argument("--name", default="test")
    ap.add_argument("--ref", default="wiener", help="system the others are tested against")
    ap.add_argument("--ood", action="store_true", help="bin by the fixed mixing SNR levels")
    ap.add_argument("--only-files", help="text file with the file names to keep (one per line)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load(a.dirs)
    if a.ood:
        # drop pairs whose real SNR misses every mixing level: the random noise excerpt
        # was (near-)silent, so the pair is effectively clean->clean (found in error analysis)
        lv = np.array(OOD_LEVELS)
        base = df[(df.cond == "noisy") & (df.sys == "noisy")].set_index("file").in_snr
        bad = base[base.apply(lambda v: np.abs(lv - v).min() > 1.0)].index
        if len(bad):
            print(f"excluding {len(bad)} pairs whose measured SNR misses the target: "
                  f"{', '.join(bad)}", file=sys.stderr)
            df = df[~df.file.isin(bad)]
    if a.only_files:
        keep = {ln.strip() for ln in Path(a.only_files).read_text().splitlines() if ln.strip()}
        print(f"restricting to {len(keep & set(df.file))} files from {a.only_files}", file=sys.stderr)
        df = df[df.file.isin(keep)]
    global CLUSTER
    # unseen-noise pairs reuse each utterance at up to 6 SNRs: resample by utterance
    CLUSTER = (lambda f: f.split("_snr")[0]) if a.ood else None
    nz = df[df.cond == "noisy"]
    note = ("CIs: percentile bootstrap of the mean"
            + (", resampling whole utterances (each is mixed at several SNRs)" if a.ood else "")
            + ". 'files better' = share of files where the system beats the reference; the"
            " Wilcoxon signed-rank test is about the median difference, so read p together with"
            " median Δ and that share, not with the mean.\n\n")
    (out / "table.md").write_text(f"## {a.name}: main comparison\n\n" + note + main_table(nz, a.ref))
    tabs, count = snr_bins(nz, a.ood)
    (out / "snr_bins.md").write_text(f"## {a.name}: improvement by input SNR\n\n"
                                     + bins_md(tabs, count))
    bins_png(tabs, out / "snr_bins.png", f"{a.name}: improvement over noisy input by SNR")
    c = clean_md(df)
    if c:
        (out / "clean.md").write_text(c)
    lat = latency_md(a.dirs)
    if lat:
        (out / "latency.md").write_text(lat)
    for f in ("table.md", "snr_bins.md", "clean.md", "latency.md"):
        if (out / f).exists():
            print((out / f).read_text())


if __name__ == "__main__":
    main()
