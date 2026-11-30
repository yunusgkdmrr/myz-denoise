"""Analyse the MUSHRA-style listening test.

Inputs (any mix):
  --codes FILE   text file with the result codes participants sent ("LT1:..."),
                 one or more per line, anything else on the line is ignored
  --json FILE    JSON list of response documents exported from the page's db
  --key          listening_test/build/key.csv (clip id -> scene, system)

Screening (ITU-R BS.1534-3 style): a listener is excluded when they rate the
hidden clean reference below 90 in more than 15% of scenes.

Outputs to --out: listeners.md, scores.md (mean and 95% bootstrap CI per
system, overall and per test set), pairwise.md (paired Wilcoxon on each
listener-scene, Holm-corrected), scores.png.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import boot_ci, holm  # noqa: E402

ORDER = ["hidden_ref", "S5cap", "dtln_pretrained", "S3", "wiener", "noisy", "anchor_lp35"]


def decode_codes(text: str) -> list[dict]:
    out = []
    for m in re.finditer(r"LT1:([A-Za-z0-9+/=]+)", text):
        try:
            out.append(json.loads(base64.b64decode(m.group(1)).decode("utf-8")))
        except Exception as e:  # truncated paste etc.
            print(f"skipping unreadable code ({e})", file=sys.stderr)
    return out


def load_responses(codes, jsons) -> list[dict]:
    recs = []
    for f in codes or []:
        recs += decode_codes(Path(f).read_text())
    for f in jsons or []:
        data = json.loads(Path(f).read_text())
        recs += [d.get("data", d) for d in (data if isinstance(data, list) else [data])]
    # one response per participant id (keep the last)
    by_pid = {}
    for r in recs:
        by_pid[r.get("pid") or id(r)] = r
    return list(by_pid.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", nargs="*")
    ap.add_argument("--json", nargs="*")
    ap.add_argument("--key", default="listening_test/build/key.csv")
    ap.add_argument("--out", default="results/listening")
    a = ap.parse_args()

    key = {r["clip"]: r for r in csv.DictReader(open(a.key))}
    recs = load_responses(a.codes, a.json)
    rows = []
    for r in recs:
        for clip, score in r["r"].items():
            k = key.get(clip)
            if k:
                rows.append({"pid": r["pid"], "hp": r.get("hp", ""), "sec": r.get("sec"),
                             "scene": k["scene"], "set": k["set"], "system": k["system"],
                             "score": float(score)})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no usable responses (check the key matches the published clips)")

    ref = df[df.system == "hidden_ref"]
    bad_share = (ref.score < 90).groupby(ref.pid).mean()
    excluded = bad_share[bad_share > 0.15].index.tolist()
    lst = (df.groupby("pid").agg(headphones=("hp", "first"), minutes=("sec", "first"),
                                 scenes=("scene", "nunique"))
           .assign(minutes=lambda t: (t.minutes / 60).round(1),
                   ref_below_90=bad_share.round(2),
                   kept=lambda t: ~t.index.isin(excluded)))
    keep = df[~df.pid.isin(excluded)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "listeners.md").write_text(
        f"## Listeners: {len(lst)} total, {len(lst) - len(excluded)} kept after screening\n\n"
        "Excluded if the hidden clean reference got < 90 in more than 15% of scenes.\n\n"
        + lst.to_markdown() + "\n")

    systems = [s for s in ORDER if s in keep.system.unique()]
    lines = [f"## MUSHRA scores (0-100), {keep.pid.nunique()} listeners\n"]
    for title, part in [("All scenes", keep)] + [(f"Set: {s}", g) for s, g in keep.groupby("set")]:
        lines += [f"### {title}", "", "| system | mean [95% CI] | n ratings |", "|---|---|---|"]
        for s in systems:
            x = part[part.system == s].score.to_numpy()
            if len(x):
                lo, hi = boot_ci(x)
                lines.append(f"| {s} | {x.mean():.1f} [{lo:.1f}, {hi:.1f}] | {len(x)} |")
        lines.append("")
    (out / "scores.md").write_text("\n".join(lines))

    wide = keep.pivot_table(index=["pid", "scene"], columns="system", values="score")
    pv, diffs = {}, {}
    for s1, s2 in combinations([s for s in systems if s not in ("hidden_ref", "anchor_lp35")], 2):
        d = (wide[s1] - wide[s2]).dropna()
        diffs[(s1, s2)] = d.mean()
        pv[(s1, s2)] = wilcoxon(d).pvalue if len(d) > 5 and np.any(d != 0) else 1.0
    pv = holm(pv)
    pl = ["## Pairwise comparisons (paired Wilcoxon on listener x scene, Holm)", "",
          "| A | B | mean(A - B) | p |", "|---|---|---|---|"]
    pl += [f"| {a_} | {b_} | {diffs[(a_, b_)]:+.1f} | {pv[(a_, b_)]:.3g} |" for a_, b_ in pv]
    (out / "pairwise.md").write_text("\n".join(pl) + "\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    for i, s in enumerate(systems):
        x = keep[keep.system == s].score.to_numpy()
        lo, hi = boot_ci(x)
        ax.errorbar(i, x.mean(), yerr=[[x.mean() - lo], [hi - x.mean()]], fmt="o", capsize=6,
                    color="#e5322d" if s == "S5cap" else "#222")
    ax.set_xticks(range(len(systems)))
    ax.set_xticklabels(systems, rotation=15)
    ax.set_ylim(0, 100)
    ax.set_ylabel("MUSHRA score")
    ax.set_title(f"Listening test, {keep.pid.nunique()} listeners (mean, 95% CI)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "scores.png", dpi=130)
    for f in ("listeners.md", "scores.md", "pairwise.md"):
        print((out / f).read_text())


if __name__ == "__main__":
    main()
