#!/usr/bin/env python3
"""Song-level statistical rigor & segmentation audit (Control vs. Fine-Tuned).

Evaluates two directories of out-of-fold HMM-decoded .lab files across all 1,217 real
songs on:
  - All 12 MIREX/WCSR chord metrics (duration-weighted WCSR)
  - mir_eval.chord directional segmentation (S_under, S_over, S_seg)
  - 1,000-iteration song-level bootstrap 95% CIs (Control, Fine-Tuned, and paired Delta)
  - Two-sided paired Wilcoxon signed-rank p-values across all paired songs

Matches test_for_all_mirex.py interval merging & evaluation semantics exactly.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

if not hasattr(np, "int"):
    np.int = int  # type: ignore[attr-defined]
if not hasattr(np, "float"):
    np.float = float  # type: ignore[attr-defined]

import mir_eval
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

METRICS: list[tuple[str, Any]] = [
    ("root", mir_eval.chord.root),
    ("thirds", mir_eval.chord.thirds),
    ("thirds_inv", mir_eval.chord.thirds_inv),
    ("triads", mir_eval.chord.triads),
    ("triads_inv", mir_eval.chord.triads_inv),
    ("sevenths", mir_eval.chord.sevenths),
    ("sevenths_inv", mir_eval.chord.sevenths_inv),
    ("tetrads", mir_eval.chord.tetrads),
    ("tetrads_inv", mir_eval.chord.tetrads_inv),
    ("majmin", mir_eval.chord.majmin),
    ("majmin_inv", mir_eval.chord.majmin_inv),
    ("mirex", mir_eval.chord.mirex),
]


def _read_lab(path: Path) -> tuple[np.ndarray, list[str]]:
    intervals = []
    labels = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            intervals.append([float(parts[0]), float(parts[1])])
            labels.append(parts[2])
    arr = np.array(intervals, dtype=np.float64)
    if arr.size and arr[0, 0] < 0:
        arr[0, 0] = 0.0
    return arr, labels


def evaluate_song_pair(ref_path: Path, est_path: Path) -> dict[str, tuple[float, float]]:
    """Return {metric_name: (correct_dur, valid_dur)} plus segmentation scores for one song."""
    ref_int, ref_lab = _read_lab(ref_path)
    est_int, est_lab = _read_lab(est_path)

    est_int_adj, est_lab_adj = mir_eval.util.adjust_intervals(
        est_int, est_lab, ref_int.min(), ref_int.max(), start_label="X", end_label="X"
    )
    intervals, ref_m, est_m = mir_eval.util.merge_labeled_intervals(
        ref_int, ref_lab, est_int_adj, est_lab_adj
    )
    durations = mir_eval.util.intervals_to_durations(intervals)
    song_dur = float(durations.sum())

    out: dict[str, tuple[float, float]] = {}
    for name, fn in METRICS:
        comp = fn(ref_m, est_m)
        valid_mask = comp >= 0
        valid_dur = float(durations[valid_mask].sum())
        corr_dur = float(durations[comp > 0].sum())
        out[name] = (corr_dur, valid_dur)

    # Segmentation metrics (weighted by song duration for corpus WCSR consistency)
    s_under = float(mir_eval.chord.underseg(ref_int, est_int_adj))
    s_over = float(mir_eval.chord.overseg(ref_int, est_int_adj))
    s_seg = float(mir_eval.chord.seg(ref_int, est_int_adj))
    out["S_under"] = (s_under * song_dur, song_dur)
    out["S_over"] = (s_over * song_dur, song_dur)
    out["S_seg"] = (s_seg * song_dur, song_dur)
    return out


def _bootstrap_paired_wcsr(
    ctrl_corr: np.ndarray,
    ctrl_den: np.ndarray,
    ft_corr: np.ndarray,
    ft_den: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    n = len(ctrl_corr)
    rng = np.random.RandomState(seed)

    ctrl_pt = float(ctrl_corr.sum() / max(1e-12, ctrl_den.sum()))
    ft_pt = float(ft_corr.sum() / max(1e-12, ft_den.sum()))
    delta_pt = ft_pt - ctrl_pt

    idx = rng.randint(0, n, size=(n_boot, n))
    c_boot = ctrl_corr[idx].sum(axis=1) / np.maximum(1e-12, ctrl_den[idx].sum(axis=1))
    f_boot = ft_corr[idx].sum(axis=1) / np.maximum(1e-12, ft_den[idx].sum(axis=1))
    d_boot = f_boot - c_boot

    # Paired song-level Wilcoxon signed-rank test on songs with valid support in both
    valid = (ctrl_den > 0) & (ft_den > 0)
    diffs = (ft_corr[valid] / ft_den[valid]) - (ctrl_corr[valid] / ctrl_den[valid])
    nonzero = diffs[np.abs(diffs) > 1e-12]
    if nonzero.size >= 1:
        _, p_val = wilcoxon(nonzero, alternative="two-sided")
        p_val = float(p_val)
    else:
        p_val = 1.0

    return {
        "ctrl": ctrl_pt,
        "ctrl_ci_lo": float(np.percentile(c_boot, 2.5)),
        "ctrl_ci_hi": float(np.percentile(c_boot, 97.5)),
        "ft": ft_pt,
        "ft_ci_lo": float(np.percentile(f_boot, 2.5)),
        "ft_ci_hi": float(np.percentile(f_boot, 97.5)),
        "delta": delta_pt,
        "delta_ci_lo": float(np.percentile(d_boot, 2.5)),
        "delta_ci_hi": float(np.percentile(d_boot, 97.5)),
        "wilcoxon_p": p_val,
        "n_songs_valid": int(valid.sum()),
    }


def run_audit(
    ctrl_jam_dir: Path,
    ft_jam_dir: Path,
    refs_dir: Path,
    *,
    n_boot: int = 1000,
    seed: int = 42,
    out_report: Path | None = None,
    out_json: Path | None = None,
) -> dict[str, Any]:
    ctrl_files = {p.name: p for p in sorted(ctrl_jam_dir.glob("*.lab"))}
    ft_files = {p.name: p for p in sorted(ft_jam_dir.glob("*.lab"))}
    ref_files = {p.name: p for p in sorted(refs_dir.glob("*.lab"))}

    common = sorted(set(ctrl_files) & set(ft_files) & set(ref_files))
    if not common:
        raise FileNotFoundError(
            f"No overlapping .lab files found across ctrl={ctrl_jam_dir}, ft={ft_jam_dir}, refs={refs_dir}"
        )

    metric_names = [m[0] for m in METRICS] + ["S_under", "S_over", "S_seg"]
    ctrl_corr = {m: np.zeros(len(common), dtype=np.float64) for m in metric_names}
    ctrl_den = {m: np.zeros(len(common), dtype=np.float64) for m in metric_names}
    ft_corr = {m: np.zeros(len(common), dtype=np.float64) for m in metric_names}
    ft_den = {m: np.zeros(len(common), dtype=np.float64) for m in metric_names}

    for i, fname in enumerate(common):
        c_res = evaluate_song_pair(ref_files[fname], ctrl_files[fname])
        f_res = evaluate_song_pair(ref_files[fname], ft_files[fname])
        for m in metric_names:
            ctrl_corr[m][i], ctrl_den[m][i] = c_res[m]
            ft_corr[m][i], ft_den[m][i] = f_res[m]

    summary: dict[str, Any] = {
        "n_songs": len(common),
        "n_boot": n_boot,
        "seed": seed,
        "ctrl_jam_dir": str(ctrl_jam_dir),
        "ft_jam_dir": str(ft_jam_dir),
        "metrics": {},
    }

    lines = [
        f"=== Statistical Rigor & Segmentation Audit ({len(common)} Paired Songs, {n_boot} Bootstrap Resamples) ===",
        f"Control    : {ctrl_jam_dir}",
        f"Fine-Tuned : {ft_jam_dir}",
        "",
        f"{'Metric':<14} {'Control (95% CI)':>24} {'Fine-Tuned (95% CI)':>24} {'Delta (95% CI)':>24} {'Wilcoxon p':>12}",
        "-" * 102,
    ]

    for m in metric_names:
        st = _bootstrap_paired_wcsr(
            ctrl_corr[m], ctrl_den[m], ft_corr[m], ft_den[m], n_boot=n_boot, seed=seed
        )
        summary["metrics"][m] = st
        sig = "***" if st["wilcoxon_p"] < 0.001 else ("**" if st["wilcoxon_p"] < 0.01 else ("*" if st["wilcoxon_p"] < 0.05 else ""))
        lines.append(
            f"{m:<14} "
            f"{100*st['ctrl']:6.2f}% [{100*st['ctrl_ci_lo']:5.2f},{100*st['ctrl_ci_hi']:5.2f}]  "
            f"{100*st['ft']:6.2f}% [{100*st['ft_ci_lo']:5.2f},{100*st['ft_ci_hi']:5.2f}]  "
            f"{100*st['delta']:+6.2f}% [{100*st['delta_ci_lo']:+5.2f},{100*st['delta_ci_hi']:+5.2f}]  "
            f"{st['wilcoxon_p']:9.2e} {sig}"
        )

    report_text = "\n".join(lines) + "\n"
    print(report_text)

    if out_report is not None:
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(report_text, encoding="utf-8")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ctrl_jam_dir", required=True, help="Control HMM output jam/ directory")
    parser.add_argument("--ft_jam_dir", required=True, help="Fine-Tuned HMM output jam/ directory")
    parser.add_argument(
        "--refs_dir",
        default=str(REPO_ROOT / "chord_data_1217" / "chordlab"),
        help="Ground-truth chordlab directory (default: chord_data_1217/chordlab)",
    )
    parser.add_argument("--n_boot", type=int, default=1000, help="Bootstrap iterations (default: 1000)")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed (default: 42)")
    parser.add_argument("--out_report", default=None, help="Output text report path")
    parser.add_argument("--out_json", default=None, help="Output JSON path")
    args = parser.parse_args()

    run_audit(
        Path(args.ctrl_jam_dir),
        Path(args.ft_jam_dir),
        Path(args.refs_dir),
        n_boot=args.n_boot,
        seed=args.seed,
        out_report=Path(args.out_report) if args.out_report else None,
        out_json=Path(args.out_json) if args.out_json else None,
    )


if __name__ == "__main__":
    main()
