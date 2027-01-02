#!/usr/bin/env python3
"""Zero-leakage Fold-0 Training-Split Real CQT & Label Reference Audit (730 songs).

Computes exact 288-bin CQTV2 spectral band stats (global mean/std, Bass 0:72, Mid
72:180, High 180:288, N-frame mean, chord-vs-N contrast Delta_N, and N-frame share)
strictly on Fold 0's training split (get_train_set_ids(0), 730 songs) — never test
folds — for ISMIR Figure 2 and Section 3.6 calibration reporting.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train_eval_test_split import get_train_set_ids


def compute_fold0_cqt_reference(
    cqt_h5_path: Path = REPO_ROOT / "dataset" / "jams_cqt.h5d",
    xchord_h5_path: Path = REPO_ROOT / "dataset" / "jams_xchord.h5d",
    *,
    fold: int = 0,
    out_json: Path | None = None,
) -> dict[str, Any]:
    if not cqt_h5_path.is_file() or not xchord_h5_path.is_file():
        raise FileNotFoundError(f"Missing HDF5 storage: {cqt_h5_path} or {xchord_h5_path}")

    train_ids = get_train_set_ids(fold)

    total_frames = 0
    sum_all = 0.0
    sum_sq_all = 0.0
    sum_bass = 0.0
    sum_mid = 0.0
    sum_high = 0.0
    n_frames = 0
    sum_n = 0.0
    chord_frames = 0
    sum_chord = 0.0

    with h5py.File(cqt_h5_path, "r") as fc, h5py.File(xchord_h5_path, "r") as fx:
        c_feat = fc["feature"]
        c_starts = fc["start"][:]
        c_lens = fc["length"][:]
        x_feat = fx["feature"]
        x_starts = fx["start"][:]
        x_lens = fx["length"][:]

        for idx in train_ids:
            L = min(int(c_lens[idx]), int(x_lens[idx]))
            # jams_cqt.h5d stores float32 CQTV2 values scaled into int16/float
            cqt = c_feat[c_starts[idx] : c_starts[idx] + L].astype(np.float64)
            # Detect whether stored as float [-1,0] or int16
            if np.abs(cqt).max() > 5.0:
                cqt = cqt / 100.0
            xc = x_feat[x_starts[idx] : x_starts[idx] + L]
            triad = xc[:, 0]

            nb = cqt.shape[1]
            total_frames += L
            sum_all += float(cqt.sum())
            sum_sq_all += float((cqt * cqt).sum())
            sum_bass += float(cqt[:, :72].mean(axis=1).sum())
            sum_mid += float(cqt[:, 72:180].mean(axis=1).sum())
            sum_high += float(cqt[:, 180:].mean(axis=1).sum())

            n_mask = triad == 0
            c_mask = triad > 0
            if n_mask.any():
                n_frames += int(n_mask.sum())
                sum_n += float(cqt[n_mask].mean(axis=1).sum())
            if c_mask.any():
                chord_frames += int(c_mask.sum())
                sum_chord += float(cqt[c_mask].mean(axis=1).sum())

    denom = max(1, total_frames * nb)
    mean_all = sum_all / denom
    var_all = max(0.0, (sum_sq_all / denom) - (mean_all * mean_all))
    std_all = float(np.sqrt(var_all))
    mean_bass = sum_bass / max(1, total_frames)
    mean_mid = sum_mid / max(1, total_frames)
    mean_high = sum_high / max(1, total_frames)
    mean_n = sum_n / max(1, n_frames)
    mean_chord = sum_chord / max(1, chord_frames)
    delta_n = mean_chord - mean_n
    n_share = n_frames / max(1, n_frames + chord_frames)

    stats = {
        "split": f"fold{fold}_train_only",
        "n_songs": int(len(train_ids)),
        "total_frames": int(total_frames),
        "n_bins": int(nb),
        "cqt_mean": round(mean_all, 5),
        "cqt_std": round(std_all, 5),
        "cqt_bass": round(mean_bass, 5),
        "cqt_mid": round(mean_mid, 5),
        "cqt_high": round(mean_high, 5),
        "n_mean": round(mean_n, 5),
        "chord_mean": round(mean_chord, 5),
        "delta_n": round(delta_n, 5),
        "n_frame_share": round(n_share, 5),
    }

    print(f"=== Real CQT Reference (Fold {fold} Train Split ONLY: {len(train_ids)} songs, {total_frames:,} frames) ===")
    for k, v in stats.items():
        if k not in ("split", "n_songs", "total_frames", "n_bins"):
            print(f"  {k:<16}: {v}")

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote Fold-{fold} train-only CQT reference -> {out_json}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cqt_h5", default=str(REPO_ROOT / "dataset" / "jams_cqt.h5d"))
    parser.add_argument("--xchord_h5", default=str(REPO_ROOT / "dataset" / "jams_xchord.h5d"))
    parser.add_argument("--fold", type=int, default=0, help="Fold index whose training split is measured (default: 0)")
    parser.add_argument("--out_json", default="evals/real_fold0_train_cqt_ref.json")
    args = parser.parse_args()

    compute_fold0_cqt_reference(
        Path(args.cqt_h5),
        Path(args.xchord_h5),
        fold=args.fold,
        out_json=Path(args.out_json) if args.out_json else None,
    )


if __name__ == "__main__":
    main()
