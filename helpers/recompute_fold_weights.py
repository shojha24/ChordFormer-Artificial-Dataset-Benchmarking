#!/usr/bin/env python3
"""Recompute data/cross_subpart_weight{0..4}.pkl directly from dataset/jams_xchord.h5d.

Matches Akram et al.'s ChordFormer (mwaseemrandhawa/ChordFormer) exact fold-level
class-count layout so Head 1-6 ReweightedLoss weights have zero stale mismatch with
complex_chord.py (including maj6/min6/6 -> ThirteenthTypes.add_13 and triad_limit=8).
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from complex_chord import ChordTypeLimit, complex_chord_chop_list
from train_eval_test_split import get_train_set_ids

CHORD_LIMIT = ChordTypeLimit(
    triad_limit=8,
    seventh_limit=3,
    ninth_limit=3,
    eleventh_limit=2,
    thirteenth_limit=2,
)


def compute_fold_counter(
    feature: np.ndarray,
    starts: np.ndarray,
    lengths: np.ndarray,
    train_ids: np.ndarray,
    *,
    chord_limit: ChordTypeLimit = CHORD_LIMIT,
) -> list[list[int]]:
    """Compute 6-head class-count counters for one fold's training split."""
    c0 = np.zeros(chord_limit.triad_limit + 1, dtype=np.int64)
    c1 = np.zeros(2, dtype=np.int64)
    c2 = np.zeros(chord_limit.seventh_limit + 1, dtype=np.int64)
    c3 = np.zeros(chord_limit.ninth_limit + 1, dtype=np.int64)
    c4 = np.zeros(chord_limit.eleventh_limit + 1, dtype=np.int64)
    c5 = np.zeros(chord_limit.thirteenth_limit + 1, dtype=np.int64)

    for idx in train_ids:
        arr = complex_chord_chop_list(
            feature[starts[idx] : starts[idx] + lengths[idx]], chord_limit
        )
        # Head 0 (Triad): N stays class 0 across all 12 pitch shifts (x12);
        # each non-N triad rotates uniformly across 12 root pitch classes (x1 per root).
        t = arr[:, 0]
        c0[0] += int((t == 0).sum()) * 12
        pos = t[t > 0]
        if pos.size:
            q_idx = ((pos - 1) // 12) + 1
            for q in range(1, chord_limit.triad_limit + 1):
                c0[q] += int((q_idx == q).sum())

        # Head 1 (Bass): -1 (N) stays class 0 across all 12 shifts (x12);
        # non-N bass rotates across 12 pitch classes (x1 per class).
        b = arr[:, 1]
        c1[0] += int((b == -1).sum()) * 12
        c1[1] += int((b >= 0).sum())

        # Heads 2..5 (7th, 9th, 11th, 13th): pitch-shift invariant.
        for head_col, ctr in ((2, c2), (3, c3), (4, c4), (5, c5)):
            v = arr[:, head_col]
            for j in range(len(ctr)):
                ctr[j] += int((v == j).sum())

    return [c.tolist() for c in (c0, c1, c2, c3, c4, c5)]


def recompute_all_folds(
    h5d_path: Path = REPO_ROOT / "dataset" / "jams_xchord.h5d",
    out_dir: Path = REPO_ROOT / "data",
    *,
    dry_run: bool = False,
) -> list[list[list[int]]]:
    if not h5d_path.is_file():
        raise FileNotFoundError(f"Real label storage not found: {h5d_path}")

    with h5py.File(h5d_path, "r") as f:
        feature = f["feature"][:]
        starts = f["start"][:]
        lengths = f["length"][:]

    out_dir.mkdir(parents=True, exist_ok=True)
    all_counters = []
    for fold in range(5):
        train_ids = get_train_set_ids(fold)
        counter = compute_fold_counter(feature, starts, lengths, train_ids)
        all_counters.append(counter)
        out_path = out_dir / f"cross_subpart_weight{fold}.pkl"
        if not dry_run:
            with out_path.open("wb") as f:
                pickle.dump(counter, f)
        print(
            f"Fold {fold} ({len(train_ids)} songs) -> {out_path.name}: "
            f"7th={counter[2]} | 13th={counter[5]}"
        )
    return all_counters


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--h5d",
        default=str(REPO_ROOT / "dataset" / "jams_xchord.h5d"),
        help="Path to jams_xchord.h5d (default: dataset/jams_xchord.h5d)",
    )
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "data"),
        help="Output directory for cross_subpart_weight{0..4}.pkl (default: data/)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print counters without writing .pkl files")
    args = parser.parse_args()
    recompute_all_folds(Path(args.h5d), Path(args.out_dir), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
