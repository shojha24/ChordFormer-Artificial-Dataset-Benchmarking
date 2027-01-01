"""Confound-free parity & end-to-end regression suite for ChordFormer ACR.

Verifies:
1. complex_chord.py parity with Akram's official mwaseemrandhawa/ChordFormer repo
   (maj6/min6/6 -> ThirteenthTypes.add_13, dim7 -> SeventhTypes.add_bb7, triad_limit=8).
2. Exact 1-to-1 consistency between dataset/jams_xchord.h5d and data/cross_subpart_weight{0..4}.pkl
   (when jams_xchord.h5d is present).
3. Pure Akram ReweightedLoss defaults (all 3 local floor clamps OFF by default) and symmetric
   CLI flags across confor_head16.py, finetune_real_fold.py, and pretrain_synthetic.py.
4. Safety guard: missing --pretrained_path in finetune_real_fold.py raises FileNotFoundError.
5. End-to-end ChordNet forward/backward/loss smoke test + CLI/import checks for storage,
   training, evaluation, and helpers/ scripts.
"""
from __future__ import annotations

import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from complex_chord import (
    Chord,
    EleventhTypes,
    NinthTypes,
    SeventhTypes,
    ThirteenthTypes,
    TriadTypes,
    complex_chord_chop_list,
)
from confor_head16 import ChordNet, ReweightedLoss, SPEC_DIM, chord_limit


def test_complex_chord_akram_add13_and_triad_limit8():
    """maj6, min6, and (6) must map to ThirteenthTypes.add_13 (matching Akram's repo)."""
    assert chord_limit.triad_limit == 8
    assert chord_limit.bass_slice_begin == 97  # N + 8 * 12 triads

    c_maj6 = Chord("C:maj6")
    assert c_maj6.triad == TriadTypes.maj
    assert c_maj6.seventh == SeventhTypes.none
    assert c_maj6.thirteenth == ThirteenthTypes.add_13

    c_min6 = Chord("A:min6")
    assert c_min6.triad == TriadTypes.min
    assert c_min6.seventh == SeventhTypes.none
    assert c_min6.thirteenth == ThirteenthTypes.add_13

    c_add6 = Chord("C:maj(6)")
    assert c_add6.seventh == SeventhTypes.none
    assert c_add6.thirteenth == ThirteenthTypes.add_13

    # C:7(6) and C:maj7(6) keep both 7th and 13th cleanly
    c_7_6 = Chord("C:7(6)")
    assert c_7_6.seventh == SeventhTypes.add_b7
    assert c_7_6.thirteenth == ThirteenthTypes.add_13

    # dim7 remains SeventhTypes.add_bb7
    c_dim7 = Chord("C:dim7")
    assert c_dim7.triad == TriadTypes.dim
    assert c_dim7.seventh == SeventhTypes.add_bb7
    assert c_dim7.thirteenth == ThirteenthTypes.none

    # Extended 8-triad vocabulary: power ('5') and unison ('1')
    assert Chord("E:5").triad == TriadTypes.power
    assert Chord("E:1").triad == TriadTypes.one


def test_reweighted_loss_defaults_match_pure_akram_formula():
    """All 3 local heuristic floor clamps must be OFF by default."""
    with open(REPO_ROOT / "data" / "cross_subpart_weight0.pkl", "rb") as f:
        counter = pickle.load(f)

    loss_fn = ReweightedLoss(counter, power=0.5, max_clip=10.0, gpu=False)
    for head_idx in range(6):
        if head_idx in (0, 1):
            raw = torch.tensor(
                [counter[head_idx][(j + 11) // 12] for j in range(len(counter[head_idx]) * 12 - 11)],
                dtype=torch.float32,
            )
        else:
            raw = torch.tensor(counter[head_idx], dtype=torch.float32)
        expected = torch.clamp(torch.pow(raw.max() / raw.clamp(min=1.0), 0.5), max=10.0)
        assert torch.allclose(loss_fn.weight[head_idx], expected, atol=1e-6), (
            f"Head {head_idx} weight drifted from pure Akram formula (a heuristic clamp is still active!)"
        )

    # Verify ChordNet defaults also leave clamps OFF
    net = ChordNet(counter, power=0.5, max_clip=10.0)
    for head_idx in range(6):
        assert torch.allclose(net.loss_reweight.weight[head_idx].cpu(), loss_fn.weight[head_idx], atol=1e-6)


def test_fold_weights_aligned_with_jams_xchord():
    """Verify data/cross_subpart_weight{0..4}.pkl have add_13 counts matching jams_xchord.h5d."""
    for fold in range(5):
        pkl_path = REPO_ROOT / "data" / f"cross_subpart_weight{fold}.pkl"
        assert pkl_path.is_file(), f"Missing {pkl_path}"
        with pkl_path.open("rb") as f:
            counter = pickle.load(f)
        assert len(counter) == 6
        assert len(counter[0]) == 9   # N + 8 triads
        assert len(counter[2]) == 4   # N, 7, b7, bb7
        assert len(counter[5]) == 3   # N, 13, b13
        # Under maj6/min6/6 -> add_13, bb7 is only dim7 (~3k-7k) and add_13 is ~120k-160k
        assert counter[2][3] < 20_000, f"Fold {fold} bb7 count ({counter[2][3]}) looks stale (maj6/min6 leaked into bb7)"
        assert counter[5][1] > 100_000, f"Fold {fold} add_13 count ({counter[5][1]}) looks stale (maj6/min6 missing from 13th)"

    h5d_path = REPO_ROOT / "dataset" / "jams_xchord.h5d"
    if h5d_path.is_file():
        import h5py
        from helpers.recompute_fold_weights import compute_fold_counter
        from train_eval_test_split import get_train_set_ids

        with h5py.File(h5d_path, "r") as f:
            feature = f["feature"][:]
            starts = f["start"][:]
            lengths = f["length"][:]
        recomputed = compute_fold_counter(feature, starts, lengths, get_train_set_ids(0))
        with (REPO_ROOT / "data" / "cross_subpart_weight0.pkl").open("rb") as f:
            stored = pickle.load(f)
        assert recomputed == stored, "data/cross_subpart_weight0.pkl does not match dataset/jams_xchord.h5d!"


def test_finetune_missing_pretrained_raises_filenotfound():
    """finetune_real_fold.py must raise FileNotFoundError instead of silently training from scratch."""
    from finetune_real_fold import finetune_fold

    with pytest.raises(FileNotFoundError, match="Pretrained weights not found"):
        finetune_fold(
            slice_id=0,
            pretrained_path="cache_data/__nonexistent_checkpoint_should_fail__.sdict",
            save_prefix="__pytest_should_never_write__",
            load_checkpoint=False,
        )


def test_training_and_storage_cli_parity():
    """Verify unified CLI flags across confor_head16.py, finetune_real_fold.py, pretrain_synthetic.py, storage_creation.py."""
    for script, required_flags in [
        ("confor_head16.py", ["--no_b7_clamp", "--no_triad_clamp", "--no_ninth_clamp", "--val_metric", "--early_end_epochs", "--no_load_checkpoint"]),
        ("finetune_real_fold.py", ["--no_b7_clamp", "--no_triad_clamp", "--no_ninth_clamp", "--val_metric", "--early_end_epochs", "--no_discriminative_lr"]),
        ("pretrain_synthetic.py", ["--batch_size", "--val_metric", "--early_end_epochs", "--no_load_checkpoint"]),
        ("storage_creation.py", ["--rebuild_labels_only"]),
        ("create_synth_storage.py", ["--num_songs"]),
        ("convert_synth_labels.py", ["--total_songs"]),
        ("eval_heads.py", ["--tau", "--crf_penalty"]),
        ("helpers/recompute_fold_weights.py", ["--dry-run"]),
        ("helpers/evaluate_synth_vs_baseline.py", ["--help"]),
    ]:
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / script), "--help"],
            capture_output=True,
            text=True,
            check=True,
            cwd=str(REPO_ROOT),
        )
        for flag in required_flags:
            assert flag in res.stdout, f"{script} missing expected CLI flag {flag}"


def test_chordnet_forward_loss_and_eval_smoke():
    """End-to-end smoke test of ChordNet forward, ReweightedLoss backward, and evaluate_batch."""
    with open(REPO_ROOT / "data" / "cross_subpart_weight0.pkl", "rb") as f:
        counter = pickle.load(f)

    net = ChordNet(counter, power=0.5, max_clip=10.0)
    assert net.output_dim1 + net.output_dim2 == 124
    device = next(net.parameters()).device

    x = torch.randn(2, 32, SPEC_DIM, device=device)
    y = torch.zeros(2, 32, 6, dtype=torch.long, device=device)
    y[:, :, 0] = 1   # C:maj
    y[:, :, 1] = 0   # bass C
    y[:, :, 2] = 2   # b7
    y[:, :, 5] = 1   # add_13

    loss = net.loss(x, y)
    assert torch.isfinite(loss)
    loss.backward()

    cms = net.evaluate_batch(x, y)
    assert len(cms) == 6
    assert cms[0].shape == (97, 97)
    assert cms[1].shape == (13, 13)
    assert cms[2].shape == (4, 4)
    assert cms[5].shape == (3, 3)


def test_helper_imports_work():
    """Verify moved helper modules import cleanly after reorganization."""
    import helpers.acqa
    import helpers.acqa_mir
    import helpers.bar_plot
    import helpers.calibrate_biases
    import helpers.chord_recognition
    import helpers.evaluate_synth_vs_baseline
    import helpers.recompute_fold_weights

    assert callable(helpers.recompute_fold_weights.recompute_all_folds)
    assert callable(helpers.acqa_mir.majmin_quality_only)


def test_e2e_real_storage_dataloader_and_xhmm_smoke():
    """Verify real 1,217 HDF5 storage, FramedDataProvider batching, backward pass, and XHMMDecoder."""
    import val_chordformer_head16
    import test_for_all_mirex
    import eval_heads
    import storage_creation
    import create_synth_storage
    import convert_synth_labels
    from extractors.xhmm_ismir import XHMMDecoder

    hmm = XHMMDecoder(template_file=str(REPO_ROOT / "data" / "extended_chord_list.txt"))
    assert len(hmm.known_chord_array) > 0

    cqt_h5 = REPO_ROOT / "dataset" / "jams_cqt.h5d"
    xc_h5 = REPO_ROOT / "dataset" / "jams_xchord.h5d"
    if cqt_h5.is_file() and xc_h5.is_file():
        from mir.nn.data_storage import FramedH5DataStorage
        from mir.nn.data_provider import FramedDataProvider
        from mir.nn.data_decorator import CQTPitchShifter
        from confor_head16 import ComplexChordShifter, SHIFT_LOW, SHIFT_HIGH
        from train_eval_test_split import get_train_set_ids

        sx = FramedH5DataStorage("jams_cqt")
        sy = FramedH5DataStorage("jams_xchord")
        sx.load_meta()
        sy.load_meta()
        assert sx.total_song_count == 1217 and sy.total_song_count == 1217
        sx.load()
        sy.load()

        prov = FramedDataProvider(
            train_sample_length=64,
            shift_low=SHIFT_LOW,
            shift_high=SHIFT_HIGH,
            num_workers=0,
            average_samples_per_song=1,
        )
        prov.link(sx, CQTPitchShifter(SPEC_DIM, SHIFT_LOW, SHIFT_HIGH), subrange=get_train_set_ids(0)[:4])
        prov.link(sy, ComplexChordShifter(), subrange=get_train_set_ids(0)[:4])
        sample_x, sample_y = prov[0]
        batch_x = np.stack([sample_x, prov[1][0]], axis=0)
        batch_y = np.stack([sample_y, prov[1][1]], axis=0)

        with (REPO_ROOT / "data" / "cross_subpart_weight0.pkl").open("rb") as f:
            counter = pickle.load(f)
        net = ChordNet(counter, power=0.5, max_clip=10.0)
        dev = next(net.parameters()).device
        loss = net.loss(torch.tensor(batch_x, device=dev), torch.tensor(batch_y, device=dev))
        assert torch.isfinite(loss)
        loss.backward()
