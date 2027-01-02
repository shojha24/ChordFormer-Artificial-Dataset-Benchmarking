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
        ("confor_head16.py", ["--no_b7_clamp", "--no_triad_clamp", "--no_ninth_clamp", "--val_metric", "--early_end_epochs", "--epoch_mult", "--no_load_checkpoint"]),
        ("finetune_real_fold.py", ["--no_b7_clamp", "--no_triad_clamp", "--no_ninth_clamp", "--val_metric", "--early_end_epochs", "--no_discriminative_lr"]),
        ("pretrain_synthetic.py", ["--batch_size", "--val_metric", "--early_end_epochs", "--no_load_checkpoint"]),
        ("storage_creation.py", ["--rebuild_labels_only"]),
        ("create_synth_storage.py", ["--num_songs"]),
        ("convert_synth_labels.py", ["--total_songs"]),
        ("eval_heads.py", ["--tau", "--crf_penalty"]),
        ("helpers/recompute_fold_weights.py", ["--dry-run"]),
        ("helpers/evaluate_synth_vs_baseline.py", ["--help"]),
        ("helpers/statistical_rigor_audit.py", ["--n_boot", "--ctrl_jam_dir", "--ft_jam_dir"]),
        ("helpers/weight_drift_audit.py", ["--pretrained_path", "--ft_pattern"]),
        ("helpers/training_curve_audit.py", ["--ctrl_logs", "--ft_logs", "--out_plot"]),
        ("helpers/fold0_cqt_reference.py", ["--fold", "--out_json"]),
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
    import helpers.statistical_rigor_audit
    import helpers.weight_drift_audit
    import helpers.training_curve_audit
    import helpers.fold0_cqt_reference

    assert callable(helpers.recompute_fold_weights.recompute_all_folds)
    assert callable(helpers.acqa_mir.majmin_quality_only)


def test_ismir_rigor_helpers_end_to_end(tmp_path):
    """End-to-end functional tests for statistical_rigor_audit, weight_drift_audit, and training_curve_audit."""
    from helpers.statistical_rigor_audit import run_audit
    from helpers.weight_drift_audit import run_weight_drift
    from helpers.training_curve_audit import run_curve_audit

    # 1. Statistical rigor & segmentation audit on synthetic paired .lab files
    refs = tmp_path / "refs"
    ctrl = tmp_path / "ctrl"
    ft = tmp_path / "ft"
    for d in (refs, ctrl, ft):
        d.mkdir()
    for i in range(6):
        (refs / f"song_{i}.lab").write_text("0.0 2.0 C:maj\n2.0 4.0 G:7\n4.0 6.0 A:min7\n")
        (ctrl / f"song_{i}.lab").write_text("0.0 2.0 C:maj\n2.0 4.0 G:maj\n4.0 6.0 A:min\n")
        (ft / f"song_{i}.lab").write_text("0.0 2.0 C:maj\n2.0 4.0 G:7\n4.0 6.0 A:min7\n")
    stat_res = run_audit(
        ctrl, ft, refs, n_boot=50, seed=42,
        out_report=tmp_path / "stat.txt", out_json=tmp_path / "stat.json",
    )
    assert stat_res["n_songs"] == 6
    assert stat_res["metrics"]["sevenths"]["ft"] > stat_res["metrics"]["sevenths"]["ctrl"]
    assert "S_under" in stat_res["metrics"] and "S_over" in stat_res["metrics"]
    assert (tmp_path / "stat.txt").is_file() and (tmp_path / "stat.json").is_file()

    # 2. Weight-drift audit on two real ChordNet state dicts
    net_pre = ChordNet(None)
    pre_path = tmp_path / "pre.sdict"
    torch.save({"net": net_pre.state_dict()}, pre_path)
    with torch.no_grad():
        net_pre.chordfor.output_layer.weight.add_(0.01)
    ft_path = tmp_path / "ft_s0.sdict"
    torch.save({"net": net_pre.state_dict()}, ft_path)
    drift_res = run_weight_drift(
        pre_path, str(ft_path),
        out_report=tmp_path / "drift.txt", out_json=tmp_path / "drift.json",
    )
    assert drift_res["aggregate"]["Conformer L0"]["rel_l2_mean"] == pytest.approx(0.0, abs=1e-6)
    assert drift_res["aggregate"]["Head 0 (R/T, 97)"]["rel_l2_mean"] > 0.0

    # 3. Training curve & compute audit on synthetic logs + plot generation
    log_a = tmp_path / "ctrl.log"
    log_b = tmp_path / "ft.log"
    log_a.write_text(
        "[0.001000, 100.00% (245/245)] val_loss: 2.400000 best_val_loss: inf | Rec: R/T: 20.0% | F1: R/T: 22.0% (Macro-F1: 35.0%) (0 epochs away)\n"
        "[0.000100, 100.00% (245/245)] val_loss: 2.100000 best_val_loss: 2.400000 | Rec: R/T: 28.0% | F1: R/T: 30.0% (Macro-F1: 42.5%) (0 epochs away)\n"
        "ELAPSED=0:45:00\n"
    )
    log_b.write_text(
        "[0.000100, 100.00% (245/245)] val_loss: 1.950000 best_val_loss: inf | Rec: R/T: 34.0% | F1: R/T: 36.0% (Macro-F1: 48.0%) (0 epochs away)\n"
        "ELAPSED=0:30:00\n"
    )
    curve_res = run_curve_audit(
        ctrl_logs=[log_a], ft_logs=[log_b],
        out_report=tmp_path / "curves.txt", out_json=tmp_path / "curves.json", out_plot=tmp_path / "curves.png",
    )
    assert curve_res["Real Control (0.5,10)"]["total_steps"] == 490
    assert curve_res["Real Control (0.5,10)"]["total_gpu_hours"] == pytest.approx(0.75, abs=1e-4)
    assert (tmp_path / "curves.png").is_file()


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


def test_relative_paths_and_no_hardcoded_home(tmp_path):
    """Ensure synthetic storage scripts and PIPELINE.md use relative sibling paths with zero /home/ hardcoding."""
    import convert_synth_labels
    import create_synth_storage

    for rel in ("PIPELINE.md", "convert_synth_labels.py", "create_synth_storage.py"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "/home/" not in text, f"Found hardcoded /home/ path in {rel}"

    assert not os.path.isabs(convert_synth_labels.GEN_ROOT)
    assert not os.path.isabs(convert_synth_labels.DEFAULT_OUT_LAB_DIR)
    assert not os.path.isabs(create_synth_storage.GEN_ROOT)
    assert not os.path.isabs(create_synth_storage.DEFAULT_LAB_DIR)
    assert "probabilistic-composition-generator" in convert_synth_labels.GEN_ROOT
    assert "probabilistic-composition-generator" in create_synth_storage.GEN_ROOT

    # Live relative-path smoke test when sibling generator output is present
    if os.path.isdir(convert_synth_labels.DEFAULT_POP_DIR) and os.path.isdir(create_synth_storage.DEFAULT_AUDIO_DIR):
        convert_synth_labels.convert_all(
            total_songs=2,
            pop_count=2,
            out_dir=str(tmp_path),
        )
        assert (tmp_path / "song_0.lab").is_file()
        assert (tmp_path / "song_1.lab").is_file()
        pool = create_synth_storage.create_synth_pool(
            num_songs=2,
            lab_dir=str(tmp_path),
        )
        assert len(pool.entries) == 2
