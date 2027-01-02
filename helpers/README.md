# Helper & Analysis Scripts

The repository root exposes the core ChordFormer ACR pipeline:
- **Storage:** `storage_creation.py`, `convert_synth_labels.py`, `create_synth_storage.py`
- **Training:** `confor_head16.py` (Real-Only Control), `pretrain_synthetic.py` (Stage 1), `finetune_real_fold.py` (Stage 2)
- **Evaluation:** `eval_heads.py` (6-head CRF), `val_chordformer_head16.py` (HMM decoding), `test_for_all_mirex.py` (MIREX/WCSR)

Supporting utilities, weight builders, and ISMIR statistical/mechanistic audit scripts live here:
- **`recompute_fold_weights.py`** — Recomputes `data/cross_subpart_weight{0..4}.pkl` directly from `dataset/jams_xchord.h5d` (guarantees zero stale mismatch with `complex_chord.py`).
- **`statistical_rigor_audit.py`** — Computes song-level 1,000-iteration bootstrap 95% CIs, paired Wilcoxon signed-rank $p$-values across all 1,217 songs, and `mir_eval.chord` directional segmentation ($S_{\text{under}}, S_{\text{over}}, S_{\text{seg}}$) comparing Control vs. Fine-Tuned HMM outputs.
- **`weight_drift_audit.py`** — Measures Stage 1 → Stage 2 layer-wise (Conformer L0–L3) and 6-head cosine similarity & relative L2 weight drift across all 5 folds.
- **`training_curve_audit.py`** — Parses saved `logs/*.log` stdout trajectories to report total gradient steps, epochs, wall-clock GPU hours, and publication-ready colorblind-safe training curve plots (including extended-epoch Fold-0 Control checks).
- **`fold0_cqt_reference.py`** — Computes zero-leakage real CQT band & `N`-contrast reference stats strictly on Fold 0's 730 training songs (never test folds).
- **`calibrate_biases.py`** — Optional out-of-fold post-hoc logit bias calibration (intentionally unused in the 1-to-1 zero-calibration ISMIR protocol).
- **`evaluate_synth_vs_baseline.py`** — Compares 6-head CRF reports between baseline and fine-tuned runs.
- **`acqa.py` / `acqa_mir.py`** — Quality-only MIREX evaluation helpers.
- **`bar_plot.py`** — Class-wise recall bar-plot generator.
- **`chord_recognition.py`** — Standalone single-track inference script using a 5-fold ensemble.
