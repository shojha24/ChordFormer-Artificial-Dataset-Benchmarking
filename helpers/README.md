# Helper & Analysis Scripts

The repository root exposes the core ChordFormer ACR pipeline:
- **Storage:** `storage_creation.py`, `convert_synth_labels.py`, `create_synth_storage.py`
- **Training:** `confor_head16.py` (Real-Only Control), `pretrain_synthetic.py` (Stage 1), `finetune_real_fold.py` (Stage 2)
- **Evaluation:** `eval_heads.py` (6-head CRF), `val_chordformer_head16.py` (HMM decoding), `test_for_all_mirex.py` (MIREX/WCSR)

Supporting utilities, weight builders, and post-hoc / legacy analysis scripts live here:
- **`recompute_fold_weights.py`** — Recomputes `data/cross_subpart_weight{0..4}.pkl` directly from `dataset/jams_xchord.h5d` (guarantees zero stale mismatch with `complex_chord.py`).
- **`calibrate_biases.py`** — Optional out-of-fold post-hoc logit bias calibration (intentionally unused in the 1-to-1 zero-calibration ISMIR protocol).
- **`evaluate_synth_vs_baseline.py`** — Compares 6-head CRF reports between baseline and fine-tuned runs.
- **`acqa.py` / `acqa_mir.py`** — Quality-only MIREX evaluation helpers.
- **`bar_plot.py`** — Class-wise recall bar-plot generator.
- **`chord_recognition.py`** — Standalone single-track inference script using a 5-fold ensemble.
