# ChordFormer Real Dataset Control Pipeline Guide
**Non-Artificial 1,217 Corpus: Storage & Weight Preparation → Confound-Free 5-Fold Control Training `(0.5, 10.0)` → Zero-Calibration Multi-Head & MIREX Evaluation**

This guide provides the complete execution procedure for training and evaluating the **Real-Only 1,217 ChordFormer Control** (no synthetic or artificial data). Every 1,217 data-processing, storage, fold-splitting, loss, checkpoint-selection, and evaluation step below is **strictly 1-to-1 identical** to `pretrained-dataset-ablations:PIPELINE.md` so pretrained initialization is the sole variable tested.

---

## 0. Prerequisites & Environment

```bash
conda activate chordformer-bench
export CHORDFORMER_GPU=0   # Optional: set target GPU index (0 by default)
```

* **Working directory:** Run all commands from the root of the `ChordFormer-Artificial-Dataset-Benchmarking` repository (`.`).
* **Real 1,217 Dataset:** 1,217 tracks placed in `chord_data_1217/` (configured by `JAM_DATASET_PATH` in `settings.py` and loaded by `new_datasets.py`), split deterministically by `train_eval_test_split.py` (seed `20190326`, 730–731 train / 243 val / 243–244 test per fold).

---

## Real Control Pipeline Overview

```
                      [ Raw Real 1,217 Audio & Chord Annotations ]
                                         │
                                         ▼
                                storage_creation.py
                        helpers/recompute_fold_weights.py
                                         │
                        ┌────────────────┼────────────────┐
                        ▼                ▼                ▼
             dataset/jams_cqt.h5d  dataset/jams_xchord.h5d  data/cross_subpart_weight{0..4}.pkl
             (252-bin CQT)         (6-head add_13 labels)   (5-fold frequency counters)
                        │                │                │
                        └────────────────┼────────────────┘
                                         │
                   ┌─────────────────────┴─────────────────────┐
                   │                                           │
                   ▼ (Regime A — Primary: Pure Akram (0.5,10)) ▼ (Regime B — Optional Legacy: (1.0,1.0))
      python confor_head16.py {0..4}              python confor_head16.py {0..4}
      --power 0.5 --max_clip 10.0                 --power 0.0 --max_clip 1.0 --min_clip 1.0
      --no_b7_clamp --no_triad_clamp              --no_b7_clamp --no_triad_clamp
      --no_ninth_clamp --batch_size 36            --no_ninth_clamp --batch_size 36
      --val_metric loss --early_end_epochs 5      --val_metric loss --early_end_epochs 5
      --no_load_checkpoint                        --no_load_checkpoint
                   │                                           │
                   ▼                                           ▼
      cache_data/chordformer_head16_ctrl_v7_s*.best.sdict  cache_data/chordformer_head16_ctrl_unweighted_s*.best.sdict
                   │                                           │
                   └─────────────────────┬─────────────────────┘
                                         ▼
             eval_heads.py --tau 0.0 --crf_penalty 2.0 (6-Head CRF + CSV Confusion Matrices)
             val_chordformer_head16.py + test_for_all_mirex.py (12 HMM MIREX / WCSR Metrics)
             helpers/evaluate_synth_vs_baseline.py (1-to-1 Gain Comparison vs. Fine-Tuned)
```

---

## Step 1: Build Real (1,217) Dataset Storage & Fold Weights

> **1-to-1 Parity Guarantee:** This step is **identical** to Step 1 in `pretrained-dataset-ablations:PIPELINE.md`. Both Control and Pretrain+Fine-Tune use the exact same `dataset/jams_cqt.h5d`, `dataset/jams_xchord.h5d`, `data/cross_subpart_weight{0..4}.pkl`, `complex_chord.py` (`maj6/min6/6 → ThirteenthTypes.add_13`, `dim7 → SeventhTypes.add_bb7`, `triad_limit=8`), and `train_eval_test_split.py` 5-fold splits.

### 1.1 Place the 1,217-Song Corpus Before Storage Creation
Following the upstream ChordFormer dataset layout (`settings.py`: `JAM_DATASET_PATH = 'chord_data_1217'`), place the 1,217-song benchmark corpus at `chord_data_1217/` in the repository root (or update `JAM_DATASET_PATH` in `settings.py` to your workspace-relative or custom path) with the following structure:

```text
chord_data_1217/
    audio/
        filelist.txt
        <song_name>.mp3
        ...
    references_v2/
        <song_name>.jams
        ...
    chordlab/
        <song_name>.lab
        ...
```

* Each line in `chord_data_1217/audio/filelist.txt` lists one track (`new_datasets.py:create_jam_dataset()` reads `os.path.basename(line.strip())`, so the basename must match `<song_name>.mp3` inside `audio/`).
* Every listed track must have a matching JAMS annotation in `chord_data_1217/references_v2/<song_name>.jams` and Harte chord label file in `chord_data_1217/chordlab/<song_name>.lab` (1,217 tracks total).

### 1.2 Extract Real CQT/Label HDF5 Stores & Recompute 5-Fold Weights

```bash
# Full build (CQT spectrograms + 6-head chord labels)
python storage_creation.py

# Fast label-only rebuild (~15-30s, preserves existing dataset/jams_cqt.h5d):
python storage_creation.py --rebuild_labels_only

# Recompute 5-fold class frequency counters directly from dataset/jams_xchord.h5d:
python helpers/recompute_fold_weights.py
```

### Outputs Created:
* `dataset/jams_cqt.h5d`: Constant-Q Transform features (288 extracted bins sliced to 252 bins with pitch-shift windowing, 36 bins/octave, `sr=22050`, `hop_length=512`).
* `dataset/jams_xchord.h5d`: Frame-aligned 6-head ground-truth label matrix (`complex_chord.py`, Akram `add_13` taxonomy + `triad_limit=8`):
  1. `Head 0`: Root + Triad quality (97 classes: `N` + 8 qualities `maj, min, sus4, sus2, dim, aug, 5, 1` × 12 roots)
  2. `Head 1`: Bass pitch class (13 classes: `N` + 12 pitch classes)
  3. `Head 2`: 7th Extension (4 classes: `N`, `7`, `b7`, `bb7` — `dim7` only)
  4. `Head 3`: 9th Extension (4 classes: `N`, `9`, `#9`, `b9`)
  5. `Head 4`: 11th Extension (3 classes: `N`, `11`, `#11`)
  6. `Head 5`: 13th Extension (3 classes: `N`, `13` incl. `maj6/min6/6`, `b13`)
* `data/cross_subpart_weight{0..4}.pkl`: Exact per-fold class-count counters over `get_train_set_ids(fold)` (verified by `tests/test_confound_free_pipeline.py`).

---

## Step 2: 5-Fold Real-Only Control Training (`confor_head16.py`)

> **1-to-1 Fine-Tuning Parity:** Uses the exact same `confor_head16.py` backbone (`NL=4, d=256, H=16, GroupNorm, conv-first, AdamW, bfloat16`), pure Akram `ReweightedLoss(power=0.5, max_clip=10.0)` with **all 3 local heuristic floor clamps OFF**, `batch_size=36`, `--val_metric loss`, `early_end_epochs=5`, and uniform LR as Stage 2 in `pretrained-dataset-ablations:PIPELINE.md`.

### Regime A (Primary): Pure Akram Reweighted Control `(0.5, 10.0)` — Zero Clamps

Applies Akram et al.'s exact square-root inverse-frequency weighting $w_k = \min((\max_j N_j / N_k)^{0.5}, 10.0)$ with all 3 local heuristic clamps OFF. Always capture stdout and wall-clock time to `logs/` for the training-curve & compute-transparency audit in Step 5:

```bash
mkdir -p logs

# Single fold (e.g. Fold 0)
/usr/bin/time -f "ELAPSED=%E" python confor_head16.py 0 \
  --power 0.5 --max_clip 10.0 \
  --no_b7_clamp --no_triad_clamp --no_ninth_clamp \
  --batch_size 36 --val_metric loss --early_end_epochs 5 \
  --save_name "chordformer_head16_ctrl_v7_s0" \
  --no_load_checkpoint 2>&1 | tee logs/ctrl_v7_s0.log

# All 5 folds sequentially:
for fold in 0 1 2 3 4; do
  /usr/bin/time -f "ELAPSED=%E" python confor_head16.py $fold \
    --power 0.5 --max_clip 10.0 \
    --no_b7_clamp --no_triad_clamp --no_ninth_clamp \
    --batch_size 36 --val_metric loss --early_end_epochs 5 \
    --save_name "chordformer_head16_ctrl_v7_s${fold}" \
    --no_load_checkpoint 2>&1 | tee "logs/ctrl_v7_s${fold}.log"
done
```

* **Saved Checkpoints:** `cache_data/chordformer_head16_ctrl_v7_s{0..4}.best.sdict`
* **Saved Logs:** `logs/ctrl_v7_s{0..4}.log`
* **LR Schedule:** `{1e-3: 28, 1e-4: 15, 1e-5: 10, 1e-6: 5}` with `early_end_epochs=5` (trains strictly to validation convergence).

### Regime B (Optional Companion): Unweighted Control `(1.0, 1.0)`

Clips every class weight to `1.0` (standard unweighted cross-entropy across all 6 heads):

```bash
mkdir -p logs
for fold in 0 1 2 3 4; do
  /usr/bin/time -f "ELAPSED=%E" python confor_head16.py $fold \
    --power 0.0 --max_clip 1.0 --min_clip 1.0 \
    --no_b7_clamp --no_triad_clamp --no_ninth_clamp \
    --batch_size 36 --val_metric loss --early_end_epochs 5 \
    --save_name "chordformer_head16_ctrl_unweighted_s${fold}" \
    --no_load_checkpoint 2>&1 | tee "logs/ctrl_unweighted_s${fold}.log"
done
```

* **Saved Checkpoints:** `cache_data/chordformer_head16_ctrl_unweighted_s{0..4}.best.sdict`

### Regime C (ISMIR Reviewer Check): Fold-0 Extended-Epoch / Equal-Compute Control

Refutes the reviewer objection *"Control might have matched Fine-Tuned if trained for more epochs/steps."* Runs Fold 0 with `2×` epoch budget (`--epoch_mult 2`) and relaxed early stopping (`--early_end_epochs 20`) to verify that real-only validation loss strictly plateaus (or overfits) rather than continuing to climb:

```bash
mkdir -p logs
/usr/bin/time -f "ELAPSED=%E" python confor_head16.py 0 \
  --power 0.5 --max_clip 10.0 \
  --no_b7_clamp --no_triad_clamp --no_ninth_clamp \
  --batch_size 36 --val_metric loss \
  --early_end_epochs 20 --epoch_mult 2 \
  --save_name "chordformer_head16_ctrl_v7_s0_extended" \
  --no_load_checkpoint 2>&1 | tee logs/ctrl_v7_s0_extended.log
```

* **Saved Checkpoint & Log:** `cache_data/chordformer_head16_ctrl_v7_s0_extended.best.sdict` and `logs/ctrl_v7_s0_extended.log`

---

## Step 3: Identical Zero-Calibration 5-Fold Evaluation (`--tau 0.0`)

Uses the **exact same evaluation commands and decoder penalties** as `pretrained-dataset-ablations:PIPELINE.md` (`eval_heads.py` `τ_crf=2.0`, `--tau 0.0`, no bias calibration; `xhmm_ismir.py` `τ_crf=30.0`), evaluated from the exact same 5 checkpoints:

### 3.1 6-Head CRF Out-of-Fold Evaluation & Confusion Matrices
```bash
mkdir -p evals cf_mats
python eval_heads.py \
  --model_pattern "chordformer_head16_ctrl_v7_s%d.best" \
  --crf_penalty 2.0 \
  --tau 0.0 \
  --save_path evals/eval_heads_ctrl_v7_oof_report.txt \
  --cm_dir cf_mats/confusion_matrices_ctrl_v7_oof
```

### 3.2 Standard MIREX / WCSR Evaluation (Out-of-Fold HMM Decoding)
```bash
python val_chordformer_head16.py "chordformer_head16_ctrl_v7_s%d.best" full --n_jobs 12
python test_for_all_mirex.py "output/output_chordformer_head16_ctrl_v7_s%d.best_hmm_full/jam/"
mv eval_results.txt evals/eval_mirex_ctrl_v7_results.txt
mv eval_detailed_breakdown.txt evals/eval_mirex_ctrl_v7_breakdown.txt
mv confusion_matrix.png cf_mats/confusion_matrix_ctrl_v7.png
mv confusion_matrix.pdf cf_mats/confusion_matrix_ctrl_v7.pdf
```

---

## Step 4: Compare Performance Gains Against Pretrained+Fine-Tuned

```bash
python helpers/evaluate_synth_vs_baseline.py \
  --baseline evals/eval_heads_ctrl_v7_oof_report.txt \
  --synth evals/eval_heads_synth_ft_v7_oof_report.txt \
  --out evals/eval_comparison_v7_summary.txt
```

---

## Step 5: ISMIR Reviewer-Rigor Audits

Run these audits to generate the zero-leakage Fold-0 CQT reference (Figure 2), Control convergence/compute logs, and paired statistical significance tables (`plans/MASTER_PLAN.html`):

### 5.1 Zero-Leakage Fold-0 Training-Split Real CQT Reference (730 Songs, For Figure 2)
```bash
python helpers/fold0_cqt_reference.py --fold 0 --out_json evals/real_fold0_train_cqt_ref.json
```

### 5.2 Control Training Curves, Gradient Steps & GPU-Hour Compute Transparency
Run standalone on Control + Extended-Epoch Control logs immediately after Step 2 (or pass `--pretrain_logs` and `--ft_logs` as well once `pretrained-dataset-ablations` finishes for the combined Figure):
```bash
# Control-only convergence & extended-epoch plateau audit:
python helpers/training_curve_audit.py \
  --ctrl_logs logs/ctrl_v7_s0.log logs/ctrl_v7_s1.log logs/ctrl_v7_s2.log logs/ctrl_v7_s3.log logs/ctrl_v7_s4.log \
  --extended_ctrl_logs logs/ctrl_v7_s0_extended.log \
  --out_report evals/training_curves_compute_ctrl_v7.txt \
  --out_json evals/training_curves_compute_ctrl_v7.json \
  --out_plot evals/training_curves_ctrl_v7.pdf

# Combined Control vs. Pretrain + Fine-Tune figure (once both branches have logs):
python helpers/training_curve_audit.py \
  --pretrain_logs logs/pretrain_v7.log \
  --ctrl_logs logs/ctrl_v7_s0.log logs/ctrl_v7_s1.log logs/ctrl_v7_s2.log logs/ctrl_v7_s3.log logs/ctrl_v7_s4.log \
  --extended_ctrl_logs logs/ctrl_v7_s0_extended.log \
  --ft_logs logs/ft_v7_s0.log logs/ft_v7_s1.log logs/ft_v7_s2.log logs/ft_v7_s3.log logs/ft_v7_s4.log \
  --out_report evals/training_curves_compute_v7.txt \
  --out_json evals/training_curves_compute_v7.json \
  --out_plot evals/training_curves_v7.pdf
```

### 5.3 Song-Level Bootstrap 95% CIs, Paired Wilcoxon $p$-Values & Segmentation ($S_{\text{under}}, S_{\text{over}}$)
Once HMM `.lab` predictions exist for both Control and Fine-Tuned `v7`:
```bash
python helpers/statistical_rigor_audit.py \
  --ctrl_jam_dir "output/output_chordformer_head16_ctrl_v7_s%d.best_hmm_full/jam/" \
  --ft_jam_dir "output/output_chordformer_head16_synth_ft_v7_s%d.best_hmm_full/jam/" \
  --n_boot 1000 --seed 42 \
  --out_report evals/stat_rigor_ctrl_vs_ft_v7.txt \
  --out_json evals/stat_rigor_ctrl_vs_ft_v7.json
```

---

## Output Directory Convention

| Directory | Contents |
| :--- | :--- |
| `dataset/` | HDF5 feature & label datasets (`jams_cqt.h5d`, `jams_xchord.h5d`) |
| `cache_data/` | Model checkpoints (`.sdict`) and extractor caches (`CQTV2/`, `FrameCount/`) |
| `logs/` | Saved training stdout & timing logs (`ctrl_v7_s*.log`, `ctrl_v7_s0_extended.log`) for curve & compute audits |
| `output/` | HMM-decoded `.lab` chord predictions (`output_<model>_hmm_<dict>/jam/`) |
| `evals/` | All evaluation reports, statistical rigor tables, training-curve figures, and Fold-0 CQT reference JSONs |
| `cf_mats/` | All CSV confusion matrix directories (`confusion_matrices_*/`) and MIREX confusion matrix plots (`confusion_matrix_*.png/.pdf`) |
| `helpers/` | Supporting utilities (`recompute_fold_weights.py`, `statistical_rigor_audit.py`, `weight_drift_audit.py`, `training_curve_audit.py`, `fold0_cqt_reference.py`, `evaluate_synth_vs_baseline.py`) |
| `tests/` | Regression & Akram-parity test suite (`pytest -v tests/test_confound_free_pipeline.py`) |
