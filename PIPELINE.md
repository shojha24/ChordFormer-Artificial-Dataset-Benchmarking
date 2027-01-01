# ChordFormer ACR: End-to-End Pipeline Guide
**Spec 19 Synthetic Pretraining (5,000 Songs, 85/15 Split) → Zero-Shot 1217 Diagnostics → Real Domain Fine-Tuning → Calibration & Multi-Head Evaluation**

This guide provides step-by-step instructions to reproduce the ChordFormer Automatic Chord Recognition (ACR) pipeline on the **Spec 19 5,000-song synthetic corpus** (see `/home/shojha/probabilistic-composition-generator/CORPUS_GEN_REFERENCE.md`):
1. Preparing real (1,217 songs) and synthetic (5,000 songs / ~500,000 chord events, 85% Pop/Rock + 15% Jazz) HDF5 storage datasets.
2. Running **Stage 1** synthetic pretraining with SpecAugment and the calibrated 7-epoch schedule.
3. Running **Stage 1.5** single-checkpoint **zero-shot evaluation** on all 1,217 real songs (6-head CRF + HMM MIREX/WCSR + confusion matrices) to audit sim-to-real transfer before fine-tuning.
4. Running **Stage 2** real-domain fine-tuning with **0%-floor annealed replay** (`15% → 7.5% → 0%`) and **relaxed discriminative learning rates** (`0.4×` bottom / `0.7×` top / `1.0×` head).
5. Running **Stage 3** out-of-fold post-hoc bias calibration (`calibrate_biases.py`) and full multi-head / MIREX-WCSR benchmarking.

---

## 0. Prerequisites & Environment

Activate the dedicated Conda environment and verify GPU availability:

```bash
conda activate chordformer-bench
export CHORDFORMER_GPU=0   # Optional: set target GPU index (0 by default)
```

Ensure the working directories and **Spec 19** 5k assets (generated via `CORPUS_GEN_REFERENCE.md`) are present:
* **Working root:** `/home/shojha/ChordFormer-Artificial-Dataset-Benchmarking`
* **Synthetic audio & labels:** `/home/shojha/probabilistic-composition-generator`
  * Audio: `gen/acr-conditions-5k/naturalistic/audio/song_*/mix.flac` (`0..4999`)
  * Pop/Rock labels (**85% = 4,250 songs**): `gen/acr-target-5k/pop-rock-labels/song_*.json` (`0..4249`)
  * Jazz labels (**15% = 750 songs**): `gen/acr-target-5k/jazz-labels/song_*.json` (`0..749`)
* **Key Spec 19 corpus properties:**
  * `--pop-rock-ratio 0.85`, `--bimodal-natural-ratio 0.60`, `--triad-target-scale 1.0`, `--sustained-inversion-rate 0.02`, `--no-chord-rate 0.045`, `--slice-inversions`.
  * Pop/Rock root-5th groove patterns retain whole-measure root-position labels (eliminating `/5` inversion inflation).
  * Third-masking & pentatonic melody constraints over `5`, `sus4`, `sus2`, and `1` chords; asymmetric tube overdrive (`--power-chord-distortion`) on `5` power-chord guitar tracks.
  * Multi-SoundFont rotation, split-band dry low-end reverb (`>150 Hz` wet), bass amp saturation, and studio production FX (`compand`, tape saturation, EQ tilt jitter, `-18 LUFS` normalization).

---

## Pipeline Overview

```
[ Step 1: Real 1217 Storage ]            [ Step 2: 5,000-Song Spec 19 Synthetic Storage ]
       storage_creation.py                       (clear stale CQT/FrameCount caches if audio changed!)
        │                                        convert_synth_labels.py --total_songs 5000 --pop_count 4250
        ▼                                        create_synth_storage.py --overwrite --num_songs 5000
   dataset/jams_cqt.h5d                                   │
   dataset/jams_xchord.h5d                                ▼
        │                                       dataset/synth_naturalistic_cqt.h5d (~21 GB)
        │                                       dataset/synth_naturalistic_xchord.h5d (~440 MB)
        │                                                 │
        │                        ┌────────────────────────┘
        │                        │ (Stage 1 Pretraining: 10,500 steps / 7 epochs, fresh weights)
        │                        ▼
        │              pretrain_synthetic.py --total_songs 5000 --save_name chordformer_head16_synth_pretrain_v3 --no_load_checkpoint
        │              - SpecAugment (Time & Frequency masking) + 12-semitone pitch shift
        │              - 4,500 train songs / 500 held-out val songs
        │              - Calibrated LR schedule ({1e-3: 4, 1e-4: 2, 1e-5: 1})
        │                        │
        │                        ▼
        │              cache_data/chordformer_head16_synth_pretrain_v3.best.sdict
        │                        │
        │        ┌───────────────┴────────────────────────┐
        │        │                                        │ (Stage 1.5 Zero-Shot Audit on 1,217 Real Songs)
        │        │                                        ▼
        │        │                              eval_heads.py --model_pattern "chordformer_head16_synth_pretrain_v3.best"
        │        │                              val_chordformer_head16.py "chordformer_head16_synth_pretrain_v3.best" full
        │        │                              test_for_all_mirex.py (Zero-Shot MIREX / WCSR & Confusion Matrices)
        │        │
        └────────┴───────────────┐
                                 │ (Stage 2 Fine-Tuning: 0%-Floor Annealed Replay + Relaxed Discrim LR)
                                 ▼
               finetune_real_fold.py -1 \
                 --pretrained_path cache_data/chordformer_head16_synth_pretrain_v3.best.sdict \
                 --save_prefix chordformer_head16_synth_ft_v3 \
                 --replay_ratio 0.15 --replay_floor 0.0 \
                 --lr_scale_bottom 0.4 --lr_scale_top 0.7 --lr_scale_head 1.0 \
                 --val_metric loss --no_load_checkpoint
               - Replay Curriculum: 15.0% (1e-4) → 7.5% (1e-5) → 0.0% real-prior calibration (1e-6)
               - Relaxed Discriminative LR (Bottom: 0.4x, Top: 0.7x, Head: 1.0x)
               - ReweightedLoss (power=0.5, max_clip=10.0, b7/triad/ninth clamps)
               - Fair 1-to-1 val_loss checkpoint selection
                                 │
                                 ▼
               cache_data/chordformer_head16_synth_ft_v3_s{0..4}.best.sdict
                                 │
                                 ▼ (Stage 3 Bias Calibration & Benchmarking)
               calibrate_biases.py (5-Fold Out-of-Fold Marginal / F1-Ascent Calibration)
               eval_heads.py (6-Head CRF Viterbi + CSV Confusion Matrices)
               evaluate_synth_vs_baseline.py (Gain vs. Real 1217 Baseline)
               val_chordformer_head16.py + test_for_all_mirex.py (HMM MIREX / WCSR)
```

---

## Step 1: Build Real (1217) Dataset Storage

If `dataset/jams_cqt.h5d` and `dataset/jams_xchord.h5d` do not exist, generate them:

```bash
python storage_creation.py
```

* **Output files created:**
  * `dataset/jams_cqt.h5d` (252-bin CQT spectrogram features for 1,217 songs)
  * `dataset/jams_xchord.h5d` (6-head ground-truth chord label matrices)
  * `data/cross_subpart_weight{0..4}.pkl` (Empirical class frequency counters for 5-fold cross-validation)

---

## Step 2: Build Artificial Dataset Storage (5,000 Songs, Spec 19 85/15 Split)

### 2.0 Clear Stale Synthetic Caches (Required Whenever Synthetic Audio Changes!)

> **Important:** `create_synth_storage.py --overwrite` only deletes `dataset/synth_naturalistic_*.h5d`. `CQTV2` and `FrameCount` reuse per-song `.cache` files on disk unless deleted first. **Only delete the `synth_naturalistic` subdirectories** (keep the parent directories intact to preserve the real 1,217 caches):

```bash
rm -rf cache_data/CQTV2/synth_naturalistic \
       cache_data/FrameCount/source=cqt/synth_naturalistic \
       data/synth_naturalistic_lab
```

*(If only `.json` labels changed and `mix.flac` audio is identical, you can skip removing `cache_data/CQTV2/synth_naturalistic` and `cache_data/FrameCount/source=cqt/synth_naturalistic`.)*

### 2.1 Convert Synthetic JSON Annotations to Harte `.lab` Files

Converts 5,000 Spec 19 song JSONs (auto-detected **4,250 Pop/Rock + 750 Jazz**, 85/15 split) into Harte `.lab` format with syntax normalization and slash-chord support:

```bash
python convert_synth_labels.py --total_songs 5000 --pop_count 4250
```
* **Output:** 5,000 files in `data/synth_naturalistic_lab/song_0.lab` ... `song_4999.lab`.
* *(Note: `convert_synth_labels.py` now auto-detects `--pop_count` from `pop-rock-labels/` by default, so passing `--pop_count 4250` is optional but explicit.)*

### 2.2 Extract CQTs and Build Synthetic HDF5 Storage

Extracts 252-bin Constant-Q Transforms across 16 parallel workers and packs features + 6-head labels into HDF5:

```bash
python create_synth_storage.py --overwrite --num_songs 5000 --num_workers 16
```
* **Output files created:**
  * `dataset/synth_naturalistic_cqt.h5d` (5,000 synthetic audio CQTs, ~20–22 GB)
  * `dataset/synth_naturalistic_xchord.h5d` (5,000 6-head label matrices, ~440 MB)

### 2.3 Quick Pre-Flight Distribution Check (Recommended Before Pretraining)

Verify the regenerated HDF5 hits the Spec 19 distribution targets (`inversion rate ~8–11%`, `N ~4–5.5%`, `P(b7|maj) ~14–18%`, `sus2/dim/aug <1.5%`):

```bash
python -c "
import h5py, numpy as np
with h5py.File('dataset/synth_naturalistic_xchord.h5d', 'r') as f:
    y = f['feature'][:]
    print('Songs:', len(f['length']), 'Frames:', len(y))
yv = y[y[:,0] >= 0]
q = np.where(yv[:,0] == 0, 0, (yv[:,0] - 1) // 12 + 1)
for i, nm in enumerate(['N','maj','min','sus4','sus2','dim','aug','5','1']):
    print(f'  {nm:<5}: {100*np.mean(q==i):5.2f}%')
non_n = (yv[:,0] > 0) & (yv[:,1] >= 0)
print(f'  Inversion rate: {100*np.mean(((yv[non_n,0]-1)%12) != yv[non_n,1]):.2f}%')
m = (q == 1) & (yv[:,2] >= 0)
print(f'  P(b7 | maj):    {100*np.mean(yv[m,2]==2):.2f}%')
"
```

---

## Step 3: Stage 1 — Synthetic Pretraining

Pretrains the Conformer backbone and 6 output heads from scratch (`--no_load_checkpoint`) over the synthetic corpus using SpecAugment (Time & Frequency masking) and 12-semitone pitch shifting:

```bash
python pretrain_synthetic.py \
  --batch_size 36 \
  --num_workers 8 \
  --total_songs 5000 \
  --save_name chordformer_head16_synth_pretrain_v6_1 \
  --no_load_checkpoint
```

* **Dataset Split:** 4,500 train / 500 held-out val songs.
* **Calibrated Schedule (Spec 18/19):**
  * **5,000 Songs (Standard):** 4 epochs at $10^{-3}$, 2 epochs at $10^{-4}$, 1 epoch at $10^{-5}$ ($\sim 10,500$ steps total; $\lceil \frac{4,500 \times 12}{36} \rceil = 1,500$ steps/epoch).
  * Override flags: `--epochs_1e3`, `--epochs_1e4`, `--epochs_1e5`.
* **Output Checkpoint:** `cache_data/chordformer_head16_synth_pretrain_v3.best.sdict`.

---

## Step 4: Stage 1.5 — Zero-Shot Evaluation on Real 1,217 Dataset

Before fine-tuning, evaluate the single Stage 1 checkpoint zero-shot across all 1,217 real songs to measure sim-to-real transfer (both `eval_heads.py` and `val_chordformer_head16.py` support single checkpoints without `%d`). All text reports go under `evals/` and all confusion matrix CSVs/plots go under `cf_mats/`:

### 4.1 Zero-Shot 6-Head CRF Evaluation & Confusion Matrices
```bash
mkdir -p evals cf_mats
python eval_heads.py \
  --model_pattern "chordformer_head16_synth_pretrain_v6_1.best" \
  --crf_penalty 2.0 \
  --tau 0.0 \
  --save_path evals/eval_heads_zeroshot_v6_1_report.txt \
  --cm_dir cf_mats/confusion_matrices_zeroshot_v6_1
```

### 4.2 Zero-Shot HMM Decoding & MIREX / WCSR
```bash
python val_chordformer_head16.py "chordformer_head16_synth_pretrain_v6_1.best" full --n_jobs 12
python test_for_all_mirex.py "output/output_chordformer_head16_synth_pretrain_v6_1.best_hmm_full/jam/"
mv eval_results.txt evals/eval_mirex_zeroshot_v6_1_results.txt
mv eval_detailed_breakdown.txt evals/eval_mirex_zeroshot_v6_1_breakdown.txt
mv confusion_matrix.png cf_mats/confusion_matrix_zeroshot_v6_1.png
mv confusion_matrix.pdf cf_mats/confusion_matrix_zeroshot_v6_1.pdf
```

---

## Step 5: Stage 2 — Real Domain Fine-Tuning

Fine-tunes the Stage 1 pretrained model on real 1,217 cross-validation folds using the updated anti-drift architecture (informed by `V2_ZEROSHOT_PERFORMANCE_ANALYSIS.md`):
1. **0%-Floor Annealed Synthetic Replay (`--replay_ratio 0.15 --replay_floor 0.0`):**
   * **Phase 1 ($10^{-4}$ LR, epochs 1–12):** `15.0%` synthetic replay (grounds rare extensions & prevents early forgetting).
   * **Phase 2 ($10^{-5}$ LR, epochs 13–20):** `7.5%` synthetic replay (midpoint decay).
   * **Phase 3 ($10^{-6}$ LR, epochs 21–24):** `0.0%` replay — pure real-domain calibration so final decision boundaries converge cleanly to real `N`, `maj`, `Bass`, and `b7` priors.
   * *(Pass `--replay_floor 0.10` to retain the legacy 10% floor, or `--replay_ratio 0.0` for a zero-replay transfer ablation.)*
2. **Relaxed Discriminative LR (`--lr_scale_bottom 0.4 --lr_scale_top 0.7 --lr_scale_head 1.0`):**
   * Bottom Conformer layers (L0–L1): $0.4 \times \text{lr}$ (relaxed from $0.2\times$ so acoustic filters can adapt to real spectral tilt, vocals, and cymbals while preserving pretrained harmonic structure).
   * Upper Conformer layers (L2–L3): $0.7 \times \text{lr}$ (relaxed from $0.5\times$ to accelerate Layer 3 semantic alignment).
   * Output classification heads: $1.0 \times \text{lr}$.
3. **Loss Reweighting (`--loss_power 0.5 --loss_max_clip 10.0`):** Weights rare chord alterations up to 10x with safe clamps (`b7`, intermediate triads, natural 9th).
4. **Validation Loss Checkpointing (`--val_metric loss`):** Evaluates real validation NLL for strict 1-to-1 comparison with the real-only 1217 baseline.

### Standard Training Commands

#### Test on Fold 0:
```bash
python finetune_real_fold.py 0 \
  --pretrained_path cache_data/chordformer_head16_synth_pretrain_v6_1.best.sdict \
  --save_prefix chordformer_head16_synth_ft_v6_1 \
  --val_metric loss \
  --replay_ratio 0.15 \
  --replay_floor 0.0 \
  --lr_scale_bottom 0.4 \
  --lr_scale_top 0.7 \
  --lr_scale_head 1.0 \
  --loss_power 0.5 \
  --loss_max_clip 10.0 \
  --no_load_checkpoint
```

#### Run All 5 Folds:
```bash
python finetune_real_fold.py -1 \
  --pretrained_path cache_data/chordformer_head16_synth_pretrain_v6_1.best.sdict \
  --save_prefix chordformer_head16_synth_ft_v6_1 \
  --val_metric loss \
  --replay_ratio 0.15 \
  --replay_floor 0.0 \
  --lr_scale_bottom 0.4 \
  --lr_scale_top 0.7 \
  --lr_scale_head 1.0 \
  --loss_power 0.5 \
  --loss_max_clip 10.0 \
  --no_load_checkpoint
```

* **Output Checkpoints:** `cache_data/chordformer_head16_synth_ft_v6_1_s0.best.sdict` ... `s4.best.sdict`.

### Alternative: Zero-Confounder `(1.0, 1.0)` Fine-Tuning (Strict 1-to-1 Comparison vs. Control)

Use this alternative instead of replay + `ReweightedLoss` when your goal is an **airtight, zero-confounder 1-to-1 empirical comparison** against the Real-Only 1,217 Control (`chordformer_head16(1.0,1.0)_s%d.best`). It disables synthetic replay, discriminative LR, class-weight reweighting, and all three hard clamps so **pretrained initialization is the sole variable changed**, and requires **no post-hoc bias calibration**:

#### Run All 5 Folds (`(1.0, 1.0)` Unweighted, No Replay, Uniform LR):
```bash
python finetune_real_fold.py -1 \
  --pretrained_path cache_data/chordformer_head16_synth_pretrain_v6_1.best.sdict \
  --save_prefix chordformer_head16_synth_ft_v6_1_ctrl \
  --val_metric loss \
  --replay_ratio 0.0 \
  --replay_floor 0.0 \
  --no_anneal_replay \
  --no_discriminative_lr \
  --loss_power 0.0 \
  --loss_max_clip 1.0 \
  --loss_min_clip 1.0 \
  --no_b7_clamp \
  --no_triad_clamp \
  --no_ninth_clamp \
  --no_load_checkpoint
```

* **Output Checkpoints:** `cache_data/chordformer_head16_synth_ft_v6_1_ctrl_s0.best.sdict` ... `s4.best.sdict`.

#### 1-to-1 Evaluation (Uncalibrated CRF & HMM/MIREX — Skip Step 6.1 Bias Calibration):
```bash
mkdir -p evals cf_mats

# 6-Head CRF (strict OOF across all 1,217 songs, tau=0.0, no bias calibration)
python eval_heads.py \
  --model_pattern "chordformer_head16_synth_ft_v6_1_ctrl_s%d.best" \
  --crf_penalty 2.0 \
  --tau 0.0 \
  --save_path evals/eval_heads_synth_ft_v6_1_ctrl_oof_report.txt \
  --cm_dir cf_mats/confusion_matrices_synth_ft_v6_1_ctrl_oof

# HMM Decoding + MIREX / WCSR
python val_chordformer_head16.py "chordformer_head16_synth_ft_v6_1_ctrl_s%d.best" full --n_jobs 12
python test_for_all_mirex.py "output/output_chordformer_head16_synth_ft_v6_1_ctrl_s%d.best_hmm_full/jam/"
mv eval_results.txt evals/eval_mirex_synth_ft_v6_1_ctrl_results.txt
mv eval_detailed_breakdown.txt evals/eval_mirex_synth_ft_v6_1_ctrl_breakdown.txt
mv confusion_matrix.png cf_mats/confusion_matrix_synth_ft_v6_1_ctrl.png
mv confusion_matrix.pdf cf_mats/confusion_matrix_synth_ft_v6_1_ctrl.pdf
```

---

## Step 6: Post-Hoc Bias Calibration & Full Out-of-Fold Evaluation

### 6.1 5-Fold Cross-Fitted Bias Calibration (Recommended After `ReweightedLoss`)
Fits out-of-fold per-class biases directly on the 5 fine-tuned fold checkpoints to eliminate residual `maj → sus4/5` and `N → b7/9` over-prediction without retraining:

```bash
mkdir -p evals cf_mats
python helpers/calibrate_biases.py \
  --model_pattern "chordformer_head16_synth_ft_v3_s%d.best" \
  --cache_path cache_data/eval_test_cache_5folds_v3.pkl \
  --recompute_cache \
  --penalty 2.0 \
  --passes 2 \
  --bias_out cache_data/calibrated_biases_v3.pkl \
  --save_report evals/eval_bias_calibration_v3_report.txt
```

### 6.2 Multi-Head Evaluation Across All 1,217 Real Songs (Strict Out-of-Fold)

* **Raw Unadjusted Fine-Tuned Evaluation:**
  ```bash
  python eval_heads.py \
    --model_pattern "chordformer_head16_synth_ft_v3_s%d.best" \
    --crf_penalty 2.0 \
    --tau 0.0 \
    --save_path evals/eval_heads_synth_ft_v3_oof_report.txt \
    --cm_dir cf_mats/confusion_matrices_synth_ft_v3_oof
  ```

* **Calibrated Fine-Tuned Evaluation (Marginal Matching `alpha=0.75` — Best Balanced Operating Point):**
  ```bash
  python eval_heads.py \
    --model_pattern "chordformer_head16_synth_ft_v3_s%d.best" \
    --crf_penalty 2.0 \
    --bias_mode marginal \
    --alpha 0.75 \
    --bias_path cache_data/calibrated_biases_v3.pkl \
    --save_path evals/eval_heads_synth_ft_v3_marg075_report.txt \
    --cm_dir cf_mats/confusion_matrices_synth_ft_v3_marg075
  ```

* **Calibrated Fine-Tuned Evaluation (Coordinate-Ascent Biases — Peak Macro-F1):**
  ```bash
  python eval_heads.py \
    --model_pattern "chordformer_head16_synth_ft_v3_s%d.best" \
    --crf_penalty 2.0 \
    --bias_mode f1_ascent \
    --bias_path cache_data/calibrated_biases_v3.pkl \
    --save_path evals/eval_heads_synth_ft_v3_f1_ascent_report.txt \
    --cm_dir cf_mats/confusion_matrices_synth_ft_v3_f1_ascent
  ```

### 6.3 Compare Against Real-Only 1217 Baseline
```bash
python helpers/evaluate_synth_vs_baseline.py \
  --baseline evals/eval_heads_report.txt \
  --synth evals/eval_heads_synth_ft_v3_oof_report.txt \
  --out evals/eval_comparison_v3_summary.txt
```

### 6.4 Standard MIREX / WCSR Evaluation (Out-of-Fold HMM Decoding)
```bash
python val_chordformer_head16.py "chordformer_head16_synth_ft_v3_s%d.best" full --n_jobs 12
python test_for_all_mirex.py "output/output_chordformer_head16_synth_ft_v3_s%d.best_hmm_full/jam/"
mv eval_results.txt evals/eval_mirex_synth_ft_v3_results.txt
mv eval_detailed_breakdown.txt evals/eval_mirex_synth_ft_v3_breakdown.txt
mv confusion_matrix.png cf_mats/confusion_matrix_synth_ft_v3.png
mv confusion_matrix.pdf cf_mats/confusion_matrix_synth_ft_v3.pdf
```

---

## Output Directory Convention

| Directory | Contents |
| :--- | :--- |
| `dataset/` | HDF5 feature & label datasets (`jams_*.h5d`, `synth_naturalistic_*.h5d`) |
| `cache_data/` | Model checkpoints (`.sdict`), extractor caches (`CQTV2/`, `FrameCount/`), bias & logit caches (`.pkl`) |
| `output/` | HMM-decoded `.lab` chord predictions per model (`output_<model>_hmm_<dict>/jam/`) |
| `evals/` | All evaluation text reports (`eval_heads_*.txt`, `eval_mirex_*.txt`, `eval_bias_calibration_*.txt`, `eval_comparison_*.txt`) |
| `cf_mats/` | All CSV confusion matrix directories (`confusion_matrices_*/`) and MIREX confusion matrix plots (`confusion_matrix_*.png/.pdf`) |

---

## Quick-Start Command Cheat Sheet (Spec 19 5k End-to-End)

```bash
mkdir -p evals cf_mats

# 1. Clear stale synthetic caches & rebuild storage (5,000 songs: 4,250 Pop/Rock + 750 Jazz)
rm -rf cache_data/CQTV2/synth_naturalistic cache_data/FrameCount/source=cqt/synth_naturalistic data/synth_naturalistic_lab
python convert_synth_labels.py --total_songs 5000 --pop_count 4250
python create_synth_storage.py --overwrite --num_songs 5000 --num_workers 16

# 2. Stage 1: Fresh synthetic pretraining (~10,500 steps, 7 epochs)
python pretrain_synthetic.py --total_songs 5000 --save_name chordformer_head16_synth_pretrain_v3 --no_load_checkpoint

# 3. Stage 1.5: Zero-shot evaluation on all 1,217 real songs
python eval_heads.py --model_pattern "chordformer_head16_synth_pretrain_v3.best" --crf_penalty 2.0 --tau 0.0 --save_path evals/eval_heads_zeroshot_v3_report.txt --cm_dir cf_mats/confusion_matrices_zeroshot_v3
python val_chordformer_head16.py "chordformer_head16_synth_pretrain_v3.best" full --n_jobs 12
python test_for_all_mirex.py "output/output_chordformer_head16_synth_pretrain_v3.best_hmm_full/jam/"
mv eval_results.txt evals/eval_mirex_zeroshot_v3_results.txt && mv eval_detailed_breakdown.txt evals/eval_mirex_zeroshot_v3_breakdown.txt
mv confusion_matrix.png cf_mats/confusion_matrix_zeroshot_v3.png && mv confusion_matrix.pdf cf_mats/confusion_matrix_zeroshot_v3.pdf

# 4. Stage 2: Real fine-tuning (0%-floor annealed replay + relaxed discriminative LR 0.4/0.7/1.0)
python finetune_real_fold.py -1 \
  --pretrained_path cache_data/chordformer_head16_synth_pretrain_v3.best.sdict \
  --save_prefix chordformer_head16_synth_ft_v3 \
  --replay_ratio 0.15 --replay_floor 0.0 \
  --lr_scale_bottom 0.4 --lr_scale_top 0.7 --lr_scale_head 1.0 \
  --val_metric loss --no_load_checkpoint

# 5. Stage 3: Bias calibration, multi-head benchmark & MIREX/WCSR
python helpers/calibrate_biases.py --model_pattern "chordformer_head16_synth_ft_v3_s%d.best" --cache_path cache_data/eval_test_cache_5folds_v3.pkl --recompute_cache --penalty 2.0 --bias_out cache_data/calibrated_biases_v3.pkl --save_report evals/eval_bias_calibration_v3_report.txt
python eval_heads.py --model_pattern "chordformer_head16_synth_ft_v3_s%d.best" --crf_penalty 2.0 --tau 0.0 --save_path evals/eval_heads_synth_ft_v3_oof_report.txt --cm_dir cf_mats/confusion_matrices_synth_ft_v3_oof
python eval_heads.py --model_pattern "chordformer_head16_synth_ft_v3_s%d.best" --crf_penalty 2.0 --bias_mode marginal --alpha 0.75 --bias_path cache_data/calibrated_biases_v3.pkl --save_path evals/eval_heads_synth_ft_v3_marg075_report.txt --cm_dir cf_mats/confusion_matrices_synth_ft_v3_marg075
python helpers/evaluate_synth_vs_baseline.py --baseline evals/eval_heads_report.txt --synth evals/eval_heads_synth_ft_v3_oof_report.txt --out evals/eval_comparison_v3_summary.txt
python val_chordformer_head16.py "chordformer_head16_synth_ft_v3_s%d.best" full --n_jobs 12
python test_for_all_mirex.py "output/output_chordformer_head16_synth_ft_v3_s%d.best_hmm_full/jam/"
mv eval_results.txt evals/eval_mirex_synth_ft_v3_results.txt && mv eval_detailed_breakdown.txt evals/eval_mirex_synth_ft_v3_breakdown.txt
mv confusion_matrix.png cf_mats/confusion_matrix_synth_ft_v3.png && mv confusion_matrix.pdf cf_mats/confusion_matrix_synth_ft_v3.pdf
```
