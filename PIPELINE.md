# ChordFormer ACR: End-to-End Pipeline Guide
**v7 Zero-Leakage Synthetic Pretraining (5,000 Songs, 85/15 Split) → Zero-Shot 1217 Diagnostics → Confound-Free 1-to-1 Real Fine-Tuning `(0.5, 10.0)` → Zero-Calibration Multi-Head & MIREX Evaluation**

This guide provides step-by-step instructions to reproduce the full ChordFormer Automatic Chord Recognition (ACR) pipeline on the **v7 5,000-song zero-leakage synthetic corpus** (see `../probabilistic-composition-generator/CORPUS_GEN_REFERENCE.md`, assuming `probabilistic-composition-generator` is cloned as a sibling directory next to `ChordFormer-Artificial-Dataset-Benchmarking`):
1. Preparing real (1,217 songs) HDF5 storage & 5-fold weights — **identical to `control-benchmark:PIPELINE.md`**.
2. Preparing synthetic (5,000 songs / ~500,000 chord events, 85% Pop/Rock + 15% Jazz) HDF5 storage.
3. Running **Stage 1** synthetic pretraining (`pretrain_synthetic.py`, SpecAugment + 12-semitone pitch shift, 7-epoch schedule).
4. Running **Stage 1.5** single-checkpoint **zero-shot evaluation** on all 1,217 real songs (6-head CRF `--tau 0.0` + 12 HMM MIREX/WCSR metrics + confusion matrices).
5. Running **Stage 2** confound-free 1-to-1 real-domain fine-tuning (`finetune_real_fold.py`, pure Akram `(0.5, 10.0)` loss, zero heuristic clamps, zero replay, uniform LR, `batch_size=36`, `--val_metric loss`, `early_end_epochs=5`) — **identical 1,217 data processing, fold splits, loss, and selection rules as `control-benchmark:PIPELINE.md`**.
6. Running **Stage 3** identical zero-calibration 5-fold evaluation (`--tau 0.0`, no bias calibration) across all 6 CRF heads and 12 MIREX/WCSR metrics.

---

## 0. Prerequisites & Environment

```bash
conda activate chordformer-bench
export CHORDFORMER_GPU=0   # Optional: set target GPU index (0 by default)
```

* **Working directory:** Run all commands from the root of the `ChordFormer-Artificial-Dataset-Benchmarking` repository (`.`).
* **Real 1,217 Dataset:** 1,217 tracks placed in `chord_data_1217/` (configured by `JAM_DATASET_PATH` in `settings.py` and loaded by `new_datasets.py`), split deterministically by `train_eval_test_split.py` (seed `20190326`, 730–731 train / 243 val / 243–244 test per fold).
* **Synthetic 5,000-Song v7 Assets:** `../probabilistic-composition-generator` (cloned into the same parent directory as this repository)
  * Audio: `../probabilistic-composition-generator/gen/acr-conditions-5k/naturalistic/audio/song_*/mix.flac` (`0..4999`)
  * Pop/Rock labels (**85% = 4,250 songs**): `../probabilistic-composition-generator/gen/acr-target-5k/pop-rock-labels/song_*.json` (`0..4249`)
  * Jazz labels (**15% = 750 songs**): `../probabilistic-composition-generator/gen/acr-target-5k/jazz-labels/song_*.json` (`0..749`)
  * Clean zero-leakage priors (`../probabilistic-composition-generator/distributions/overlap_certificate.json`: `0` overlapping tracks with 1,217; `--temperature 1.60`, `--sustained-inversion-rate 0.085`, `--bimodal-natural-ratio 0.60`, `--macro-structure-rate 0.85`).

---

## Pipeline Overview

```
[ Step 1: Real 1217 Storage & Weights ]  [ Step 2: 5,000-Song v7 Synthetic Storage ]
  storage_creation.py                      (clear stale synth CQT/FrameCount caches first!)
  helpers/recompute_fold_weights.py        convert_synth_labels.py --total_songs 5000 --pop_count 4250
        │                                  create_synth_storage.py --overwrite --num_songs 5000
        ▼                                          │
  dataset/jams_cqt.h5d                             ▼
  dataset/jams_xchord.h5d                 dataset/synth_naturalistic_cqt.h5d (~26 GB)
  data/cross_subpart_weight{0..4}.pkl     dataset/synth_naturalistic_xchord.h5d (~550 MB)
        │                                          │
        │                    ┌─────────────────────┘
        │                    │ (Stage 1 Pretraining: 7 epochs, fresh weights, unweighted CE)
        │                    ▼
        │          pretrain_synthetic.py --total_songs 5000 --batch_size 36 --val_metric loss \
        │            --save_name chordformer_head16_synth_pretrain_v7 --no_load_checkpoint
        │                    │
        │                    ▼
        │          cache_data/chordformer_head16_synth_pretrain_v7.best.sdict
        │                    │
        │        ┌───────────┴────────────────────────────┐
        │        │                                        │ (Stage 1.5 Zero-Shot Audit on 1,217 Real Songs)
        │        │                                        ▼
        │        │                              eval_heads.py --tau 0.0 --crf_penalty 2.0
        │        │                              val_chordformer_head16.py ... full --n_jobs 12
        │        │                              test_for_all_mirex.py (12 MIREX / WCSR Metrics)
        │        │
        └────────┴───────────┐
                             │ (Stage 2 Fine-Tuning: Confound-Free 1-to-1 Parity with Control)
                             ▼
           finetune_real_fold.py -1 \
             --pretrained_path cache_data/chordformer_head16_synth_pretrain_v7.best.sdict \
             --save_prefix chordformer_head16_synth_ft_v7 \
             --batch_size 36 --val_metric loss --early_end_epochs 5 \
             --loss_power 0.5 --loss_max_clip 10.0 \
             --no_b7_clamp --no_triad_clamp --no_ninth_clamp \
             --replay_ratio 0.0 --replay_floor 0.0 --no_discriminative_lr \
             --no_load_checkpoint
                             │
                             ▼
           cache_data/chordformer_head16_synth_ft_v7_s{0..4}.best.sdict
                             │
                             ▼ (Stage 3 Zero-Calibration 5-Fold Benchmarking, Identical to Control)
           eval_heads.py --tau 0.0 --crf_penalty 2.0 (6-Head CRF + CSV Confusion Matrices)
           val_chordformer_head16.py + test_for_all_mirex.py (12 HMM MIREX / WCSR Metrics)
           helpers/evaluate_synth_vs_baseline.py (Gain vs. Fresh Control (0.5, 10.0))
```

---

## Step 1: Build Real (1,217) Dataset Storage & Fold Weights

> **1-to-1 Parity Guarantee:** This step is **identical** to Step 1 in `control-benchmark:PIPELINE.md`. Both Control and Pretrain+Fine-Tune use the exact same `dataset/jams_cqt.h5d`, `dataset/jams_xchord.h5d`, `data/cross_subpart_weight{0..4}.pkl`, `complex_chord.py` (`maj6/min6/6 → ThirteenthTypes.add_13`, `dim7 → SeventhTypes.add_bb7`, `triad_limit=8`), and `train_eval_test_split.py` 5-fold splits.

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

## Step 2: Build Artificial Dataset Storage (5,000 Songs, v7 85/15 Split)

### 2.0 Clear Stale Synthetic Caches (Required Whenever Synthetic Audio Changes!)

> **Important:** `create_synth_storage.py --overwrite` only deletes `dataset/synth_naturalistic_*.h5d`. `CQTV2` and `FrameCount` reuse per-song `.cache` files unless deleted first. **Only delete the `synth_naturalistic` subdirectories** (keep parent directories intact to preserve real 1,217 caches):

```bash
rm -rf cache_data/CQTV2/synth_naturalistic \
       cache_data/FrameCount/source=cqt/synth_naturalistic \
       data/synth_naturalistic_lab
```

### 2.1 Convert Synthetic JSON Annotations to Harte `.lab` Files

```bash
python convert_synth_labels.py --total_songs 5000 --pop_count 4250
```
* **Output:** 5,000 files in `data/synth_naturalistic_lab/song_0.lab` ... `song_4999.lab`.

### 2.2 Extract CQTs and Build Synthetic HDF5 Storage

```bash
python create_synth_storage.py --overwrite --num_songs 5000 --num_workers 16
```
* **Output files created:**
  * `dataset/synth_naturalistic_cqt.h5d` (5,000 synthetic audio CQTs, ~26 GB)
  * `dataset/synth_naturalistic_xchord.h5d` (5,000 6-head label matrices, ~550 MB)

### 2.3 Quick Pre-Flight Distribution Check (Recommended Before Pretraining)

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

Pretrains the Conformer backbone (`confor_head16.py`) and 6 output heads from scratch (`--no_load_checkpoint`) over the 5,000-song synthetic corpus with SpecAugment + 12-semitone pitch shifting and unweighted cross-entropy:

```bash
mkdir -p logs
/usr/bin/time -f "ELAPSED=%E" python pretrain_synthetic.py \
  --batch_size 36 \
  --num_workers 8 \
  --total_songs 5000 \
  --val_metric loss \
  --save_name chordformer_head16_synth_pretrain_v7 \
  --no_load_checkpoint 2>&1 | tee logs/pretrain_v7.log
```

* **Dataset Split:** 4,500 train / 500 held-out val songs.
* **Schedule:** 4 epochs at $10^{-3}$, 2 epochs at $10^{-4}$, 1 epoch at $10^{-5}$ ($\sim 10,500$ steps total at `batch_size=36`).
* **Output Checkpoint:** `cache_data/chordformer_head16_synth_pretrain_v7.best.sdict`.

---

## Step 4: Stage 1.5 — Zero-Shot Evaluation on Real 1,217 Dataset

Evaluate the single Stage 1 checkpoint zero-shot across all 1,217 real songs (`--tau 0.0`, no bias calibration):

```bash
mkdir -p evals cf_mats

# 4.1 Zero-Shot 6-Head CRF Evaluation & Confusion Matrices
python eval_heads.py \
  --model_pattern "chordformer_head16_synth_pretrain_v7.best" \
  --crf_penalty 2.0 \
  --tau 0.0 \
  --save_path evals/eval_heads_zeroshot_v7_report.txt \
  --cm_dir cf_mats/confusion_matrices_zeroshot_v7

# 4.2 Zero-Shot HMM Decoding & 12 MIREX / WCSR Metrics
python val_chordformer_head16.py "chordformer_head16_synth_pretrain_v7.best" full --n_jobs 12
python test_for_all_mirex.py "output/output_chordformer_head16_synth_pretrain_v7.best_hmm_full/jam/"
mv eval_results.txt evals/eval_mirex_zeroshot_v7_results.txt
mv eval_detailed_breakdown.txt evals/eval_mirex_zeroshot_v7_breakdown.txt
mv confusion_matrix.png cf_mats/confusion_matrix_zeroshot_v7.png
mv confusion_matrix.pdf cf_mats/confusion_matrix_zeroshot_v7.pdf
```

---

## Step 5: Stage 2 — Real Domain Fine-Tuning (Confound-Free 1-to-1 Parity with Control)

> **1-to-1 Control Parity:** Every real-domain hyperparameter below matches `control-benchmark:PIPELINE.md` (Regime A: Pure Akram `(0.5, 10.0)` Control) identically — same `confor_head16.py` backbone, same `dataset/jams_{cqt,xchord}.h5d` and `data/cross_subpart_weight{0..4}.pkl`, same `train_eval_test_split.py` folds, pure `ReweightedLoss(power=0.5, max_clip=10.0)` with **all 3 local clamps OFF**, `batch_size=36`, `--val_metric loss`, `early_end_epochs=5`, uniform LR, and zero replay (`--replay_ratio 0.0`). Pretrained weight initialization is the **sole variable changed**.

### 5.1 Primary Protocol: Confound-Free 1-to-1 Fine-Tuning `(0.5, 10.0)` (All 5 Folds, Logged Per Fold)

```bash
mkdir -p logs
for fold in 0 1 2 3 4; do
  /usr/bin/time -f "ELAPSED=%E" python finetune_real_fold.py $fold \
    --pretrained_path cache_data/chordformer_head16_synth_pretrain_v7.best.sdict \
    --save_prefix chordformer_head16_synth_ft_v7 \
    --batch_size 36 \
    --val_metric loss \
    --early_end_epochs 5 \
    --loss_power 0.5 \
    --loss_max_clip 10.0 \
    --no_b7_clamp --no_triad_clamp --no_ninth_clamp \
    --replay_ratio 0.0 --replay_floor 0.0 --no_discriminative_lr \
    --no_load_checkpoint 2>&1 | tee "logs/ft_v7_s${fold}.log"
done
```

* **Safety Check:** Missing `--pretrained_path` raises `FileNotFoundError` (never silently falls back to training from scratch).
* **Output Checkpoints:** `cache_data/chordformer_head16_synth_ft_v7_s0.best.sdict` ... `s4.best.sdict`.

### 5.2 Optional Companion: Unweighted `(1.0, 1.0)` Fine-Tuning (Matches Legacy Unweighted Control)

```bash
python finetune_real_fold.py -1 \
  --pretrained_path cache_data/chordformer_head16_synth_pretrain_v7.best.sdict \
  --save_prefix chordformer_head16_synth_ft_v7_unweighted \
  --batch_size 36 --val_metric loss --early_end_epochs 5 \
  --loss_power 0.0 --loss_max_clip 1.0 --loss_min_clip 1.0 \
  --no_b7_clamp --no_triad_clamp --no_ninth_clamp \
  --replay_ratio 0.0 --replay_floor 0.0 --no_anneal_replay --no_discriminative_lr \
  --no_load_checkpoint
```

### 5.3 Optional Legacy Ablation: Annealed Replay + Discriminative LR

```bash
python finetune_real_fold.py -1 \
  --pretrained_path cache_data/chordformer_head16_synth_pretrain_v7.best.sdict \
  --save_prefix chordformer_head16_synth_ft_v7_replay \
  --batch_size 36 --val_metric loss --early_end_epochs 5 \
  --loss_power 0.5 --loss_max_clip 10.0 \
  --no_b7_clamp --no_triad_clamp --no_ninth_clamp \
  --replay_ratio 0.15 --replay_floor 0.0 \
  --discriminative_lr --lr_scale_bottom 0.4 --lr_scale_top 0.7 --lr_scale_head 1.0 \
  --no_load_checkpoint
```

---

## Step 6: Identical Zero-Calibration 5-Fold Evaluation (`--tau 0.0`)

Uses the **exact same evaluation commands and decoder penalties** as `control-benchmark:PIPELINE.md` (`eval_heads.py` `τ_crf=2.0`, `--tau 0.0`, no bias calibration; `xhmm_ismir.py` `τ_crf=30.0`):

### 6.1 6-Head CRF Out-of-Fold Evaluation & Confusion Matrices
```bash
mkdir -p evals cf_mats
python eval_heads.py \
  --model_pattern "chordformer_head16_synth_ft_v7_s%d.best" \
  --crf_penalty 2.0 \
  --tau 0.0 \
  --save_path evals/eval_heads_synth_ft_v7_oof_report.txt \
  --cm_dir cf_mats/confusion_matrices_synth_ft_v7_oof
```

### 6.2 Standard MIREX / WCSR Evaluation (Out-of-Fold HMM Decoding)
```bash
python val_chordformer_head16.py "chordformer_head16_synth_ft_v7_s%d.best" full --n_jobs 12
python test_for_all_mirex.py "output/output_chordformer_head16_synth_ft_v7_s%d.best_hmm_full/jam/"
mv eval_results.txt evals/eval_mirex_synth_ft_v7_results.txt
mv eval_detailed_breakdown.txt evals/eval_mirex_synth_ft_v7_breakdown.txt
mv confusion_matrix.png cf_mats/confusion_matrix_synth_ft_v7.png
mv confusion_matrix.pdf cf_mats/confusion_matrix_synth_ft_v7.pdf
```

### 6.3 Compare Against Fresh Real-Only Control `(0.5, 10.0)`

> **Cross-Branch Sync Note:** If you ran Control on the `control-benchmark` branch and **committed** its evaluation reports there before switching back to `pretrained-dataset-ablations`, pull those committed Control files into your working tree first. (`logs/`, `output/`, and `dataset/*.h5d` are gitignored, so `logs/ctrl_v7_s*.log` and `output/output_chordformer_head16_ctrl_v7_s%d.best_hmm_full/jam/` stay on disk automatically across `git checkout`.)

```bash
# Only needed if Control reports were committed on control-benchmark:
git checkout control-benchmark -- \
  evals/eval_heads_ctrl_v7_oof_report.txt \
  evals/eval_mirex_ctrl_v7_results.txt \
  evals/eval_mirex_ctrl_v7_breakdown.txt \
  evals/real_fold0_train_cqt_ref.json

# Run 1-to-1 6-head comparison against fresh Control:
python helpers/evaluate_synth_vs_baseline.py \
  --baseline evals/eval_heads_ctrl_v7_oof_report.txt \
  --synth evals/eval_heads_synth_ft_v7_oof_report.txt \
  --out evals/eval_comparison_v7_summary.txt
```

### 6.4 Optional Post-Hoc Bias Calibration (Not Used in Primary 1-to-1 Paper Results)
```bash
python helpers/calibrate_biases.py \
  --model_pattern "chordformer_head16_synth_ft_v7_s%d.best" \
  --cache_path cache_data/eval_test_cache_5folds_v7.pkl \
  --recompute_cache --penalty 2.0 --passes 2 \
  --bias_out cache_data/calibrated_biases_v7.pkl \
  --save_report evals/eval_bias_calibration_v7_report.txt
```

---

## Step 7: ISMIR Reviewer-Rigor Audits & Generator Design Ablations

Run these audits after both fresh 5-fold Control (`control-benchmark:PIPELINE.md`) and 5-fold Fine-Tuned `v7` have completed to generate all statistical proofs, weight-drift tables, compute curves, and Figure 2/Table 3 data required by `plans/MASTER_PLAN.html`:

### 7.1 Song-Level Bootstrap 95% CIs, Paired Wilcoxon $p$-Values & Segmentation ($S_{\text{under}}, S_{\text{over}}$)
```bash
python helpers/statistical_rigor_audit.py \
  --ctrl_jam_dir "output/output_chordformer_head16_ctrl_v7_s%d.best_hmm_full/jam/" \
  --ft_jam_dir "output/output_chordformer_head16_synth_ft_v7_s%d.best_hmm_full/jam/" \
  --n_boot 1000 --seed 42 \
  --out_report evals/stat_rigor_ctrl_vs_ft_v7.txt \
  --out_json evals/stat_rigor_ctrl_vs_ft_v7.json
```

### 7.2 Stage 1 → Stage 2 Layer & Per-Head Weight-Drift Audit
```bash
python helpers/weight_drift_audit.py \
  --pretrained_path cache_data/chordformer_head16_synth_pretrain_v7.best.sdict \
  --ft_pattern "cache_data/chordformer_head16_synth_ft_v7_s%d.best.sdict" \
  --out_report evals/weight_drift_v7.txt \
  --out_json evals/weight_drift_v7.json
```

### 7.3 Training Curves, Gradient Steps & GPU-Hour Compute Transparency
```bash
python helpers/training_curve_audit.py \
  --pretrain_logs logs/pretrain_v7.log \
  --ctrl_logs logs/ctrl_v7_s0.log logs/ctrl_v7_s1.log logs/ctrl_v7_s2.log logs/ctrl_v7_s3.log logs/ctrl_v7_s4.log \
  --extended_ctrl_logs logs/ctrl_v7_s0_extended.log \
  --ft_logs logs/ft_v7_s0.log logs/ft_v7_s1.log logs/ft_v7_s2.log logs/ft_v7_s3.log logs/ft_v7_s4.log \
  --out_report evals/training_curves_compute_v7.txt \
  --out_json evals/training_curves_compute_v7.json \
  --out_plot evals/training_curves_v7.pdf
```

### 7.4 Zero-Leakage Fold-0 Training-Split Real CQT Reference (730 Songs, For Figure 2)
```bash
python helpers/fold0_cqt_reference.py --fold 0 --out_json evals/real_fold0_train_cqt_ref.json
```

### 7.5 Focused 3-Knob Generator Design Ablations (Table 3)
In `../probabilistic-composition-generator`, generate 3 compact ablation corpora (2,500–5,000 songs each) isolating each generator design axis, then run Steps 2–4 above (`pretrain_synthetic.py` → zero-shot 1,217 eval) under distinct `--save_name` tags:
1. **Ablation A (Acoustic Mastering — Dry GM vs. Calibrated DSP):** Re-run Step 3 audio projection (`tools/project_condition_corpus.py`) with `--no-reverb --no-production-fx --no-power-chord-distortion --no-noise-floor --no-codec-aug --detune-cents 0.0` → pretrain as `chordformer_head16_synth_pretrain_v7_dry`.
2. **Ablation B (Macro-Structure — Un-Looped vs. 4/8-Chord Looping):** Re-run Step 1 (`target_corpus_gen.py`) with `--macro-structure-rate 0.0` → pretrain as `chordformer_head16_synth_pretrain_v7_noloop`.
3. **Ablation C (Operating Point — 100% Natural vs. Bimodal `0.60`):** Re-run Step 1 (`target_corpus_gen.py`) with `--bimodal-natural-ratio 1.0` → pretrain as `chordformer_head16_synth_pretrain_v7_natural`.

---

## Output Directory Convention

| Directory | Contents |
| :--- | :--- |
| `dataset/` | HDF5 feature & label datasets (`jams_*.h5d`, `synth_naturalistic_*.h5d`) |
| `cache_data/` | Model checkpoints (`.sdict`), extractor caches (`CQTV2/`, `FrameCount/`), bias & logit caches (`.pkl`) |
| `logs/` | Saved training stdout & timing logs (`pretrain_v7.log`, `ctrl_v7_s*.log`, `ft_v7_s*.log`) for curve & compute audits |
| `output/` | HMM-decoded `.lab` chord predictions per model (`output_<model>_hmm_<dict>/jam/`) |
| `evals/` | All evaluation reports, statistical rigor tables, weight-drift JSONs, and training-curve figures |
| `cf_mats/` | All CSV confusion matrix directories (`confusion_matrices_*/`) and MIREX confusion matrix plots (`confusion_matrix_*.png/.pdf`) |
| `helpers/` | Supporting utilities (`recompute_fold_weights.py`, `statistical_rigor_audit.py`, `weight_drift_audit.py`, `training_curve_audit.py`, `fold0_cqt_reference.py`, `evaluate_synth_vs_baseline.py`, `calibrate_biases.py`) |
| `tests/` | Regression & Akram-parity test suite (`pytest -v tests/test_confound_free_pipeline.py`) |
