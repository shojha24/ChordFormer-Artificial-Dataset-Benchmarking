# V6.1 Next Steps: Eliminating Confounds, Clean 1-to-1 Verification, and Drafting the New Paper

**Date:** December 2026  
**Scope:** Roadmap from our current `v6.1` empirical milestone to a **confound-free, publication-grade ISMIR 2027 paper** centered on (1) the modular GM-only probabilistic composition generator and its design/synthesis techniques, and (2) its flagship Automatic Chord Recognition (ACR) verification under strict 1-to-1 `(0.5, 10.0)` parity with Akram et al.'s official ChordFormer implementation (`mwaseemrandhawa/ChordFormer`, `confor_head16.py`, retaining `5` and `1` chord qualities) and **zero logit adjustment**.

---

## Executive Summary

Across `v2 → v6.1`, we have already demonstrated two core results on the 1,217-song real benchmark:
1. **Standalone Sim-to-Real Realism (Zero-Shot `pretrain_v6_1`):** `78.16%` Root / `77.40%` MIREX / `75.30%` MajorMinor / `70.05%` Triads / `62.31%` Sevenths / `57.04%` Tetrads, with `2.64%` Root+Quality Class Accuracy (exceeding the real-only Control's `2.08%`) and zero-shot `sus2` (`20.33%`), `dim` (`45.73%`), `aug` (`38.30%`), and Head 4 `9th` Macro-F1 (`34.12%`) outperforming the real-only Control.
2. **Strict 1-to-1 `(1.0, 1.0)` Parity + Rare-Chord Lift (`ft_v6_1_ctrl` vs. Real Control `(1.0, 1.0)`):** With zero replay, uniform LR, and zero logit adjustment, `ft_v6_1_ctrl` achieved `+0.15%` Root (`84.82%` vs. `84.67%`), parity on Thirds (`81.85%` vs. `81.84%`) and Quality-Only Frame Acc (`63.96%` vs. `63.92%`), higher frame accuracy on all 6 CRF heads (`Bass 86.39%` vs. `85.37%`), and a **`+26%` relative gain in Root+Quality Class Accuracy** (`2.62%` vs. `2.08%`).

However, a full audit of our prior draft (`probabilistic-composition-generator/paper/main.pdf`), Akram et al.'s official GitHub repository (`https://github.com/mwaseemrandhawa/ChordFormer`), and our current training codebase (`confor_head16.py`, `complex_chord.py`, `finetune_real_fold.py`, `pretrain_synthetic.py`) shows **four categories of issues** to resolve before final runs:
1. **Symbolic & DSP Data Leakage:** Pop/rock transition priors currently come from McGill Billboard + Isophonics (via ChoCo), which overlap directly with the 1,217-song test corpus.
2. **Exact Audit vs. `mwaseemrandhawa/ChordFormer` (Good News + 4 Real Differences):** Direct code diff confirmed our Conformer backbone (`num_heads=16`, `GroupNorm`, `convolution_first=True`, no RelPos, `AdamW`) is **already byte-for-byte identical** to Akram's official repo (`confor_head16.py`) — those differences exist only between Akram's paper text and their own public repo. The **4 real differences** vs. Akram's repo are: (a) `triad_limit=8` (`5`/`1` — intentional), (b) 3 local `ReweightedLoss` heuristic clamps (`b7_clamp`, `triad_clamp`, `ninth_clamp`), (c) `complex_chord.py` mapping `maj6`/`min6`/`6 → bb7` instead of Akram's `add_13` (which also caused a hidden weight mismatch against `data/cross_subpart_weight{0..4}.pkl`!), and (d) `batch_size=36` / `bfloat16` AMP / `--val_metric` default.
3. **Training & Loss Asymmetries:** `confor_head16.py` and `finetune_real_fold.py` differ in default `val_metric`, LR schedules, heuristic loss clamps, SpecAugment usage, replay/discriminative-LR defaults, and a silent train-from-scratch fallback bug when `--pretrained_path` is missing.
4. **Outdated Framing in `paper/main.pdf`:** The old draft frames the contribution around aggressive rare-chord upweighting (and apologizes for a `-1.90 pp` MIREX drop) while describing the legacy v1/v2 Java/FluidR3 generator rather than the v6.1 GM-only + C++20 `pcg_native` (and verified Python/FFmpeg parity) framework.

This document lays out the exact audit findings, the new paper framing, and the prioritized execution plan to close every confound before running the final paper experiments.

---

## 1. Complete Audit of Confounds & Discrepancies

### 1.1 Data Leakage in Symbolic Priors and Calibration

| Leakage Vector | Current State (in `paper/main.pdf` §3.1, §4.2, §6) | Why Reviewers Will Flag It | Concrete Fix |
| :--- | :--- | :--- | :--- |
| **Pop/Rock Markov Transition Priors** | Extracted from **McGill Billboard + Isophonics** (1,114 ChoCo JAMS files). | The 1,217-song ACR evaluation benchmark consists of **731 McGill Billboard + 287 USPop2002/MARL + 199 Isophonics (Beatles/Queen)**. Even though audio is freshly synthesized, conditioning the generator on harmonic transition matrices extracted from test songs is **symbolic data leakage**. | **Replace Billboard & Isophonics** with strictly non-overlapping external pop/rock chord corpora (see clean sources below) and run an automated artist+title deduplication script against the 1,217-song manifest. |
| **Jazz Transition Priors** | Extracted from Real Book / iReal Pro / Weimar Jazz (via ChoCo). | **Clean** — these jazz corpora do not overlap with the 1,217 pop/rock test set, though we should still run the same artist+title deduplication check to certify 0% overlap in the paper. | Retain jazz priors; add automated overlap check to the corpus-build log. |
| **Label Quota & CQT Target Calibration** | Target class quotas and CQT statistics (`mean`, `std`, `ΔN`) were measured on the full 1,217-song real corpus. | Tuning generator hyperparameters (`std=0.145`, `ΔN=0.269`, `N=4.5%`, `inv=2%`) against statistics computed over all 5 folds leaks test-fold distributional metadata. | Compute any real-domain calibration targets strictly from **external non-1217 audio** or **Fold 0's training split only** (`730` songs), and document this explicitly. |

#### Recommended Clean Pop/Rock Symbolic Sources (Zero Overlap with 1,217)
To replace McGill Billboard and Isophonics without losing pop/rock harmonic realism (and to actually *strengthen* the paper by proving **cross-corpus symbolic-to-audio transfer**):
1. **Chordonomicon (2024)** — ~666,000 songs with genre tags (`pop`, `rock`, `country`, `soul`, `alternative`, etc.) and full-vocabulary chord progressions (including 9ths/11ths/13ths). Largest and cleanest primary pop/rock transition source; filter to pop/rock genres and deduplicate by normalized `(artist, title)` against all 1,217 test songs.
2. **Full-vocabulary ChoCo pop/rock splits** (e.g., **Robbie Williams** 65 songs, strictly deduplicated against 1,217). *(Do **not** use RWC Popular Music — 96–100 tracks in the 1,217 benchmark are RWC-Pop; do **not** use POP909 CL — it omits extensions above 7ths and would dilute Stage 3 extension priors.)*
3. **Verification Gate:** Run `tools/check_corpus_overlap.py` across all pop/rock and jazz sources against all 1,217 test songs and certify `0 overlapping songs` in the paper's Ethics/Reproducibility section.

> **Why not fold-isolated Billboard/Isophonics extraction?** Extracting separate transition matrices per fold from `train_indices` would require generating and pretraining **5 separate 5,000-song corpora** (~5× compute) and still uses the same dataset family. Using deduplicated external full-vocabulary pop/rock corpora (e.g., **Chordonomicon**) is both **5× cheaper** and **scientifically stronger**, because the synthetic pretraining corpus has *zero* provenance from Billboard, Isophonics, USPop2002, or RWC-Pop.

---

### 1.2 Verified Parity Audit vs. Akram et al.'s Official Repository (`mwaseemrandhawa/ChordFormer`)

Direct inspection of `https://github.com/mwaseemrandhawa/ChordFormer` (`confor_head16.py`, `README.MD`, `complex_chord.py`, `mir/nn/train.py`) confirmed a major finding: **all four architectural differences previously flagged against Akram's TASLP paper text (`num_heads=16`, `use_group_norm=True`, `convolution_first=True`, no relative positional encoding, and unused `final_fc1`) are ALREADY 100% identical to Akram's official public GitHub repository.** No backbone rewrite (`confor_orig.py`) is needed — we cite both Akram et al. (IEEE TASLP 2026) and their official repository `confor_head16.py`.

#### The 4 Real Differences vs. `mwaseemrandhawa/ChordFormer`

| # | Difference | Akram Official Repo (`mwaseemrandhawa/ChordFormer`) | Our Local Repo | Action for ISMIR 2027 |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Triad Vocabulary** | `triad_limit = 6` (`100` logits) | `triad_limit = 8` (`124` logits: adds `5` and `1`) | **Keep `triad_limit = 8`** as the sole intentional vocabulary extension, applied identically to Control & Fine-Tuned. |
| **2** | **`ReweightedLoss` Heuristic Clamps** | Pure `pow(max / N, power)` clipped at `max_clip` — **no heuristic clamps** (`confor_head16.py:41–55`). | 3 custom floor clamps default `True` (`confor_head16.py:74–114`):<br>• `b7_clamp`: raises `b7` from `1.843 → 3.602` (`min(max(0.8·w[7], 3.5), 0.85·w[7])`)<br>• `ninth_clamp`: raises `9` from `4.302 → 6.000` (`min(6.0, 0.6·min(w[#9], w[b9]))`)<br>• `triad_clamp`: raises `min` `1.678 → 2.000`, `sus4` `5.521 → 6.684`, `5` `4.976 → 5.981`. | **Disable all 3 clamps** (`b7_clamp=False, triad_clamp=False, ninth_clamp=False`) on **both** Control `(0.5, 10.0)` and Fine-Tuned `(0.5, 10.0)` for exact Akram formula parity. |
| **3** | **`complex_chord.py` `maj6` / `min6` / `6` Mapping & Stale `.pkl` Bug** | Maps `maj6`, `min6`, and `6` → **`ThirteenthTypes.add_13`** (Head 6, `L80–81, 115`), keeping `bb7` exclusively for `dim7`. | Maps `maj6`, `min6`, and `6` → **`SeventhTypes.add_bb7`** (Head 3, `L80–81, 120`). **Hidden bug caught:** `data/cross_subpart_weight0..4.pkl` still holds Akram's old counts (`bb7=4,378`, `13=141,165`) while `jams_xchord.h5d` actually has `bb7=185,746` (`1.71%`) and `13=46,690` (`0.43%`) — over-weighting `bb7` (`10.0` vs true `6.55`) and under-weighting `13` (`6.74` vs true `10.0`)! | **Revert `maj6`, `min6`, `6` → `ThirteenthTypes.add_13`** (matching Akram's repo, giving Head 6 ~4.5× more frames & orthogonal 7th/6th representation), rebuild `jams_xchord.h5d` (~30s, labels only), and recompute `cross_subpart_weight{0..4}.pkl` directly from the new `jams_xchord.h5d`. |
| **4** | **Training Hyperparameters** | `batch_size=24`, `float32`, `val_metric=loss` (`mir/nn/train.py:265`), 5-fold LR `{1e-3:60, 1e-4:30, 1e-5:30, 1e-6:10}`, `early_end_epochs=5`. | `batch_size=36`, `bfloat16` AMP, `confor_head16.py` defaults `--val_metric macro_f1`, 5-fold LR `{1e-3:28, 1e-4:15, 1e-5:10, 1e-6:5}`, `early_end_epochs=5`. | Pass **`--val_metric loss`** everywhere (matching Akram's repo); keep `batch_size=36`, `bfloat16` AMP, and `early_end_epochs=5` **100% identical** between Control & Fine-Tuned (and document `batch_size=36` / `bfloat16` cleanly). |

---

### 1.3 Training, Loss, and Hyperparameter Confounds

Auditing `paper/main.pdf` §4.3, `confor_head16.py:53–120, 680–754`, `pretrain_synthetic.py`, and `finetune_real_fold.py:140–210` revealed **7 training confounds** that must be unified across Control `(0.5, 10.0)` and Fine-Tuned `(0.5, 10.0)`:

1. **`ReweightedLoss` Hard Clamps (`confor_head16.py:55, 74–112`):**
   - `ReweightedLoss` currently enables three hand-tuned heuristic clamps **by default**: `b7_clamp=True`, `triad_clamp=True`, and `ninth_clamp=True`. Moreover, `confor_head16.py:730–737` only exposes `--no_b7_clamp` (leaving `triad_clamp=True` and `ninth_clamp=True` silently ON!).
   - **Fix:** Expose all three flags in both scripts and set **`b7_clamp=False, triad_clamp=False, ninth_clamp=False`** for **both** Control `(0.5, 10.0)` and Fine-Tuned `(0.5, 10.0)` so both use the pure, standard Akram et al. formula $w_k = \min\big((\max_j N_j / N_k)^{0.5},\, 10.0\big)$ with zero hand-crafted class floors.
2. **SpecAugment Asymmetry (`paper/main.pdf` §4.3):**
   - Previously, synthetic pretraining/replay applied SpecAugment while Control real training did not.
   - **Fix:** Keep real-domain augmentation **100% identical** between Control and Stage 2 Fine-Tuning (either pitch-shift only for both, or identical pitch-shift + SpecAugment for both). Synthetic pretraining may keep its standard acoustic augmentation (as part of the pretraining pipeline), or match identically — document clearly.
3. **Discriminative LR & Synthetic Replay (`paper/main.pdf` §4.3, §6):**
   - Previously, Fine-Tuning used discriminative LR (`[0.2, 0.5, 1.0]` or `[0.4, 0.7, 1.0]`) and 15% synthetic replay while Control used uniform LR and 0% replay.
   - **Fix:** For the flagship 1-to-1 verification, run Stage 2 Fine-Tuning with **`--no_discriminative_lr`** (uniform LR across all layers) and **`--replay_ratio 0.0 --replay_floor 0.0`**.
4. **LR Schedule, Batch Size, and Validation Metric Mismatch (`confor_head16.py:681, 744` vs. `finetune_real_fold.py`):**
   - `confor_head16.py` defaults to `val_metric='macro_f1'`, `batch_size=36` (or `48` in old runs), `learning_rates_dict={1e-3: 28, 1e-4: 15, 1e-5: 10, 1e-6: 5}`, `early_end_epochs=5`, and `load_checkpoint=True`.
   - `finetune_real_fold.py` uses `val_metric='loss'`, `batch_size=36`, `learning_rates_dict={1e-4: 12, 1e-5: 8, 1e-6: 4}`.
   - **Fix:** Standardize across both Control and Fine-Tuned:
     - Same `batch_size = 36`, same `AdamW`, same `bfloat16` AMP, same `val_metric = 'loss'` (cleanest, zero-confound checkpoint selection), same `early_end_epochs = 5`.
     - Control starts at `1e-3` (random init needs high initial LR to converge) with `{1e-3: 28, 1e-4: 15, 1e-5: 10, 1e-6: 5}` (early-stopped to convergence); Fine-Tuned starts at `1e-4` (standard pretrained fine-tuning LR) with `{1e-4: 12, 1e-5: 8, 1e-6: 4}` (or also verify an equal-LR-floor schedule so neither group is under-trained).
5. **Silent Train-from-Scratch Bug (`finetune_real_fold.py:165–173`):**
   - During our `v6.1` run, Fold 1 silently trained from random initialization when `pretrain_v6_1.best.sdict` was missing because line 172 only printed a `Warning:`.
   - **Fix:** Replace the warning with `raise FileNotFoundError(f"Pretrained weights not found: {pretrained_path}")` unless an explicit `--allow_scratch` flag is passed.
6. **Compute-Matching Transparency (`paper/main.pdf` §6):**
   - Reviewers will note that Pretrain + Fine-Tune sees more total gradient steps than Real-Only Control.
   - **Fix:** Ensure Control trains fully to convergence (verify validation loss plateaus before stopping; `early_end_epochs=5` confirms no further gains from extra real-only epochs) and report exact wall-clock hours and total gradient steps for both runs.

---

### 1.4 Evaluation & Metric Confounds

1. **Zero Logit Adjustment (`--tau 0.0`) & Zero Post-Hoc Bias Calibration:**
   - Neither Control `(0.5, 10.0)` nor Fine-Tuned `(0.5, 10.0)` will use `--tau > 0` or `calibrate_biases.py`. Both are evaluated straight out of the checkpoint.
2. **Single Unified Control Checkpoint Set:**
   - Earlier we caught that `evals/eval_heads_report.txt` and `val_chordformer_head16.py` had been run on different historical Control checkpoints. For the paper, train **one fresh 5-fold Control `(0.5, 10.0)`** under the exact new `confor_orig` architecture and evaluate **all** metrics (HMM/MIREX WCSR + 6-head CRF `tau=0.0`) from those exact 5 `.best.sdict` files.
3. **Complete Metric Suite + Statistical Significance:**
   - Report **all 12 MIREX/WCSR metrics** (`Root`, `MIREX`, `Thirds`, `MajorMinor`, `Triads`, `Sevenths`, `Tetrads`, plus all 5 inversion-aware variants), **Root+Quality & Quality-Only Frame/Class Accuracy**, **6-head CRF Frame Accuracy / Macro-Recall / Macro-Precision / Macro-F1**, and **per-class Recall/Precision/F1** for rare triads (`sus2`, `sus4`, `dim`, `aug`, `5`, `1`) and extensions (`7`, `b7`, `bb7`, `9`, `#9`, `b9`, `11`, `#11`, `13`, `b13`).
   - Report **5-fold mean ± std** AND **paired song-level statistical significance** across all 1,217 out-of-fold test songs (paired Wilcoxon signed-rank test / paired t-test with $p$-values) so small WCSR parity/gains (`+0.15%` to `+0.50%`) and large rare-chord gains are statistically attested.
4. **CRF Penalty Documentation (`eval_heads.py` vs. `xhmm_ismir.py`):**
   - `eval_heads.py` uses `τ_crf = 2.0` while `xhmm_ismir.py` uses `τ_crf = 30.0`. Keep both decoders **100% identical** between Control and Fine-Tuned, and document both decoder settings cleanly in the paper's Evaluation section.
5. **Minor Code/Paper Accuracy Check (`paper/main.pdf` §3.1/§4.1):**
   - Verify the exact `maj6`/`min6` label mapping (`bb7` vs. `13th`) in `complex_chord.py` against the paper text so the chord taxonomy table is 100% faithful to the implementation.

---

## 2. Reframing the Paper

### 2.1 Narrative Shift: Old Draft vs. New Paper

| Dimension | Old Draft (`paper/main.pdf`) | New Paper |
| :--- | :--- | :--- |
| **Primary Focus** | ACR training experiment trying to prove rare-chord distributional upweighting beats real-only training (with generator as background). | **1. The Modular Procedural Multitrack Generator & Its Techniques** (primary contribution), followed by **2. Flagship ACR Verification** demonstrating its practical utility in sim-to-real transfer. |
| **Core Scientific Claim** | Aggressive rare-chord oversampling (`15.6× sus2`, `12.3× b9`) drives rare-chord gains, accepting a `-1.90 pp` MIREX WCSR drop as a trade-off. | **Exploratory / Operating-Point Framing:** A controllable, GM-only procedural generator exposes acoustic, timbral, and structural knobs; by tuning to a well-calibrated operating point (`v6.1`-class, verified via a 100-song pre-flight audit), synthetic pretraining achieves **WCSR/MIREX parity or better** against a 1-to-1 real-only Control **while substantially boosting rare-chord and upper-extension recall/F1** — with zero logit adjustment, zero replay, and zero discriminative LR. |
| **Generator System Described** | Legacy v1/v2 (`65/35` pop/jazz, `r_nat=0.50`, `S_triad=3.0×`, single `FluidR3_GM`, Java renderer, no macro-structure, `p_NC=0.01`, `p_inv=0.10`, `460 h`). | **Modern v6.1+ System:** Modular **GM SoundFont-only** (`MuseScore_General_Full`, `FatBoy`, `GeneralUser_GS`, `TimGM6mb`) + **C++20 native backend (`pcg_native`)** (~2.5× E2E speedup, bit-verified parity), **sub-section 4/8-chord harmonic cell looping**, bass-absent arrangements (`85%` bass), CC64 pedal lift on `1`, multi-amp `5` distortion, split-band dry low-end reverb, calibrated `compand`/EQ CQT bracketing, lossy codec augmentation, clean non-overlapping symbolic priors, and the **100-song pre-flight audit**. |
| **Zero-Shot Proof** | Absent from `paper/main.pdf`. | **Dedicated Section & Table:** Zero-shot evaluation of the synthetic-only pretrained model on 1,217 real songs (`~78%` Root, `~77%` MIREX, rare triads & 9ths beating Control zero-shot) — direct proof of standalone acoustic and musical realism. |
| **Design-Principle Ablation** | Absent. | **Compact Evolution/Ablation Narrative (`v2 → v4 → v5 → v6 → v6.1`):** Shows empirically what actually closes the sim-to-real gap (CQT bracketing, realistic `ΔN`, clean pitch-bin detuning, 4/8-chord sub-section looping) vs. what hurts (extreme rare-chord oversampling, uncalibrated global detune blurring CQT bins). |

### 2.2 Proposed New Paper Outline
1. **Abstract & Introduction** — Motivation for open, controllable, zero-copyright multitrack audio synthesis with exact frame-level chord ground truth; overview of the GM-only modular generator and headline zero-shot + 1-to-1 `(0.5, 10.0)` ACR results.
2. **Related Work** — Synthetic music datasets (Slakh2100, CocoChorales, SynthTab, etc.), symbolic-to-audio rendering, and Automatic Chord Recognition (ChordFormer / Conformer-CRF / class-imbalance mitigation).
3. **Probabilistic Composition Generator Architecture** *(Core Section)*
   - Clean, deduplicated harmonic transition modeling (Chordonomicon / full-vocabulary pop/rock + deduplicated iReal Pro / Weimar Jazz) and bimodal natural/quota-driven operating points.
   - Macro-structure & sub-section 4/8-chord harmonic cell looping (`_generate_structured()`).
   - Multi-instrument voicing, bass-absent arrangements, articulation, and humanization (CC64 pedal lift on `1`, multi-amp `5` distortion).
   - Modular GM SoundFont synthesis + C++20 `pcg_native` backend + acoustic mastering (split-band dry low-end reverb, calibrated `compand`/EQ CQT bracketing, lossy codec chain).
   - **Pre-Flight Distribution & Acoustic Gate (`tools/audit_preflight.py`):** 100-song automated verification of label priors, macro-structure metrics (`unique_chords`, `top4_share`, `adj_4loop`), and CQT statistics before full 5k rendering.
4. **Experimental Setup: Confound-Free ACR Verification**
   - 1,217-song 5-fold benchmark, zero-overlap certification against symbolic priors.
   - Exact ChordFormer architecture (Akram et al. 2026: `NL=4, d=256, H=4, BatchNorm, MHSA-first, Relative Positional Encoding`) extended only to `triad_limit=8` (`5` and `1`).
   - Strict 1-to-1 `(0.5, 10.0)` protocol: identical loss (`power=0.5, max_clip=10.0`, no heuristic clamps), identical optimizer/AMP/augmentation, uniform LR, zero replay, zero logit adjustment (`tau=0.0`).
5. **Results & Analysis**
   - **5.1 Zero-Shot Sim-to-Real Transfer** (synthetic-only model on 1,217 real songs).
   - **5.2 Strict 1-to-1 `(0.5, 10.0)` Control vs. Pretrained+Fine-Tuned** (all 12 MIREX/WCSR metrics, 6-head CRF Frame Acc / Macro-Recall / Macro-F1, per-class rare triad & extension table, paired significance tests).
   - **5.3 Generator Design Ablations** (showing the impact of CQT bracketing, `ΔN`, detune cap, and 4/8-chord looping across iterations).
   - **5.4 Representation Retention / Weight-Drift Analysis** (cosine similarity & per-head drift from Stage 1 to Stage 2).
6. **Limitations & Conclusion** — GM SoundFont timbral ceiling vs. portability trade-off, compute budget transparency, and future extensions (vocals/lyrics, other MIR tasks such as beat/key/structure).

---

## 3. Step-by-Step Execution Plan

### Phase 1: Codebase & Leakage Cleanup (Before Any New Runs)
1. **Replace Pop/Rock Symbolic Priors (in `probabilistic-composition-generator`):**
   - Ingest deduplicated full-vocabulary pop/rock sources (e.g., **Chordonomicon** pop/rock subset + optional **Robbie Williams**; *no RWC-Pop, no POP909 CL*), keeping deduplicated iReal Pro + Weimar Jazz priors (`115` overlapping tracks excluded via `tools/overlap_exclude_jazz.txt`).
   - Write & run `tools/check_corpus_overlap.py` to deduplicate against the 1,217-song benchmark manifest and certify **0 overlapping songs**.
   - Re-verify transition matrices and ensure 100-song pre-flight label distributions (`N ~4.5%`, `inv ~2%`, `sus2/dim/aug/5/1` targets, `P(b7|maj)`) remain in the `v6.1` operating-point corridor.
2. **Align Chord Taxonomy & Weight Pickles with Akram's Official Repo (in `ChordFormer-Artificial-Dataset-Benchmarking`):**
   - Keep `confor_head16.py`'s Conformer backbone as-is (already 100% identical to `mwaseemrandhawa/ChordFormer`, retaining `triad_limit=8` for `5` and `1`).
   - Revert `maj6`, `min6`, and `6` in `complex_chord.py` from `SeventhTypes.add_bb7` back to `ThirteenthTypes.add_13` (matching Akram's repo, giving Head 6 ~4.5× more frames and eliminating the stale `.pkl` mismatch).
   - Rebuild `dataset/jams_xchord.h5d` (labels only, ~30s) and recompute `data/cross_subpart_weight{0..4}.pkl` directly from the regenerated `jams_xchord.h5d`.
3. **Eliminate Training Script Confounds:**
   - Expose `--no_b7_clamp --no_triad_clamp --no_ninth_clamp` cleanly in both `confor_head16.py` and `finetune_real_fold.py`, and set all three clamps **OFF** for both runs (matching Akram's pure `ReweightedLoss`).
   - Harden `finetune_real_fold.py:172` so a missing `--pretrained_path` raises `FileNotFoundError` instead of silently training from scratch.
   - Standardize `--batch_size 36`, `--val_metric loss` (matching Akram's `mir/nn/train.py:265`), `early_end_epochs = 5`, identical real-domain augmentation, `--replay_ratio 0.0`, and `--no_discriminative_lr`.

### Phase 2: Clean Non-Leaked Corpus Generation & Pre-Flight Gate
1. **100-Song Pre-Flight Run (`v7` / clean-prior `v6.1`):**
   - Generate 100 songs with the clean deduplicated pop/rock priors and the exact `v6.1` acoustic/structural operating point (`--bass-percent 85`, 4/8-chord sub-section looping, `detune ≤ 8c`, calibrated CQT `std ~0.145, ΔN ~0.27`).
   - Run `tools/audit_preflight.py` and verify every gate passes (0% overlap, label priors, `unique_chords / top4_share / adj_4loop`, CQT mean/std/`ΔN`) **before** rendering all 5,000 songs.
2. **Full 5,000-Song Clean Corpus Render & HDF5 Extraction:**
   - Render 5,000 songs using the C++20 `pcg_native` backend, build `synth_cqt` and `synth_xchord` HDF5s, and record exact render time and corpus hours for the paper.

### Phase 3: Flagship 1-to-1 `(0.5, 10.0)` Experimental Matrix
All runs use the **exact `mwaseemrandhawa/ChordFormer` `confor_head16.py` backbone** (`NL=4, d=256, H=16, GroupNorm, conv-first, triad_limit=8`, with `maj6/min6/6 → add_13`), **pure `ReweightedLoss(power=0.5, max_clip=10.0)` with all 3 heuristic clamps OFF and freshly computed `cross_subpart_weight{0..4}.pkl`**, **`batch_size=36`**, **`val_metric=loss`**, and **zero logit adjustment (`tau=0.0`)**:

| Run | Purpose | Key Settings |
| :--- | :--- | :--- |
| **1. Real-Only Control `(0.5, 10.0)` (5 folds)** | Primary 1-to-1 baseline | Random init, 1,217 real 5-fold CV, `power=0.5, max_clip=10.0`, no clamps, uniform LR, `0%` replay, `val_metric=loss`, early stop `5`. |
| **2. Synthetic Pretrain `v7` (Stage 1)** | Zero-shot benchmark + Stage 2 init | 5,000 clean non-leaked songs, `power=0.5, max_clip=10.0`, no clamps, `val_metric=loss`. |
| **3. Pretrained → Fine-Tuned `(0.5, 10.0)` (5 folds)** | Flagship experimental group | Init from Stage 1 `v7.best.sdict`, 1,217 real 5-fold CV, `power=0.5, max_clip=10.0`, no clamps, uniform LR (`--no_discriminative_lr`), `0%` replay (`--replay_ratio 0.0`), `val_metric=loss`, early stop `5`. |
| *(Optional)* **4. `(1.0, 1.0)` Companion Pair** | Secondary unweighted check | Already validated in `v6.1` (`ft_v6_1_ctrl`); optional repeat on `confor_orig` + clean `v7` if we want a 2×2 table (`(1.0, 1.0)` and `(0.5, 10.0)`). |

### Phase 4: Complete Evaluation & Statistical Verification
1. **Zero-Shot Evaluation of Stage 1 `v7`** on all 1,217 real songs:
   - `val_chordformer_head16.py` (all 12 MIREX/WCSR metrics + Root+Qual/Qual-Only Frame & Class Acc).
   - `eval_heads.py --tau 0.0` (6-head CRF Frame Acc, Macro-Recall, Macro-Precision, Macro-F1, per-class breakdown + confusion matrices).
2. **5-Fold Out-of-Fold Evaluation of Control `(0.5, 10.0)` vs. Fine-Tuned `(0.5, 10.0)`:**
   - Identical `val_chordformer_head16.py` and `eval_heads.py --tau 0.0` commands on both sets of 5 checkpoints.
   - Compute 5-fold `mean ± std` AND **song-level paired significance tests** (Wilcoxon signed-rank + paired t-test across all 1,217 songs) for Root, MIREX, MajorMinor, Triads, Sevenths, Tetrads, and rare-chord recall/F1.
3. **Weight-Drift & Representation Analysis:**
   - Measure cosine similarity and relative L2 drift per Conformer block and per classification head from Stage 1 `v7` to Stage 2 `ft_v7`.

### Phase 5: Paper Drafting & Publication Figures
1. **Draft the new LaTeX manuscript** around the Section 2.2 outline (Generator Techniques → Pre-Flight Gate → Zero-Shot Realism → Confound-Free 1-to-1 `(0.5, 10.0)` ACR Verification).
2. **Generate clean publication figures:**
   - **Figure 1:** End-to-end modular GM-only + `pcg_native` generator architecture & pre-flight gate diagram.
   - **Figure 2:** Acoustic & structural realism alignment (CQT distribution / `ΔN` / macro-structure `unique_chords`, `top4_share`, `adj_4loop` vs. real music).
   - **Figure 3:** Per-class rare triad (`sus2, sus4, dim, aug, 5, 1`) and extension (`7, b7, bb7, 9, #9, b9, 11, #11, 13, b13`) Recall & F1 comparison: Real Control `(0.5, 10.0)` vs. Zero-Shot `v7` vs. Fine-Tuned `(0.5, 10.0)`.
   - **Table 1:** Zero-shot progression / generator ablation (`v2 → v4 → v5 → v6 → v6.1 → v7 clean`).
   - **Table 2:** Flagship 1-to-1 `(0.5, 10.0)` 5-fold WCSR/MIREX + 6-head Macro-F1 + paired significance tests.
