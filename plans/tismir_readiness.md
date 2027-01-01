# Dual-Track Readiness Checklist: TISMIR & ICLR 2027 ML for Audio Workshop

**Paper:** Distribution-Shifted Synthetic Multitrack Pretraining for Large-Vocabulary Audio Chord Recognition

**Dual-Venue Strategy (100% Policy-Compatible):**

1. **Journal Track (Archival):** *Transactions of the International Society for Music Information Retrieval* (TISMIR) — Research Articles Track ($\le 8,000$ words in `tismir.cls`). Target Submission: **Mid-January 2027** (positions paper for the **ISMIR 2027 Presentation Track**).

2. **ML Conference Workshop Track (Non-Archival):** **ICLR 2027 Workshop on Machine Learning for Audio** (San Francisco, CA — April 29–30, 2027) — **4-Page Extended Abstract** (excluding references/appendices, formatted in `iclr2027_conference.sty`) + **Live Demo Track**.

   * **Why Dual Submission Works:** The ICLR 2027 ML for Audio Workshop is explicitly **non-archival** and welcomes ongoing work and papers under review at journals. TISMIR explicitly permits preprints and non-archival workshop presentations.

   * **Key ICLR 2027 Workshop Dates:**

     * **Nov 29, 2026:** Official ICLR Workshop Acceptance Notification & OpenReview Portal Launch

     * **Feb 1, 2027 (AoE):** Workshop Submission Deadline (4-page Extended Abstract + Supplementary Appendix + Demo pitch)

     * **Feb 26, 2027 (AoE):** Mandatory Author Acceptance Notification

     * **Apr 29–30, 2027:** In-person Workshop at ICLR 2027 (San Francisco, CA — easy travel from UCLA, featuring organizers Chris Donahue, Minje Kim, Shri Narayanan, Brian Kulis, and keynote Julius O. Smith III)

## Top-3 Gatekeeper Priorities (Shared Across Both Venues)

If compute or time becomes constrained, these three deliverables take absolute precedence:

1. **Zero-Leakage Generator Rebuild:** Exclude all 1,217 test-benchmark songs (McGill Billboard, Isophonics, USPop2002/MARL) from the generator's symbolic Markov transition tables and quota prior calibration.

2. **Distribution-Shift Isolation Ablation:** Compare equal-size synthetic corpora (`natural_only` vs. `quota_targeted` vs. `full`) at matched pretraining steps to prove the rare-chord quota scheduler drives the tail recall gains.

3. **Closing the WCSR Gap & Equal-Compute Baseline:** Add a compute-matched real-only baseline (31 epochs) and apply validation-tuned logit adjustment ($\tau_{\text{ext}}$) during Harte CRF decoding to recover MIREX WCSR parity while retaining rare-chord recall gains.

## 11-Week Execution Timeline & Deliverables

### Phase 0: arXiv `v1` Launch & Zero-GPU Analytics (Weeks 1–2: Nov 11 – Nov 24, 2026)

*Goal: Get `v1` live on arXiv and extract maximum statistical and metric value from existing 5-fold checkpoints (`s0`–`s4`) on CPU.*

* \[ \] **arXiv `v1` Publication:** Clear `cs.SD` endorsement (`HDAPOF`) and verify live arXiv identifier (`arXiv:2611.XXXXXv1`).

* \[ \] **Validation-Tuned Logit Adjustment Sweep (**$\tau_{\text{ext}}$**):** Modify `extractors/xhmm_ismir.py` to apply a prior offset $-\tau_{\text{ext}}\mathbb{I}(e \neq \text{N})$ on extension heads ($7, 9, 11, 13$) during Harte template scoring. Tune $\tau_{\text{ext}}$ on the 243-song `val` split per fold and plot the **Pareto frontier (Rare-Chord Recall vs. MIREX WCSR)** on the test folds.

* \[ \] **Directional Segmentation Metrics (`mir_eval.chord`):** Compute under-segmentation ($S_{\text{under}}$), over-segmentation ($S_{\text{over}}$), and harmonic directional hamming distance across all 1,217 songs to show how $\tau_{\text{crf}}$ and synthetic pretraining affect chord boundary stability.

* \[ \] **Per-Song Bootstrap Confidence Intervals & Paired Tests:** Run 1,000-iteration song-level bootstrap resampling over the 1,217 test songs to report 95% CIs and paired Wilcoxon signed-rank $p$-values (since rare chords cluster in specific tracks, song-level bootstrap is much more rigorous than 5-fold standard deviation).

* \[ \] **Full Per-Class Breakdown & Confusion Matrices:** Generate a complete table of Precision, Recall, $F_1$, and frame support for all 18 qualities/extensions, plus row-normalized confusion matrices showing which false-positive classes absorb majority `maj`/`min` frames and why `1`, `7`, and `13` regress.

**Phase 0 Deliverable:** `scripts/eval_phase0_tismir.py` + Pareto curve figure + Bootstrap CI tables (0 GPU hours).

### Phase 1: Zero-Leakage Corpus Generation (Weeks 3–4: Nov 25 – Dec 8, 2026)

*Goal: Rebuild the 5,000-track synthetic corpus once using strictly out-of-benchmark symbolic sources so a single 460h corpus is 100% leakage-free across all 5 folds.*

* \[ \] **Out-of-Benchmark Symbolic Transition Extraction:** Rebuild `chord_gen.py` Markov tables (L2, L1, L0, bass, and prefix tries) exclusively from **Weimar Jazz Database + iReal Pro + non-overlapping ChoCo splits** (e.g., RWC-Pop, Real Book, Nottingham, Wikifonia, Rock Corpus), strictly excluding McGill Billboard, Isophonics (Beatles/Queen), and USPop2002/MARL.

* \[ \] **Leakage-Free Quota Calibration:** Calibrate target quota floors $Q_k$ using only training-split statistics (or fixed music-theoretic target proportions) rather than the full 1,217-song benchmark prior.

* \[ \] **Synthesize & Extract CQT HDF5 (`v2` Corpus):** Render the 5,000 leakage-free multitracks (2,500 natural + 2,500 quota-targeted) with FluidSynth + `project_condition_corpus.py` random-mix augmentation and pack the 21.8 GB CQT HDF5.

* \[ \] **(Optional) Shell-Voicing / Dry-Stem Mini-Subsets:** Export HDF5 index slices or a 1,000-track dry-stem / shell-voiced subset for the Fold 0 acoustic/voicing ablations.

**Phase 1 Deliverable:** Zero-leakage 5,000-track synthetic CQT HDF5 corpus + updated Figure 1 distribution plot.

### Phase 2: Fold 0 Single-Split Ablation Matrix (Weeks 5–6: Dec 9 – Dec 22, 2026)

*Goal: Run controlled ablations on Fold 0 (`s0`) at \~20% of full CV compute cost to isolate every design choice in the generator and curriculum.*

* \[ \] **Ablation 1 — Distribution Shift Isolation (Equal Size,** $N=2,500$**):**

  * Pretrain on `natural_2500` (unshifted empirical prior, AAM-style) $\to$ Stage 2 Finetune.

  * Pretrain on `targeted_2500` (quota-scheduled) $\to$ Stage 2 Finetune.

  * Pretrain on `mixed_2500` ($50/50$ subsample of full corpus) $\to$ Stage 2 Finetune.

* \[ \] **Ablation 2 — Equal-Compute Real-Only Control:** Train the Real-Only baseline for **31 epochs** on Fold 0 with a matched total step/LR budget (and test with discriminative LRs) so pretraining is never confounded with extra gradient updates.

* \[ \] **Ablation 3 — Curriculum Components (Fold 0):**

  * Synthetic-Only evaluation (zero-shot on Fold 0 test set without real finetuning).

  * Stage 1 Pretrain $\to$ Naive Finetune (uniform LR $s_{lr}=[1,1,1]$, no curriculum replay $\rho=0$).

  * Stage 1 Pretrain $\to$ Finetune with Discriminative LR only ($s_{lr}=[0.2, 0.5, 1.0]$, $\rho=0$).

  * Stage 1 Pretrain $\to$ Finetune with Floor Replay only ($s_{lr}=[1,1,1]$, $\rho_{\min}=0.10$).

* \[ \] **Ablation 4 — Acoustic & Voicing Faithfulness (Fold 0):**

  * Dry SoundFont stems (no FFmpeg overdrive/reverb/detuning/dropout) vs. full Random-Mix pipeline.

  * Shell voicings (dropping upper extensions) vs. physically constrained 100%-sounding voicings.

* \[ \] **Ablation 5 — Loss Reweighting Sensitivity (**$\alpha$ **Sweep):** Compare $\alpha \in \{0.0, 0.25, 0.50, 0.75\}$ on real-only vs. Sim-to-Real to empirically prove that stronger inverse-frequency reweighting alone degrades rare-chord generalization without synthetic acoustic support.

**Phase 2 Deliverable:** Completed Fold 0 Ablation Table isolating generator quotas, voicing faithfulness, random-mix augmentation, and curriculum finetuning.

### Phase 3: 5-Fold Flagship Runs & Published Baselines (Weeks 7–8: Dec 23, 2026 – Jan 5, 2027)

*Goal: Run full 5-fold cross-validation (`s0`–`s4`) on the leakage-free corpus and benchmark against published architectures.*

* \[ \] **5-Fold Flagship Sim-to-Real Curriculum (Leakage-Free Corpus):** Run 5-fold Stage 2 finetuning (`s0`–`s4`) initialized from the leakage-free Stage 1 checkpoint; evaluate both unadjusted ($\tau_{\text{ext}}=0$) and validation-calibrated ($\tau_{\text{ext}}^*$) decoding.

* \[ \] **Original ChordFormer \[9\] Reproduction & Transfer (`triad_limit=6`, 100 logits):**

  * Train the exact Akram et al. \[9\] specification ($h=4$, BatchNorm, MHSA-first, relative positional encoding, 6 triad qualities) on the 5 real folds (Baseline) and with our Sim-to-Real curriculum.

  * This single 5-fold pair satisfies three reviewer demands simultaneously: (1) direct comparison against published ChordFormer numbers, (2) architectural ablation justifying our $h=16$/GroupNorm/conv-first/8-quality modifications, and (3) proof that our synthetic corpus transfers to a second architecture.

* \[ \] **Out-of-Benchmark Generalization Check:** Evaluate the 5-fold models zero-shot on an external annotated corpus not in the 1,217-song benchmark (e.g., JAAH jazz corpus or RWC-Pop subset) to demonstrate cross-corpus generalization.

**Phase 3 Deliverable:** Final 5-fold Tables 1 & 2 (with 95% bootstrap CIs) comparing Original ChordFormer \[9\], Modified ChordFormer Control (24 & 31 ep), and Sim-to-Real Curriculum (raw & logit-calibrated).

### Phase 4: TISMIR Manuscript Expansion & Submission (Week 9: Jan 6 – Jan 15, 2027)

*Goal: Format in `tismir.cls` (*$\le 8,000$ *words), double-blind anonymize the review PDF, update arXiv to `v2`, and submit to TISMIR.*

* \[ \] **Migrate to TISMIR LaTeX Template (`tismir.cls`):**

  * Switch document class and bibliography style to TISMIR's official template.

  * Verify word count stays strictly $\le 8,000$ words (including references, captions, and footnotes).

* \[ \] **Structural & Mathematical Enhancements for Journal Depth:**

  * Add **Algorithm 1** pseudocode box for the deterministic quota scheduler (Eq. 3) and 1-/2-step bridge splicing.

  * Expand the musicological derivation of the Hungarian voice-leading cost $d_{\text{vl}}$, Neo-Riemannian $P/L/R$ bonus $B_{\text{plr}}$, and guitar fretboard span constraints.

  * Move granular file names (`target_corpus_gen.py`, per-patch GM IDs, exact millisecond jitter arrays) into a clean **Appendix / Supplementary Table** so the main prose reads like a flagship journal article.

* \[ \] **Literature & Citation Verification Pass:**

  * Expand Related Work to cover **long-tail learning** (Menon et al. logit adjustment; Kang et al. decoupled classifier retraining; Cui et al. class-balanced loss).

  * Double-check exact page numbers and numerical quotes for Humphrey & Bello \[6\] (77.6% / 58.8%), Koops et al. \[7\] (>40% disagreement), Ostermann et al. \[15\], and Majchrzak & Mańdziuk \[16\].

* \[ \] **Open-Source Reproducibility & Double-Blind Packaging:**

  * Tag both GitHub repositories at the exact release commit (`v2.0-tismir`), verify SoundFont redistribution licenses (provide a download script for `.sf2` files rather than hosting restricted binaries directly), and include a one-command reproduction `README.md`.

  * Update your existing arXiv entry (`Replace` $\to$ `v2`) with full author metadata and GitHub URLs, and upload the anonymized build (using `anonymous.4open.science` links) to the TISMIR portal.

**Phase 4 Deliverable:** Submitted TISMIR full manuscript + Updated arXiv `v2`.

### Phase 5: ICLR 2027 ML for Audio Workshop Condensation & Live Demo Prep (Weeks 10–11: Jan 16 – Feb 1, 2027)

*Goal: Distill the completed TISMIR `v2` manuscript into a high-impact 4-page ICLR Extended Abstract (+ unlimited appendix) tailored to representation learning & Sim-to-Real audio audiences, and opt into the Live Demo session.*

* \[ \] **Condense to 4-Page ICLR Extended Abstract (`iclr2027_conference.sty`):**

  * **Page 1 (Intro & Problem):** Frame the 1,217-song Zipfian skew as a **long-tail audio representation learning & Sim-to-Real domain adaptation** problem (speaking directly to ICLR reviewers).

  * **Page 2 (Methodology):** Compact diagram/summary of the Quota-Scheduled Composition Generator + Physically Constrained Voicings + Stage 2 Inverted Discriminative LR & Floor Replay Curriculum.

  * **Page 3 (Core Results & Ablations):** 5-fold flagship comparison (Original ChordFormer vs. Modified Variant, Real-only 31-ep vs. Sim-to-Real) + the Fold 0 Distribution-Shift Isolation table (`natural_2500` vs. `targeted_2500`).

  * **Page 4 (Pareto Analysis & Discussion):** The Validation Logit-Adjustment ($\tau_{\text{ext}}$) Pareto curve (closing the WCSR gap while boosting rare-chord recall) + overtone/register analysis.

  * **Unlimited Appendix (After References):** Attach the full mathematical derivations from the TISMIR paper (Algorithm 1 quota scheduling, Hungarian voice-leading equations, FFmpeg random-mix chain, and 18-class confusion matrices) as supplementary material in the same PDF.

* \[ \] **Double-Blind OpenReview Check & Required ICLR AI Disclosure:**

  * Ensure `\iclrfinalcopy` is commented out (activating double-blind line numbers and `Anonymous authors`), replace GitHub links with `anonymous.4open.science`, and include the mandatory ICLR 2027 **AI Use Statement** section (which does not count toward the 4-page limit).

* \[ \] **Opt-In to the Workshop Live Demo Session:**

  * The ICLR ML for Audio Workshop specifically invites authors to indicate at submission time if they want to present a **live interactive demo** alongside their poster.

  * Package a lightweight browser/Gradio interface (backed by your real-time inference pipeline / ONNX / TensorRT weights) that lets workshop attendees play or upload polyphonic audio/jazz progressions and visualize the 6 decomposed chord heads ($S_t, b_t, 7, 9, 11, 13$) and live $\tau_{\text{ext}}$ sensitivity slider in real time.

**Phase 5 Deliverable:** 4-page ICLR Workshop submission on OpenReview by **Feb 1, 2027** + Live Demo opt-in.

## Summary of Milestones & Venue Calendar

| Milestone Date | Key Deliverable | Venue / Target | Compute Needed | 
| ----- | ----- | ----- | ----- | 
| **Nov 24, 2026** | arXiv `v1` live + Phase 0 CPU script (Bootstrap CIs, `mir_eval` segmentation, $\tau_{\text{ext}}$ WCSR Pareto curve, 18-class table) | **arXiv `v1`** | **0 GPU hrs** | 
| **Nov 29, 2026** | ICLR 2027 Workshop acceptance notifications & OpenReview submission portal goes live | **ICLR Workshop** | **None** | 
| **Dec 8, 2026** | Zero-leakage 5,000-track synthetic corpus (`v2` HDF5) built exclusively from Weimar + iReal Pro + non-benchmark ChoCo splits | **Both Venues** | **CPU / FFmpeg only** | 
| **Dec 22, 2026** | Fold 0 Ablation Suite (`natural` vs. `targeted`, 31-ep equal-compute control, curriculum breakdown, $\alpha$ sweep, dry vs. random-mix) | **Both Venues** | **\~15–20% CV budget** | 
| **Jan 5, 2027** | Full 5-fold flagship runs + Original ChordFormer \[9\] 5-fold reproduction + JAAH/external zero-shot evaluation | **Both Venues** | **Full 5-fold GPU run** | 
| **Jan 15, 2027** | Update arXiv to `v2` + Submit anonymized $\le 8,000$-word `tismir.cls` manuscript to TISMIR | **TISMIR Journal** | **Writing only** | 
| **Feb 1, 2027** | Submit 4-page Extended Abstract (+ Appendix & Live Demo opt-in) on OpenReview | **ICLR 2027 ML for Audio** | **Writing only** | 
| **Feb 26, 2027** | ICLR 2027 Workshop acceptance notification | **ICLR 2027 ML for Audio** | **None** | 
| **Apr 29–30, 2027** | Present poster / contributed talk + live demo in San Francisco, CA | **ICLR 2027 (SF)** | **In-Person Event** | 
| **Fall 2027** | Present accepted TISMIR journal paper on the main conference stage | **ISMIR 2027** | **In-Person Event** | 
