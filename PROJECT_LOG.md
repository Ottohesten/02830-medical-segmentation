# Project log — Where to Look First

Everything we have tried, measured, decided, kept or dropped, with dates. Entries are kept even when the idea was
dropped, so the reasons stay on record for the report and the defense.

- **Order:** oldest first, grouped by date. Add new entries at the bottom.
- **Date:** every entry starts under a `## YYYY-MM-DD` heading (use the date the work was done).
- **Tags:** `[result]` a measured number · `[experiment]` something we tried · `[decision]` a choice we made ·
  `[dropped]` an option we rejected, with the reason · `[idea]` not tried yet · `[supervisor]` input from Kristine ·
  `[admin]` setup, tools, course logistics.
- **Numbers** come from code that was actually run. Say where the file is (e.g. `results/kits100/...`).
  Exploratory numbers that are not (yet) in the repo are marked **exploratory**.
- Entries before 2026-10-19 were reconstructed afterwards from the git history and the group's notes.
  Dates marked "approx." are uncertain.

Overview of the project and where everything is: [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md).

---

## approx. 2026-09-02 – 2026-09-15 (weeks 1–3): choosing and framing the project

- `[decision]` Work on Kristine Aavild Sørensen's medical-imaging pitch (`medical_imaging_kajul_E2026.pptx`).
  Reason: the pitch defines its own evaluation axis, "Dice per unit human effort", and public datasets exist.
- `[decision]` The contribution is the human–AI review layer (prioritizing, reviewing, correcting), not a new
  segmentation model. A strong existing model is infrastructure.
- `[supervisor]` Pitch slide 8: "Not about optimizing Dice, but about optimizing accuracy per unit human effort."
  Existing models are "a starting point – not the project contribution".
- `[dropped]` Building or optimizing a segmentation architecture — against the pitch, weeks of training, open-ended risk.
- `[decision]` Four directions were considered: (1) faster correction tools, (2) uncertainty-guided review,
  (3) ranking cases by predicted quality, (4) learning from corrections. We combine them instead of picking one.
- `[dropped]` (1) faster correction tools (brush vs. scribbles vs. click prompts) as the main project.
  Interactive prompt models (SAM2 / MedSAM) were looked at but never adopted.
- `[decision]` Learning from corrections stays in scope only as a side experiment where ground truth plays the reviewer.
  The model stays frozen during user tests.
- `[dropped]` Fine-tuning on corrections from the real study — about 10 participants × 10 scans is far too little.
  Letting the model learn during the study — later participants would get a better model, which mixes up interface
  and model effects.
- `[decision]` Pretrained nnU-Net weights (TotalSegmentator), inference only in G1/G2; training only in G3.
- `[decision]` Staged build order: (1) pretrained model end-to-end with Dice, (2) simple ranking signal,
  (3) review interface tested early, (4) learning loop with a simulated reviewer, (5) trained quality predictor.
  1–3 are core, 4–5 can be dropped.
- `[dropped]` A strictly sequential plan with a trained quality predictor first — GPU-weeks, one delay blocks
  everything, user testing would land in weeks 10–13.
- `[decision]` Dataset criterion: errors must be visible to non-clinicians (organs with recognizable shapes).
- `[dropped]` ImageCAS (coronary arteries) — thin vessels, errors hard to judge for lay people.

## 2026-09-15 / 16: lightning presentation, repository

- `[decision]` Title: "Where to Look First: Prioritizing Human Review of AI Medical Image Segmentation"
  (generic, no organ, since the dataset was not chosen yet).
- `[dropped]` "Uncertainty Segmentation/Quantification of CT-based scans of Brain Tumors" — brain tumors are imaged
  with MR, not CT. "Dice per Minute: …" — saved for the report.
- `[decision]` Motivation written as a need (slow manual review is the bottleneck), not as a list of features.
- `[admin]` Repository created by Otto (`Initial commit`, `uv initial commit`).

## 2026-09-22: premortem, goals, plan

- `[decision]` Goals. **G1 (core):** rank scans by likely failure without ground truth. **G2 (core):** a review
  interface that guides the reviewer to uncertain regions, tested in a user study. **G3 (stretch):** fine-tune the
  model on corrections. Out of scope: new architectures, clinical validation, deployment.
- `[decision]` Plan: tracer bullet weeks 4–5; G1 ("the monkey", hardest part first) weeks 5–7; interface in parallel
  on mocked scores weeks 6–9, pilot week 8; user study weeks 9–10; G3 weeks 10–11; paper weeks 11–13.
  Go/no-go on G1 after week 7; fallback = region-level guidance and report a negative result.
- `[dropped]` Training our own model first (premortem story: six weeks lost). User test only at the end (premortem
  story: a polished UI with nothing tested before week 12).
- `[decision]` G1 evaluation: review curve ("failure detection vs. share of scans sent to review") and quality curve
  ("final quality vs. amount of correction"), each summarized by the area under the curve (AUC). References: random
  order, predicted organ volume, oracle (true Dice). Spearman ρ is secondary.
- `[supervisor]` These outcome measures are the ones on Kristine's pitch slide 8.

## 2026-09-23: tracer bullet, environment, first G1, dataset switch

- `[decision]` G2 outcome per corrected scan: (Dice after − Dice before) / minutes. Participants edit the model's mask.
- `[dropped]` Dice after correction alone — mostly measures how easy the scan was.
- `[decision]` Within-subject study: each participant corrects 3 scans with and 3 without the heatmap, sees each
  scan once; scans and condition order balanced over 4 participant types. Paired Wilcoxon test.
- `[dropped]` The same person seeing a scan both with and without heatmap (learning effect); fixed scan–condition
  pairs (scan difficulty would be mixed up with the heatmap).
- `[decision]` Environment: uv, Python 3.12, torch 2.2.2, numpy 1.26.4, TotalSegmentator 2.18.0, nnunetv2 2.8.1;
  one lock file for Intel Mac, Apple Silicon Mac and Linux (HPC); one YAML config per environment.
- `[dropped]` Python 3.13 — no torch build for Intel macOS.
- `[decision]` Repository moved out of OneDrive (syncing `.venv` and gigabytes of data caused risk of conflicts).
- `[decision]` nnU-Net is called directly with TotalSegmentator's preprocessing, so we get probabilities, not only the
  mask. The 117 classes are reduced at once to one organ probability map (stored as uint8).
- `[dropped]` The TotalSegmentator command line (mask only); storing all 117 class probabilities (gigabytes per scan).
- `[decision]` Low-resolution 3 mm model (`fast`, task 297), fold 0, on CPU locally. Its mask is what reviewers correct.
- `[dropped]` Full resolution 1.5 mm (task 291) locally — too slow; left for the HPC.
- `[experiment]` Tracer bullet on MSD Task09 Spleen (41 CT scans).
- `[result]` Bug found and fixed: the first run gave Dice 0.688 because of a wrong axis order; after the fix 0.959.
  Checked against the official TotalSegmentator with the same model: Dice between the two masks 0.9625.
- `[result]` MSD Spleen, 41 scans: Dice median 0.960 (min 0.866, SD 0.018). Only one real failure: spleen_44 (0.866),
  a scan without contrast. Spearman(Dice, spleen volume) = +0.61: small spleens get lower Dice.
- `[decision]` Add predicted organ volume as a baseline, since a score could look good just by tracking size.
- `[result]` G1 on spleen (41): no score beats the volume baseline (all confidence intervals include 0). Not a G1
  result — there is essentially one failure to find.
- `[decision]` Spleen is too easy; evaluate on data with natural variation (disease, many hospitals) and, as a
  supplement, controlled perturbations (noise, contrast, resolution), reported separately.
- `[result]` Perturbations on 3 spleen scans: low resolution 8 mm clearly lowers Dice (0.935 / 0.938 / 0.904),
  noise slightly, contrast 0.6 not at all.
- `[decision]` Uncertainty scores: voxel entropy (several summaries), test-time augmentation (TTA) and the
  disagreement between TotalSegmentator's 3 mm and 6 mm models.
- `[dropped]` Fold disagreement — only fold 0 of the weights is released. Mirroring as TTA — the model was trained
  without mirroring; we use small shifts, intensity changes and noise instead.
- `[supervisor]` Only publicly available data. The Rigshospitalet research database is ruled out.
- `[decision]` Switch to KiTS23 (kidneys with tumors, CT from many referring hospitals). Pilot: 20 random cases, seed 42.
- `[dropped]` BraTS (MR), ImageCAS (vessels), ACDC (cardiac MR) — no usable TotalSegmentator class or errors not
  visible; TotalSegmentator dataset — it is the model's training data; MSD Pancreas — errors hard to see even for
  clinicians; MSD Liver (28.9 GB) and AMOS (24.2 GB) — too big for the disk; the first 20 KiTS cases instead of a
  random 20.
- `[decision]` Target = kidney + tumor + cyst (KiTS labels 1–3) vs. TotalSegmentator's kidney and kidney-cyst classes.
- `[result]` KiTS pilot: TotalSegmentator labels a median of 81 % of tumor voxels as kidney.
- `[dropped]` Kidney + cyst with tumor as background — punishes the model for a definition difference (median Dice
  0.904 → 0.855). Ignoring tumor voxels — hides the regions with the big errors.
- `[result]` KiTS pilot (20): the worst scans are real model errors, checked visually: case_00582 (Dice 0.46, large
  tumor missed), case_00465 (0.47, large cystic mass missed), case_00040 (0.66, kidney in the pelvis not found at all).
- `[result]` case_00040 is a *confident* error: the model gives probability 0, so neither entropy nor 3 mm/6 mm
  disagreement can catch it. Limitation for the report.
- `[idea]` A stopping threshold on the uncertainty score (e.g. calibrated to Dice < 0.8). Discussed, not adopted.

## 2026-09-24: G1 locked and tested

- `[decision]` kits100: 100 random KiTS cases (seed 42). The 20 pilot cases are the development set, the other 80 the
  test set. Both lists are written into `configs/kits100.yaml`.
- `[dropped]` Staying with 20 cases (only 4 bad cases, very wide intervals); evaluating on all 100 including the pilot
  (choices made on the pilot would inflate the result).
- `[experiment]` Overnight run on the Intel Mac (00:50–04:58): 3 mm and 6 mm on 100 scans. TTA skipped on KiTS
  (15–20 h estimated; left for the HPC).
- `[decision]` All G1 choices locked on the development set at 01:43, before the test set was opened (04:59):
  - Primary score `model_diff_mean_region` = mean |p₃ₘₘ − p₆ₘₘ| in the kidney + 5 mm (most negative Spearman ρ on dev, −0.683).
  - Second locked score `combo_mean_missing` = primary score combined with a ground-truth-free plausibility check
    (is a kidney missing on one side?), motivated by the pelvic kidney.
  - "Bad segmentation" = worst 10 % and, separately, Dice < 0.83 (middle of the gap on dev between 0.802 and 0.855).
  - "Beats volume" = lower end of the 95 % CI of the AUC difference above 0.
- `[dropped]` Left/right volume asymmetry for the plausibility check — noisy, healthy scans reach about 0.5.
- `[decision]` Tied scores use the expected curve over random order within ties (changed 01:35, before the lock).
  It changes no primary test number.
- `[result]` **Final G1 result, test set (80 scans)** (`results/kits100/g1_metrics_clean_test.csv`):
  - Dice of the 3 mm model: median 0.910, min 0.003, max 0.950. 8 bad (worst 10 %), 11 with Dice < 0.83.
  - Primary score: Spearman ρ −0.63 [−0.76; −0.47]. Review-AUC 0.855 vs. volume 0.488 (+0.37 [0.09; 0.65]);
    with Dice < 0.83: 0.831 vs. 0.390 (+0.44 [0.23; 0.66]); quality-AUC 0.954 vs. 0.939 (+0.015 [0.007; 0.025]).
    Beats the volume baseline on all three.
  - Oracle 0.950 / 0.931 / 0.959; random 0.506 / 0.505 / 0.935. About 79 % of the possible gain over random.
  - Plausibility combination: slightly weaker than the primary score alone; adds nothing on test.
- `[decision]` Keep the locked primary score.
- `[result]` Exploratory: entropy (`entropy_mean_region`) did better on test: ρ −0.80, review-AUC 0.894.
- `[dropped]` Switching to entropy after seeing the test result — that would be choosing the method on test data.
  Entropy is reported as a secondary finding.
- `[decision]` G1 is a preliminary "go"; the fallback is not needed (group to confirm).
- `[decision]` Heatmap for reviewers = voxel entropy, chosen on dev by how well it points at wrong voxels.
- `[result]` Voxel-AUC dev / test: entropy 0.875 / 0.864; |p₃ₘₘ − p₆ₘₘ| 0.724 / 0.718; distance to the mask edge
  (reference) 0.849 / 0.841. Entropy beat the edge reference in 76 of 80 test scans.
  (`results/kits100/heatmap_eval_*`)
- `[result]` Known risk: entropy is highest exactly on the mask edge, so the heatmap mostly highlights the outline.
  The effect in G2 may be small.
- `[decision]` Own browser interface built on NiiVue plus a small Python server (logging, saving, conditions).
- `[dropped]` 3D Slicer, ITK-SNAP, MONAI Label — less control over the heatmap condition and timing, many tools that
  confuse non-clinicians.
- `[decision]` The server enforces the conditions: no heatmap in the "without" condition, no ground truth for study scans.
- `[decision]` Study scans: Dice 0.70–0.90, error 50–400 ml, both kidneys found. Blocks A: case_00470/00259/00460,
  B: case_00554/00438/00426; practice case_00184. 5-minute cap per scan.
- `[experiment]` First self-test of the interface by Bjørn. Findings: the heatmap covered the mask, drawing gave no
  visible feedback.
- `[decision]` Fixes: English UI, mask always above the heatmap, see-through fill + outline, blue heatmap, round
  visible brush, full trackpad control, slice slider with uncertain slices marked, guide + practice scan with the
  answer afterwards, demo queue without time cap. Chrome on a MacBook trackpad only.
- `[dropped]` External mouse (everyone uses trackpads); Firefox (drawing does not work); warm heatmap colors
  (hard to tell from the red mask); showing ground truth during study scans.
- `[decision]` Test runs use T-ids (T01 …), never analyzed; a cleanup script deletes only T-id data.

## 2026-09-25: study design details, report figures, checks

- `[decision]` American English everywhere (code, docs, UI, title).
- `[decision]` Raw NASA-TLX after each condition block, so workload with and without heatmap can be compared per person.
- `[dropped]` NASA-TLX once after the session — no paired comparison possible.
- `[result]` Power simulation (exact Wilcoxon, 10,000 runs): for 80 % power, d_z 0.5 → 36 participants, 0.8 → 16,
  1.0 → 12. (`results/study_kits/power_*.csv`; assumed effect sizes, not results.)
- `[decision]` Recruit at least 16 participants (multiple of 4). Group members only as pilots.
- `[decision]` Study materials in `docs/study/`: session guide, consent form, pilot plan.
- `[result]` Report figures and tables for G1 (`results/kits100/report/`).
- `[result]` Reproducibility check in a fresh clone: all G1 result files byte-identical, all heatmaps voxel-identical.
- `[admin]` HPC job scripts written (`jobs/`), never submitted to the cluster.

## 2026-09-30: heatmap display modes, analysis plan, G3 plan

- `[experiment]` Heatmap display modes for the pilot: `full` (default), `top` (10 % most uncertain voxels),
  `contour` (line around them).
- `[result]` On dev: `full` covers 41.7 % of the region and catches 93.4 % of error voxels; `top 10 %` catches 43.5 %
  (edge reference 40.6 %); 98.6 % of the `top` voxels lie within 2 mm of the mask edge.
- `[dropped]` Smoothing the entropy into "regions" — caught fewer error voxels (34 % at 4 mm vs. 41 % for the edge).
  A 1-voxel contour — almost invisible.
- `[decision]` The pilot decides the display mode.
- `[decision]` Analysis plan (`docs/study/analysis_plan.md`, to be locked after the pilot): H1 (gain per minute
  higher with heatmap) primary; H2 (lower NASA-TLX) only if H1 holds. Two-sided Wilcoxon signed-rank, α = 0.05,
  exact p-values, rank-biserial r with bootstrap CI. Complete sessions only, no outlier removal.
- `[dropped]` scipy's Wilcoxon (normal approximation with ties); scipy's permutation method (too slow).
- `[decision]` G3: plan and a feasibility smoke test only (`docs/g3_plan.md`). Ground truth plays the reviewer on the
  top 10/20/40 of the queue, on KiTS cases outside kits100. Compare: original model / queue + correction /
  random + correction / queue without correction. Evaluate on the locked 80 test scans.
- `[result]` Smoke test (`results/g3_smoke/`): fine-tuning can start on a Mac. Fine-tuning must keep *all* pretrained
  weights: loss on one batch with random weights 5.38, nnU-Net's default start (last layer reset) 7.86, all weights
  −0.77. Time: about 16 h for 2,500 steps on the Intel Mac vs. about 20 min on an A100 GPU. Real training needs the HPC.
- `[dropped]` Building G3 fully now — no real correction data, no GPU, G2 is the core result.
- `[admin]` Status e-mail to Kristine sent.

## 2026-10-01 – 2026-10-02: report draft, new laptop

- `[decision]` The G1 method section is drafted in LaTeX (ACM two-column); the group edits.
- `[admin]` Development moved to a MacBook Air (Apple Silicon, 16 GB).
- `[decision]` The locked G1 results must only be reproduced from the saved predictions, never recomputed with new
  inference (small numeric differences would break the locked result).

## 2026-10-06: Kristine's reply, exploratory 6 mm analysis

- `[supervisor]` Kristine (e-mail): we seem to be on the right track. She did not expect the 3 mm and 6 mm models to
  differ enough to give a good estimate and wants to discuss what the disagreement tells us and why they perform so
  differently. Her question for us: are the scans with the biggest errors necessarily the ones where human review
  helps future model training most? Answering it needs a model we train, or can continue training.
- `[experiment]` **Exploratory** (from saved predictions, not yet in the repo): how good is the 6 mm model on its own?
- `[result]` **Exploratory**, test set (80): Dice median 3 mm 0.910 vs. 6 mm 0.894; mean 0.870 vs. 0.848;
  Dice < 0.83 in 11 vs. 16 scans; 3 mm better in 68 of 80. Development set shows the same pattern.
- `[result]` **Exploratory**: of the top 10 in the locked queue, 6 are real finds (3 mm mask is bad:
  case_00192, 00516, 00481, 00107, 00211, 00292) and 4 are false alarms where the 3 mm mask is good (0.88–0.92) but the
  6 mm model fails (case_00280, 00079, 00203, 00526). So part of the queue's noise comes from the "second opinion"
  model being wrong itself, which may explain why plain entropy did a little better on test.
- `[result]` **Exploratory**: in bad scans, about 85 % of the error voxels are missed tumor; only 7 % of the 3 mm
  error voxels lie in the region where the two models disagree.

## 2026-10-07: meeting with Kristine, decision log

- `[supervisor]` Meeting with Kristine. Agreed next steps:
  1. Measure how good the 6 mm model is on its own (done exploratorily on 2026-10-06; to be added to the repo).
  2. Find where the 3 mm and 6 mm models differ: is it only the coarser grid (a thin band along the edge), or real
     differences, e.g. around tumors?
  3. Measure how much overall quality improves when the most uncertain parts are corrected to ground truth.
     At scan level this is our quality curve (quality-AUC 0.954 vs. volume 0.939, oracle 0.959); inside a scan
     (correcting the most uncertain voxels) it has not been measured.
  4. The most uncertain case or region is not necessarily where a correction helps most: it may be an outlier
     unique to one patient that never occurs again. Relevant for which corrections are worth using for training (G3).
- `[admin]` Python 3.14 considered for the new laptop and dropped (torch 2.2.2 needs ≤ 3.12; locked results must be
  reproducible). `.venv` set up with Python 3.12.

## 2026-10-14: work from 2026-09-30 recovered

- `[admin]` The 2026-09-30 work (heatmap display modes, analysis plan, G3 plan and smoke test) existed only on the old
  Intel Mac. Copied to the new laptop together with the TotalSegmentator weights; 86 tests passed; pushed as `812e988`.

## 2026-10-19: project log and overview

- `[decision]` Keep this log in the repository so the whole group can see what was tried and why. Every result,
  experiment, idea and decision is logged with a date, also when it is dropped.
- `[decision]` Add [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) as the starting point for anyone who opens the project.
- `[decision]` Add [CONTRIBUTING.md](CONTRIBUTING.md) with shared working rules: own branch + pull request, tests before
  push, locked kits100 results, one config per experiment, models compared only within one machine, and what to log
  for long runs (config, commit, machine, training log, per-scan predictions and Dice) so questions can be answered
  without training again.
- `[decision]` Runs on different machines are allowed; the machine is recorded for every run and the possible
  differences are discussed in the report. Global seed 42 for everything random (already used in all configs).
- `[decision]` G3 runs in parallel with the user study instead of after it (Kristine's training question), on
  Frederik's PC with an NVIDIA RTX 4090 (24 GB) instead of the DTU HPC. Frederik owns G3. First step: run the smoke
  test on the GPU and measure the time per training step; then build the pipeline with the 6 mm model.
- `[dropped]` Waiting for HPC access — nobody has it set up, and a local GPU is available now.
- `[idea]` Add the 6 mm-alone analysis from 2026-10-06 to the repository as a script and result file, so the numbers
  can be reproduced (from saved predictions only, no new inference).


## 2026-10-19: follow-up on the 2026-10-07 meeting (exploratory)

All three analyses below are **exploratory**: they were asked after the G1 choices were locked, so they cannot change
the locked G1 result. They use only the saved kits100 predictions (no new inference), report the dev (20) and test
(80) sets separately, and leave the locked G1 files unchanged (checked with checksums before and after).
Machine: MacBook Air (Mac17,3, Apple M5, 16 GB), macOS 27.0.1, Python 3.12, torch 2.2.2, CPU only
(`results/kits100/model_comparison_machine.json`, `voxel_correction_machine.json`). Settings: `exploratory:` in
`configs/kits100.yaml`; seed 42 (random voxel order averaged over seeds 42–46).

- `[decision]` The settings go under a new `exploratory:` key in `configs/kits100.yaml` and the results in
  `results/kits100/`, not in a separate config: the analyses only read kits100's saved predictions, and a copy of
  the config could drift from the locked one.
- `[experiment]` 6 mm model alone: Dice of the 3 mm (`mask`) and 6 mm (`m2_mask`) masks against ground truth
  (kidney + tumor + cyst, same Dice function as `dice.csv`) for all 100 scans (`scripts/compare_models.py`).
  The 3 mm Dice is identical to `dice.csv` for all 100 scans.
- `[result]` **Exploratory**, test (80): median Dice 3 mm 0.910 vs. 6 mm 0.894; mean 0.870 vs. 0.848; Dice < 0.83 in
  11 vs. 16 scans; 6 mm better in 12 of 80 (3 mm in 68); Spearman between the two models' Dice 0.89. Dev (20):
  median 0.904 vs. 0.895, mean 0.848 vs. 0.830, < 0.83 in 4 vs. 7, 6 mm better in 5 of 20, Spearman 0.81.
  `results/kits100/model_dice_3mm_vs_6mm.csv`, `model_dice_3mm_vs_6mm_summary.csv`.
- `[result]` **Exploratory**, locked queue (`model_diff_mean_region`), test: top 10 = 6 real finds (3 mm Dice < 0.83)
  and 4 false alarms (3 mm fine, 6 mm < 0.83: case_00280, 00079, 00203, 00526); top 20 = 9 real finds, 4 false alarms,
  7 where both are fine. Dev: top 10 = 4 real finds, 3 false alarms. `results/kits100/queue_top_3mm_vs_6mm.csv`.
  These numbers match the exploratory calculation of 2026-10-06 exactly (medians, means, counts below 0.83,
  "3 mm better in 68 of 80", and the same 6 + 4 scans in the top 10), which is now reproducible from the repository.
- `[experiment]` Where the 3 mm and 6 mm masks disagree: every disagreeing voxel by ground-truth label, distance to the
  3 mm mask's edge (≤ 6 mm ≈ one 6 mm voxel = grid effect; farther = real difference) and which model is right.
  Groups: bad (3 mm Dice < 0.83), false alarm (3 mm fine, 6 mm < 0.83), good (both fine).
- `[result]` **Exploratory**: **about 89 % of the disagreeing voxels lie within 6 mm of the 3 mm edge (grid effect;
  median scan 99 %); the other ~11 % are real differences, and on test 79 % of those are tumor.** Pooled over
  voxels: dev 89 % / test 89 % near the edge. The real differences concentrate in the scans that matter: test bad
  scans 32 % far from the edge (87 % of it tumor), false alarms 26 % (79 % tumor), good scans 3 %. In false alarms
  the 3 mm model is right in 99 % of the far voxels (the 6 mm model leaves out tumor the 3 mm model includes); in
  bad scans only in 49 % (pooled; median scan 22 %), i.e. there the 6 mm model often includes tumor the 3 mm model
  missed. On dev the far part is 45 % tumor and 38 % kidney (one scan, case_00135, dominates). Near the edge the
  3 mm model is right in 61–67 % of the voxels. `results/kits100/model_disagreement_{counts,per_case,summary}.csv`,
  `figures/model_disagreement_where.png`.
- `[experiment]` Simulated correction inside a scan: set the k % most uncertain voxels of the G1 region (predicted
  kidney + 5 mm) to ground truth, k = 1, 2, 5, 10, 20, 50, and measure the Dice gain. Orders: entropy (locked
  heatmap), |p_3mm − p_6mm|, distance to the edge (reference), random (mean of seeds 42–46), oracle (wrong voxels
  first). Ties at the cut-off are shared in proportion, as in the heatmap evaluation (`scripts/simulate_voxel_correction.py`).
- `[result]` **Exploratory**, test, mean Dice gain at k = 10 %: entropy +0.034, edge distance +0.032,
  |p_3mm − p_6mm| +0.017, random +0.008, oracle +0.067. Area under the gain curve for k = 0–10 % (mean gain over that
  range): entropy 0.018 (51 % of the oracle), edge 0.016 (46 %), |Δp| 0.009 (25 %), random 0.004 (12 %); for 0–50 %:
  0.051 / 0.048 / 0.034 / 0.021, oracle 0.069. Entropy beats the edge reference in 77 of 80 test scans (19 of 20 dev)
  on the 0–10 % area, but only by a little. Dev shows the same order and nearly the same numbers.
  `results/kits100/voxel_correction_{summary,auc_summary,auc,per_case}.csv`, `figures/voxel_correction_gain.png`.
- `[result]` **Exploratory**: errors outside the region (e.g. a whole missed kidney) can never be fixed this way. Per
  scan, the share of error voxels outside the region is median 13 % on test (17 % dev), mean 21 % (28 %); pooled over
  all voxels 48 % (37 %), because a few scans with large misses dominate. Share of the Dice gap that cannot be closed
  inside the region: median 12 % (16 %), mean 20 % (26 %). Best reachable mean Dice when the whole region is
  corrected: 0.949 on test (0.927 dev). `results/kits100/voxel_correction_cases.csv`.
- `[decision]` "Oracle" = all wrong voxels first, as asked. It fixes the most wrong voxels, but is not a strict upper
  bound on Dice (fixing a missed voxel and a false voxel change Dice by slightly different amounts).
- `[idea]` The model-disagreement score mixes the grid effect (most of the disagreement) with real tumor
  differences. A score built only from disagreement farther than 6 mm from the edge might separate the two; this
  would be a new, post-lock question and has not been tried.
- `[idea]` The |p_3mm − p_6mm| heatmap points at fixable voxels worse than plain distance to the edge, which supports
  the locked choice of entropy for the interface; entropy's advantage over the edge reference is small, which matches
  the known risk that it mostly lights up the edge.

## 2026-10-20: scores from the real 3 mm vs. 6 mm differences (exploratory)

**Exploratory**, a new question asked after the G1 lock. Saved kits100 predictions only (no new inference); the
locked files are not changed. For this question kits100 is **development data**: dev (20) and test (80) are reported
separately, and a score chosen here must later be tested once on the G3 pool before it can be claimed.

- `[experiment]` Background (2026-10-19 entries): ~89 % of the 3 mm vs. 6 mm disagreement is the grid effect at the
  edge; the real differences (> 6 mm from the 3 mm edge) are mostly tumor. In bad scans the 6 mm model often includes
  tumor the 3 mm model missed; in false alarms it leaves out tumor the 3 mm model included. Hypothesis: counting only
  far disagreement where "6 mm says organ, 3 mm says not organ" ranks better and gives fewer false alarms.
- `[decision]` Written down before anything was computed (config `exploratory.disagreement_scores`). Candidates, all
  GT-free, each in ml and divided by the 3 mm mask volume (8 scores): (a) `far_disagree`: masks disagree and > 6 mm
  from the 3 mm edge, both directions; (b) `far_6mm_adds`: as (a), only 6 mm = organ and 3 mm = not organ;
  (c) `far_6mm_drops`: as (a), only 6 mm = not organ and 3 mm = organ (control, expected poor); (d) `6mm_adds_all`:
  6 mm = organ and 3 mm = not organ, no distance filter. Selection: highest review AUC (bad = Dice < 0.83) on dev;
  ties broken by dev quality AUC, then the listed order. Everything else (worst-10 % review AUC, quality AUC,
  Spearman rho, paired bootstrap differences to `model_diff_mean_region` and `entropy_mean_region`, test results,
  false alarms in the top 10 / 20) is secondary. Dev has only 4 bad scans, so the choice is noisy.
- `[experiment]` `scripts/explore_disagreement_scores.py` (307 s; MacBook Air Mac17,3, Apple M5, 16 GB, macOS 27.0.1,
  Python 3.12, torch 2.2.2, CPU; seed 42; `results/kits100/exploratory_disagreement_machine.json`). Evaluated with the
  G1 `evaluate_methods` (2000 bootstrap resamples, 1000 random orders) plus a new paired bootstrap of the difference
  to the locked measure and to entropy. Checks passed: the new GT-free counts equal those rebuilt from
  `model_disagreement_counts.csv` for all 100 scans; 3 mm volume and Dice equal the locked files; the metric rows of
  the locked measure, entropy, volume, random and oracle equal `g1_metrics_clean_{dev,test}.csv` exactly. The 52
  existing files in `results/kits100/` are unchanged (checksums before and after).
- `[result]` **Exploratory**, dev (selection; review AUC, Dice < 0.83, 4 bad): `far_6mm_drops_ml` 0.788,
  `far_6mm_drops_per_volume` 0.775, `far_disagree_per_volume` 0.763, `far_disagree_ml` 0.750, `far_6mm_adds_ml`
  0.706, `far_6mm_adds_per_volume` 0.694, `6mm_adds_all_per_volume` 0.675, `6mm_adds_all_ml` 0.663; locked measure
  0.763, entropy 0.688. **The pre-registered rule chooses `far_6mm_drops_ml`, the control expected to be poor.** All
  dev CIs overlap widely (e.g. chosen vs. locked +0.025 [−0.050, 0.133]). `results/kits100/exploratory_disagreement_choice.csv`.
- `[result]` **Exploratory**, test (80; review AUC Dice < 0.83 / worst 10 %): `far_disagree_per_volume` 0.887 / 0.895,
  `far_disagree_ml` 0.872 / 0.866, `far_6mm_adds_ml` 0.848 / 0.816, `far_6mm_adds_per_volume` 0.847 / 0.827,
  `6mm_adds_all_per_volume` 0.840 / 0.814, `6mm_adds_all_ml` 0.768 / 0.702, `far_6mm_drops_ml` 0.747 / 0.716,
  `far_6mm_drops_per_volume` 0.745 / 0.713; locked measure 0.831 / 0.855, entropy 0.895 / 0.894, volume 0.390 / 0.487,
  random 0.505 / 0.506, oracle 0.931 / 0.950. Spearman rho: `far_disagree_per_volume` −0.645, locked −0.633,
  `far_6mm_adds_ml` −0.573, chosen `far_6mm_drops_ml` −0.401, entropy −0.795.
  `results/kits100/exploratory_disagreement_metrics.csv`, `figures/exploratory_review_curves_test.png`.
- `[result]` **Exploratory**, paired bootstrap on test (difference, 95 % CI): the chosen `far_6mm_drops_ml` is worse
  than the locked measure (review AUC Dice < 0.83 −0.084 [−0.225, 0.023]; worst 10 % −0.139 [−0.339, −0.007]; rho
  +0.232 [0.061, 0.400]) and than entropy (review AUC −0.148 [−0.292, −0.041]). `far_disagree_per_volume` beats the
  locked measure (review AUC +0.056 [0.008, 0.131] and +0.041 [0.005, 0.088]; quality AUC +0.0014 [−0.0002, 0.0034])
  and ties with entropy on review AUC (−0.008 [−0.044, 0.028]) but has a weaker rho (+0.150 [0.023, 0.291]).
  `far_6mm_adds_ml` vs. locked: +0.017 [−0.159, 0.158]. `results/kits100/exploratory_disagreement_paired.csv`.
- `[result]` **Exploratory**, false alarms (3 mm fine, 6 mm < 0.83) and real finds (3 mm < 0.83) in the queue's top,
  test: top 10 locked 4 false alarms / 6 real finds, entropy 1 / 8, `far_6mm_adds_ml` 0 / 8, `far_6mm_adds_per_volume`
  0 / 9, `6mm_adds_all` 0 / 7 (ml) and 0 / 9 (per volume), `far_disagree` 3 / 7 and 2 / 8, `far_6mm_drops` 3 / 5 and
  4 / 5. Top 20: locked 4 / 9, entropy 3 / 10, `far_6mm_adds` 2 / 9, `6mm_adds_all` 0 / 8 and 1 / 9, `far_disagree`
  4 / 10, `far_6mm_drops` 4 / 8 and 4 / 7. The 4 false alarms of the locked top 10 move to ranks 42, 19, 13 and 66.5
  under `far_6mm_adds_ml` (case_00280, 00079, 00203, 00526), but the real find case_00192 (locked rank 2) drops to 66.5,
  because the 6 mm model adds nothing far from the edge there. Dev top 10: locked 3 / 4, `far_6mm_adds` 1 / 3,
  `far_6mm_drops` 3 / 4 (dev top 20 = all 20 scans). `results/kits100/exploratory_queue_{counts,ranks}.csv`.
- `[result]` **Exploratory**, summary: the direction filter does what the hypothesis said about false alarms on
  test (none in the top 10), but it does not rank better overall, and on dev the control direction ranked best.
  Removing the grid band alone (`far_disagree_per_volume`) gave the best test result of the new scores, about as
  good as entropy on review AUC. These are test-set observations on a question asked after the lock, so they are
  not a result yet.
- `[idea]` Test the chosen score once on the G3 pool (scans not in kits100). Under the pre-registered rule that is
  `far_6mm_drops_ml`. Choosing a different score (e.g. `far_disagree_per_volume` or `far_6mm_adds_*`) would be based
  on the kits100 test results and must be logged with the date and reason before the G3 pool is opened.


## 2026-10-20: task documents, robustness task

- `[decision]` Course weeks skip the autumn break: week 7 is 2026-10-19 – 23, the pilot is in week 8 (by 2026-10-28),
  the user study in weeks 9–10 (2026-11-02 – 11-13).
- `[decision]` Larger tasks get a task document in `docs/tasks/` with steps, notes and status, so the group can follow
  and work can continue across sessions.
- `[decision]` Rasmus owns the robustness task ([docs/tasks/g1_robustness.md](docs/tasks/g1_robustness.md)): does the
  G1 ranking still work when KiTS scans are degraded on purpose (noise, lower resolution, contrast)? Planned on
  2026-09-23, so far only tried on 3 spleen scans.
- `[admin]` Trello board created by Rasmus (date not recorded).

## 2026-10-20: Otto starts the robustness task

- `[decision]` Otto takes ownership of `docs/tasks/g1_robustness.md` on branch `otto/robustness`, replacing the
  original Rasmus assignment, following Otto's explicit instruction. Updated the task and `PROJECT_OVERVIEW.md`.
- `[admin]` Step 1 started: read `PROJECT_OVERVIEW.md`, `CONTRIBUTING.md`, and `docs/tasks/g1_robustness.md`;
  `git pull --ff-only` reported "Already up to date" at `eb1cef2`, then created `otto/robustness`.
  No `.venv/`, `data/`, or `models/` existed at the initial check. No inference or evaluation was run.
- `[admin]` Otto subsequently reported running `uv sync`. Verified `.venv/`: Python 3.12.15,
  torch 2.2.2+cu121 (CUDA build 12.1; CUDA unavailable to PyTorch in the current environment),
  TotalSegmentator 2.18.0, pytest 9.1.1; Linux x86_64, kernel 7.2.10-1-cachyos, glibc 2.44.
- `[result]` Step 1 installation check: `UV_OFFLINE=1 UV_NO_SYNC=1 UV_CACHE_DIR=/tmp/otto-robustness-uv-cache
  uv run pytest -ra` completed with **72 passed, 36 skipped, 0 failed in 3.11 s** (108 collected).
  No downloads or dependency changes. Skips: 30 require a prepared study (`tests/test_study.py`,
  `tests/test_study_analysis.py`, `tests/test_ui_server.py`), 6 require Google Chrome
  (`tests/test_ui_browser.py`). Recorded in `docs/tasks/g1_robustness.md`, step 1.
  At that point, KiTS data and model downloads awaited Otto's approval (completed below).
- `[admin]` Otto approved both downloads. Ran `scripts/download_data.py` and `scripts/download_model.py` with
  `configs/kits100.yaml` through `uv run python -u` in the installed environment (`UV_OFFLINE=1 UV_NO_SYNC=1`,
  uv cache under `/tmp/`). Both exited 0. Sandbox DNS failed for Hugging Face/GitHub; the approved downloads
  succeeded with network access outside the sandbox.
- `[result]` Robustness step 1 complete: **100 images + 100 ground-truth masks** in `data/raw/kits23/`
  (20 dev / 80 test, seed 42). Images 9,904,809,672 bytes; labels 33,410,151 bytes. All pairs have matching
  shapes/affines; all 200 gzip files passed full-stream CRC and payload-length checks; no partial files remain.
  Model tasks 297 (3 mm) and 298 (6 mm) are in `models/totalsegmentator/nnunet/results/`, each with fold `[0]`,
  plans, dataset metadata, and final checkpoint; model directory total 331,490,973 bytes.
  Setup verification took 85.78 s on AMD Ryzen 5 7500F, Linux x86_64, Python 3.12.15, torch 2.2.2+cu121,
  CUDA build 12.1, CUDA unavailable to PyTorch. `results/robustness_setup/download_verification.json` records
  per-file paths, byte counts, SHA-256 hashes, config hash, source commit, machine, and model details.
  Data and weights are excluded from git. No inference/evaluation or changes to locked G1 files.
- `[admin]` Updated `docs/tasks/g1_robustness.md` (step 1 checked and "Where we are") and `PROJECT_OVERVIEW.md`.
  Next: explain step 2, check compute availability (`nvidia-smi` also cannot communicate with the driver in
  this environment), and prepare a separate timing config for 2 dev scans and 1 perturbation. Steps 2–7
  have not started; ask Otto before any run expected to exceed 30 minutes.
- `[admin]` Committed setup on `otto/robustness` as `b2269e9` (`Complete Otto robustness setup`). Git initially
  lacked an author identity; set repository-local identity to Otto's identity from existing commits, with
  the email verified against his authenticated GitHub profile. HTTPS push then failed because command-line
  Git has no credentials; publishing via the connected GitHub integration failed with HTTP 403
  ("Resource not accessible by integration"). No remote branch or PR was created. A follow-up local commit
  records this blocker. Next action: configure GitHub authentication, run `git push -u origin otto/robustness`,
  and open a PR into `main` for group review before proceeding to step 2.

## 2026-10-20: robustness setup push confirmed

- `[admin]` Otto reported pushing `otto/robustness`. Verified via `git ls-remote --heads origin otto/robustness`:
  remote HEAD is `f388b74b52e4aeb7a58b5405e72ad334df2798d7`, matching local HEAD and including setup commit
  `b2269e9`. The earlier push blocker is resolved. Updated `docs/tasks/g1_robustness.md` and `PROJECT_OVERVIEW.md`.
- `[admin]` `git pull --ff-only` reported "Already up to date"; offline `uv sync --locked` checked 133 packages.
  Before publishing the status update, `UV_OFFLINE=1 UV_NO_SYNC=1 UV_CACHE_DIR=/tmp/otto-robustness-uv-cache
  uv run pytest -ra` completed with **72 passed, 36 skipped, 0 failed in 1.97 s**. Skip reasons are unchanged:
  30 need a prepared study, 6 need Chrome (test file paths listed in the step 1 notes above).
- `[admin]` No open PR was found for the branch. Attempting to create a draft PR into `main` via the connected
  GitHub integration returned HTTP 403 ("Resource not accessible by integration"); no PR was created.
  Open a PR through GitHub for group review. Step 2 has not started; next explain the timing run and check
  compute availability. No inference/evaluation or changes to locked G1 files.
- `[admin]` The follow-up status-note commit could not be pushed by the assistant: noninteractive HTTPS Git
  still reports "could not read Username". Otto's confirmed setup push remains on GitHub; only this subsequent
  documentation update needs `git push origin otto/robustness` from his authenticated terminal.

## 2026-10-20: G3 phase 1 on Frederik's PC — Windows environment, nothing trained yet

Task document: [docs/tasks/g3_finetuning.md](docs/tasks/g3_finetuning.md) (Frederik), branch `frederik/g3`.

- `[admin]` Machine check (`results/g3_smoke_gpu/machine_windows.txt`): NVIDIA GeForce RTX 4090, 24,564 MiB, compute
  capability 8.9 (Ada, not Blackwell, so torch 2.2.2 with CUDA 12.1 should support it), driver 617.14; Intel Core
  i9-14900K, 24 cores / 32 threads; 34.1 GB RAM (31.7 GiB); Windows 11 Home 10.0.26200; free disk C: 1,035 GB
  (D: 2,048 GB, E: and F: 4,000 GB each, empty).
- `[dropped]` Running G3 inside WSL2 (Linux inside Windows), planned first because `uv.lock` has no Windows packages
  (`uv sync --dry-run` fails on Windows; checked 2026-10-06). WSL2 was not installed (it needs administrator rights
  and a restart); a setup script and a `.wslconfig` for it were written and deleted again; nothing was installed.
  Reason: Frederik prefers to stay on Windows.
- `[decision]` G3 runs natively on Windows, in a separate environment `.venv` built by `frederik/windows_setup.ps1`:
  every package version of `uv.lock` is a constraint; torch 2.2.2 and torchvision 0.17.2 come as CUDA 12.1 builds from
  PyTorch's own server (`--torch-backend cu121`; the Windows torch on PyPI has no CUDA); `psutil` is added (Windows
  only, to measure memory). `uv.lock` and `pyproject.toml` are not changed. Packages that only Windows needs are not
  in `uv.lock` and get their newest compatible version (`results/g3_smoke_gpu/windows_env.txt`). `uv sync` and
  `uv run` do not work on Windows, so scripts run with `.venv\Scripts\python.exe`.
- `[decision]` Tools that only Frederik's Windows PC needs live in `frederik/` (setup script, README), at Frederik's
  request; the G3 code itself stays in `configs/`, `scripts/` and `src/segreview/`, where `docs/g3_plan.md` puts it.
  None of it changes how results are computed: the code is the same on every machine, only the machine differs
  (GPU instead of CPU, Windows torch with cuDNN 8.8.1), so G3 compares models only within this PC.
- `[admin]` Git for Windows 2.55.0 installed (winget; `C:\Program Files\Git`), so `machine.json` can record the git
  commit (before, `git` was only inside GitHub Desktop and not on PATH).
- `[decision]` GPU smoke test with its own configs: `configs/g3_smoke_gpu.yaml` (6 mm, batch 2 and 13) and
  `configs/g3_smoke_gpu_3mm.yaml` (3 mm, batch 2), results in `results/g3_smoke_gpu/` and `results/g3_smoke_gpu_3mm/`.
  Rerunning `configs/g3_smoke.yaml` would overwrite the Mac's results in `results/g3_smoke/`. Settings: device `cuda`
  forced (no silent fallback to the CPU); torch threads 1, as nnU-Net's own training start does on a GPU (nnU-Net's
  data loader limits each augmentation worker to 1 thread itself); augmentation with 0 workers (the time to prepare
  one batch) and with 16 of the 24 cores (whether the GPU waits for data, as in a real run; nnU-Net adds 8 validation
  workers); 30 training steps per run, the first 10 not counted (warm-up); 10 validation steps; cuDNN benchmark on, as
  in nnU-Net's training.
- `[decision]` `scripts/g3_smoke_test.py` extended; the Mac config runs as before and only gets new output files.
  New: peak RAM of the main process plus all worker processes (PSS on Linux, private memory on Windows;
  `src/segreview/memory.py`) and peak GPU memory (allocated and reserved) per run; validation steps; several worker
  settings per batch size; `summary.csv`; `machine.json` with CPU model, OS, memory, GPU, driver, torch/CUDA/cuDNN
  versions and git commit (`src/segreview/machine.py` now also reads Linux and Windows hardware and nvidia-smi); it
  runs on Windows (the Unix-only `resource` module is no longer imported). The kits100 overlap check uses the
  dataset's full case list and the scans in the locked `results/kits100/dice.csv` (read only), so the 100 kits100
  scans need not be downloaded; it stops if the case list does not reproduce kits100.
- `[admin]` `scripts/download_data.py --cases`: downloads only the given scans plus the full case list
  (`download_cases` and `selected_case_ids` in `src/segreview/data.py`; `list_cases` behaves as before).
- `[decision]` Every G3 run sets `nnUNet_compile=false`: nnU-Net turns `torch.compile` on by default on a Linux GPU
  (nnU-Net 2.8.1's `_do_i_compile`; off on Windows), and torch 2.2 does not support it on Python 3.12. Setting it
  explicitly keeps a run the same on Windows and on the HPC.
- `[result]` Windows environment (`results/g3_smoke_gpu/windows_env.txt`, `setup_check.txt`): 123 packages; none
  differs from the 132 versions pinned by `uv.lock`; torch 2.2.2+cu121 and torchvision 0.17.2+cu121; Windows-only:
  colorama 0.4.6, psutil 7.2.2, tzdata 2026.5. The Windows torch build brings cuDNN 8.8.1 (8801), while the Linux
  build in `uv.lock` uses `nvidia-cudnn-cu12` 8.9.2.26: one more reason why numbers from this PC and from Linux or the
  HPC can differ slightly.
- `[result]` GPU check (no training): torch sees the RTX 4090 (compute capability 8.9, 24.0 GiB, CUDA 12.1), and one
  float16 3D convolution runs on it (`results/g3_smoke_gpu/setup_check.txt`).
- `[result]` Tests in the Windows environment: 87 passed, 37 skipped (30 need a prepared user study; 6 browser tests
  do not find Chrome, because the test helper only looks where Chrome is on macOS/Linux; 1 Linux-only memory test).
  Includes the new tests `tests/test_data_selection.py`, `test_memory.py` and `test_machine.py`.
- `[admin]` Downloaded (not in git): TotalSegmentator weights for task 297 (3 mm) and 298 (6 mm), fold 0 each
  (`models/`, 0.33 GB); the 2 smoke-test scans case_00183 and case_00002 with the full KiTS case list
  (`data/raw/kits23/`, 0.20 GB).
- `[result]` The downloaded case list reproduces the 100 kits100 scans exactly (`selected_case_ids` of
  `configs/kits100.yaml` = the 100 scans in `results/kits100/dice.csv`), and the 2 smoke-test scans are not among them.
- `[admin]` Not run yet, on purpose (Frederik: set up, do not train yet): the GPU smoke test and therefore the
  estimates for one fine-tuning run, the whole plan and the disk space (phase 1, steps 4b–6).

## 2026-10-21: robustness step 2, GPU compatibility and timing

- `[admin]` Otto created PR [#1](https://github.com/Ottohesten/02830-medical-segmentation/pull/1).
  `366dcf1` is pushed; `git pull --ff-only` was up to date and offline `uv sync --locked` checked 133 packages.
- `[result]` GPU diagnosis corrected: the sandbox hides the device. On the host the RTX 5060 Ti works
  (16,311 MiB, NVIDIA driver 615.78.08), but torch 2.2.2+cu121 lacks `sm_120` kernels and a tensor operation fails
  with "no kernel image is available for execution on the device". Source:
  `results/kits_robustness_timing/gpu_compatibility.json`.
- `[decision]` Otto explicitly approved a separate GPU environment and downloads. Installed `.venv-gpu/`
  with torch 2.7.1+cu128 and torchvision 0.22.1+cu128; tensor and Conv3d checks pass. `uv pip check`: 136 compatible
  packages. Non-GPU versions are retained from the installed shared lock. Pins are in
  `requirements/robustness-gpu.{in,txt}`; use `uv pip sync --python .venv-gpu/bin/python --torch-backend cu128
  requirements/robustness-gpu.txt`. Shared `.venv/`, `pyproject.toml`, and `uv.lock` are unchanged.
  Official basis: [PyTorch 2.7 Blackwell support](https://pytorch.org/blog/pytorch-2-7/) and
  [versioned CUDA installation commands](https://pytorch.org/get-started/previous-versions/).
- `[decision]` For timing only, choose the first two sorted development IDs (`case_00040`, `case_00051`) and
  one perturbation, Gaussian noise SD 60 HU (`noise_60`). No Dice or scores were inspected to choose these.
  This is not the perturbation-strength decision for step 3. Config: `configs/kits_robustness_timing.yaml`,
  seed 42, CUDA, 6 CPU threads, no TTA, 30-minute cap, development only.
- `[experiment]` `PYTHONPATH=src nnUNet_compile=false .venv-gpu/bin/python -u scripts/benchmark_robustness.py
  --config configs/kits_robustness_timing.yaml`: both models on clean and noisy copies of both scans,
  **8 predictions in 68.90 s**. AMD Ryzen 5 7500F, RTX 5060 Ti, Linux 7.2.10-1-cachyos, Python 3.12.15,
  torch 2.7.1+cu128, CUDA 12.8. Metadata records source baseline `366dcf1`, uncommitted changes, and exact
  config/script SHA-256 hashes; code and config are committed with this run's evidence.
  `results/kits_robustness_timing/{machine.json,run_config.yaml,run_log.txt,model_load_times.csv}`.
- `[result]` Per-scan prediction times (includes preprocessing/resampling, excludes loading/perturbing/saving),
  `case_00040` / `case_00051`: 3 mm clean **23.75 / 3.45 s**, 3 mm noise **6.64 / 2.68 s**;
  6 mm clean **4.55 / 1.61 s**, 6 mm noise **4.33 / 1.70 s**. First prediction per model includes CUDA warm-up.
  Canonical shapes 512 × 512 × 207 / 512 × 512 × 68. Peak allocated GPU memory 2,503.01 MiB;
  cumulative process peak RSS 3,907.35 MiB. `results/kits_robustness_timing/{timings.csv,timing_summary.csv}`.
- `[result]` **Planning estimates**, not measured full runs: clean reference + 3 / 4 perturbations, both models,
  loading/perturbing/saving and one model load each: **20 scans 16.95 / 20.45 min; 80 scans 67.40 / 81.39 min**.
  Formula: model-load time + N × (mean paired clean time + P × mean paired noisy time). Based on only two scans
  and one perturbation, with first-use warm-up included; different scan sizes/perturbations and later analysis
  add uncertainty. `results/kits_robustness_timing/runtime_projections.csv`. No overnight fallback is indicated
  by this sample. Ask Otto before actual runs expected to exceed 30 minutes.
- `[result]` Verified all 8 timing rows, config/script hashes, and 16 saved prediction maps with matching grids
  in `data/predictions/kits_robustness_timing/` (not in Git). No test scans, ground truth, Dice, or uncertainty
  scores were read; locked G1 files are unchanged. Added 9 synthetic tests covering dev/test isolation,
  locked-folder guards, and estimates that require all 8 measurements. Both complete test suites passed:
  **81 passed, 36 skipped, 0 failed** (2.28 s shared; 2.53 s GPU). Skip reasons unchanged: 30 need a prepared study,
  6 need Chrome. `results/kits_robustness_timing/{tests_main.txt,tests_gpu.txt}`.
- `[admin]` Step 2 checked in `docs/tasks/g1_robustness.md`; overview and README updated. Next: step 3, choose
  strengths from Dice degradation on 20 dev scans before inspecting score performance. The benchmark handles
  perturbed predictions for both models; the shared `step_second_model` still handles clean scans only and
  needs support for variants before larger robustness runs. Steps 3–7 have not started. Publish this step on
  `otto/robustness` to update PR #1; if noninteractive Git still lacks credentials, Otto pushes from his terminal.

## 2026-10-21: robustness step 3 prepared, candidate-run approval pending

- `[admin]` Confirmed `6f1bc0a` pushed on `otto/robustness`; pull up to date, offline `uv sync --locked`
  checked 133 packages. Steps 1–2 complete; no step 3 inference or Dice analysis has started.
- `[decision]` Prepared a separate candidate config `configs/kits_robustness_dev.yaml`, name
  `kits_robustness_dev`, all 20 dev scans, seed 42, CUDA, 6 CPU threads. Candidates fixed before outcomes:
  noise SD 30/60/120 HU, lowres 6/8/12 mm, contrast removal 0.8/0.9 (20/10% retained around 40 HU).
  Clean reference plus 8 candidates = 180 predictions of the 3 mm model. No 6 mm inference, scores, or test use.
- `[decision]` Operational choice rule, recorded before candidate outcomes: at least 5 scans lose ≥ 0.02 Dice,
  at least 5 remain ≥ 0.83, at most 2 newly fall below 0.50 (only clean ≥ 0.50 count as new). Suggest the mildest
  eligible strength per type; explicitly report types without an eligible candidate. This defines useful
  degradation for this task; it does not change locked G1 metrics. Final strengths must be logged before scores.
- `[result]` Planning only: `scripts/select_robustness_strengths.py --config configs/kits_robustness_dev.yaml
  --plan` wrote `results/kits_robustness_dev/{run_plan.json,planned_cases.csv,run_config.yaml}`.
  All 20 dev headers read; no labels read. From step 2's noisy 3 mm times: unscaled estimate 18.27 min;
  dev/sample mean raw-voxel ratio 2.1775 gives **39.78 min**. Rough planning proxy from two scans and one noise
  type; other perturbations and Dice analysis add uncertainty. Configured cap 90 min. **Await Otto's explicit
  approval before this >30-minute run.**
- `[result]` Added `src/segreview/robustness.py`, `scripts/select_robustness_strengths.py`, and 11 synthetic
  tests in `tests/test_robustness_selection.py`: 11 passed in 0.06 s. Tests cover dev/test isolation, locked
  folders, paired median drops, genuinely new failures, mildest eligible choices, and incomplete/invalid data.
  Usage documented in `README.md`. Task, overview, and "Where we are" updated; step 3 remains unchecked.
- `[result]` Complete preflight suites passed in both environments: **92 passed, 36 skipped, 0 failed**
  (1.92 s shared; 1.99 s GPU). Outputs: `results/kits_robustness_dev/preflight_tests_{main,gpu}.txt`.
  Skips remain 30 study-dependent and 6 Chrome-dependent tests. Long-run approval is still pending.

## 2026-10-21: robustness candidate run approved

- `[admin]` Otto approved the 180-prediction step 3 development run and Dice comparison, explicitly allowing
  an overnight runtime of 8 hours or more. No further approval is needed for this candidate run.
- `[decision]` Increased `robustness_selection.max_run_minutes` from 90 to 480 before inference.
  Candidates and selection rule are unchanged. Preserved the preapproval plan/config in
  `results/kits_robustness_dev/preapproval_run_{plan.json,config.yaml}`; refreshed `run_plan.json` and
  `run_config.yaml` with the new cap. The planning proxy remains 39.78 minutes; 480 minutes is a reserve limit.
  Run only development inference and Dice, then document the final strength choice. Do not start step 4.

## 2026-10-21: robustness step 3 complete, lowres_8mm selected before scores/test

- `[experiment]` Completed `scripts/select_robustness_strengths.py --config configs/kits_robustness_dev.yaml
  --run` in `.venv-gpu/` with GPU access outside the sandbox: **180 predictions** (20 dev cases × clean +
  8 candidates, 3 mm model only) and dev Dice in **2,663.65 s / 44.39 min**. The approved 480-minute cap was
  not approached. AMD Ryzen 5 7500F, RTX 5060 Ti, NVIDIA driver 615.78.08, Linux 7.2.10-1-cachyos,
  Python 3.12.15, torch 2.7.1+cu128 / CUDA 12.8, 6 CPU threads, seed 42. Peak allocated GPU memory
  **3,099.21 MiB**, process peak RSS **7,345.41 MiB**. `results/kits_robustness_dev/{machine.json,
  run_attempts.json,run_config.yaml,run_log.txt,inference_times.csv}` records baseline `6f1bc0a`, dirty state,
  and exact source/config hashes; source is committed with the results.
- `[result]` Clean dev median Dice **0.9033**, with **4/20** below 0.83. Lowres 6 / 8 / 12 mm:
  median paired Dice drops **0.00825 / 0.02795 / 0.10230**, clear drops ≥ 0.02 in **4 / 14 / 20** scans;
  bad counts **5 / 6 / 12**, remaining good **15 / 14 / 8**, new catastrophic counts **0 / 0 / 2**.
  Both 8 and 12 mm meet the unchanged predeclared criteria; 8 mm is the milder choice.
  `results/kits_robustness_dev/{dice.csv,dev_dice_drops.csv,dev_degradation_summary.csv}`.
- `[result]` Noise SD 30 / 60 / 120 HU: median paired drops **-0.00115 / -0.00350 / -0.00485**, clear drops
  in **0 / 2 / 2** cases. Contrast removal 0.8 / 0.9: median paired drops **-0.00270 / -0.00235**, clear drops
  in **0 / 0** cases. Negative drops mean improvement. No tested noise/contrast candidate meets the five-case
  clear-drop criterion; these results concern the tested strengths on dev, not general robustness.
  Source: `results/kits_robustness_dev/dev_degradation_summary.csv` (full table in task step 3).
- `[decision]` **Lock `lowres_8mm` only** by the original mildest-eligible-per-type rule: 14 clear losses,
  14 still ≥ 0.83, no new Dice < 0.50. Exclude noise/contrast for insufficient clear losses and lowres_12mm
  because a milder eligible choice exists. Recorded before any uncertainty scoring or test inference in
  `configs/kits_perturbed.yaml` and `results/kits_robustness_dev/strength_lock.json`, with evidence hashes,
  excluded types, primary `model_diff_mean_region`, and secondary `entropy_mean_region`. The final config
  retains 20 dev cases / dev evaluation only; it does not unlock test. Candidate config/results remain intact.
- `[result]` Verification passed: **180 timing rows, 180 dev Dice rows, 360 saved prediction files**
  (**252,949,887 bytes**), matching paired grids and source/config hashes, no test Dice rows or score files.
  `results/kits_robustness_dev/{verification.json,prediction_manifest.csv}`. Predictions remain outside Git in
  `data/predictions/kits_robustness_dev/`. Development figure: `results/kits_robustness_dev/figures/dev_dice_degradation.png`;
  `report_source.py` in the same result folder reproduces the verification and figure. Locked G1 files unchanged.
- `[result]` Final config validated; complete suites pass in both environments: **92 passed, 36 skipped,
  0 failed** (2.23 s shared; 2.26 s GPU), with unchanged study/Chrome skips.
  `results/kits_robustness_dev/{tests_main.txt,tests_gpu.txt}`.
- `[admin]` Checked step 3 and updated task notes, decisions, "Where we are", overview, and README.
  Wrote a question for Bjørn in task section 6: is the single selected resolution perturbation sufficient,
  or should additional dev search / a stronger secondary resolution be planned before test? The earlier timing
  plan assumed 3–4 perturbations; the current rule selects one. No message was sent to Bjørn.
  Step 4 waits for Otto to return; first discuss scope and prepare second-model support for perturbed scans
  and fresh runtime estimates. Publish the step 3 commit on `otto/robustness` to update PR #1; use Otto's terminal
  if the assistant still lacks HTTPS credentials. Steps 4–7 are untouched.
- `[admin]` Saved the completed step 3 in a local commit. The assistant's `git push origin otto/robustness`
  failed because noninteractive Git cannot read a GitHub username. Otto must push from his authenticated
  terminal to publish the step and update PR #1. No test-set work has started.

- 2026-10-21 `[admin]` Otto reported pushing step 3. Verified with `git ls-remote --heads origin
  otto/robustness` that GitHub has `e608d923d212b078214679303cc19a783d547b2a`, matching local HEAD.
  PR #1 now includes the completed development selection. Updated task status; these administrative notes
  will accompany the next work commit. Next: clarify the scope question in task section 6 before test planning.
  No additional experiment or test-set work was started.

- `[decision]` Otto requested robustness step 4. Retain the existing locked `lowres_8mm` choice and original
  primary/secondary scores; no additional strength search. This question concerns resolution degradation only.
  Bjørn's report-scope question remains open in `docs/tasks/g1_robustness.md` section 6; no answer is recorded.
- `[admin]` Before preparation, `git pull --ff-only` was already up to date at `e608d92` on `otto/robustness`;
  offline `uv sync --locked` checked 133 packages. Shared environment, lock file, and locked G1 files unchanged.
- `[experiment]` Prepared `configs/kits_robustness_test.yaml` and `scripts/run_robustness_test.py`: original
  80 test IDs, clean + locked lowres_8mm, both models, **320 predictions / 640 files**. The full 100-ID
  selection is retained for stable indices, with test-only filtering before inference. Archived
  `configs/kits_perturbed.yaml` and development selection evidence remain unchanged. Outputs will be
  `results/kits_robustness_test/` and ignored `data/predictions/kits_robustness_test/`.
- `[admin]` Extended shared second-model inference to all configured variants, preserving full-list seed
  indices and requiring both saved maps. Timing keys include variant, with historical clean rows migrated.
  Added scientific-setting/case-split/output guards, archived lock/evidence verification, exact config/source
  snapshots, per-model timing, machine/memory recording, resumability, and final map-grid/hash verification.
  Files: `src/segreview/{pipeline,robustness}.py`, `scripts/run_robustness_test.py`.
- `[experiment]` Ran the test runner's `--plan` only: **39.66 min estimated**, excluding final verification,
  with a **proposed 480-minute reserve cap**. Main-model times come from all 20 dev scans for clean and lowres;
  second-model/I/O proxies come from two benchmark dev scans (noise proxy for lowres overhead), scaled by raw
  voxel counts. This is approximate planning, not a measured test-run result. IDs/sizes/components/hashes:
  `results/kits_robustness_test/{run_plan.json,planned_cases.csv,planning_image_sizes.csv,run_config.yaml}`.
- `[result]` Added 21 synthetic tests covering test isolation, locked scientific settings, identical inputs,
  stable perturbation indices, partial-output resumption, legacy timing migration, runtime projection arithmetic,
  and output-verification failures. Complete suites: **113 passed, 36 skipped, 0 failed** in **2.95 s** (shared)
  and **3.06 s** (GPU). `results/kits_robustness_test/preflight_tests_{main,gpu}.txt`.
  A tiny Conv3d CUDA smoke test passed on RTX 5060 Ti, driver 615.78.08, torch 2.7.1+cu128 / CUDA 12.8;
  `results/kits_robustness_test/preflight_gpu.json`. The smoke test used no scan or label files.
- `[admin]` Step 4 remains unchecked, prepared but not run; waiting for Otto's approval of this new run over
  30 minutes. No test inference, ground-truth reading, Dice, uncertainty scores, or evaluation was performed.
  Updated README, task decisions/notes/"Where we are", and overview. Preparation is uncommitted; commit and
  push the completed step after inference and verification. Steps 5–7 are untouched.

- `[admin]` Otto explicitly approved the prepared step 4 run: "Ja, start med loft på 8 timer".
  Retain the existing 480-minute cap and unchanged 320-prediction scope (80 test cases, clean + lowres_8mm,
  both models). Approval: `results/kits_robustness_test/run_approval.json`. Starting inference only;
  Dice and uncertainty scoring remain step 5. Console log: `results/kits_robustness_test/run_log.txt`.

- `[experiment]` Completed the approved step 4 command, `scripts/run_robustness_test.py --config
  configs/kits_robustness_test.yaml --run`, with exit 0 and unchanged strengths/scores/split/cap.
  Both models predicted **80 test scans × clean/lowres_8mm = 320 predictions**.
  Total **2,492.40 s / 41.54 min**, including **63.32 s** final verification; main-model wall interval
  **1,340.81 s**, second-model wall interval **1,088.27 s**. Approved cap: 480 min, not approached.
  `results/kits_robustness_test/{machine.json,run_attempts.json,run_log.txt,run_approval.json}`.
  Normalized terminal progress line endings and trailing spaces in the text log committed to Git.
- `[result]` Step 4 prediction-time medians (excluding model setup and load/perturb/save), 80 rows per group:
  3 mm clean **4.420 s**, lowres **4.565 s**; 6 mm clean **2.890 s**, lowres **2.745 s**.
  Per-scan times and summary: `results/kits_robustness_test/{inference_times.csv,second_model_times.csv,timing_summary.csv}`.
  These are measured runtimes, not segmentation-quality results.
- `[result]` Machine: AMD Ryzen 5 7500F, RTX 5060 Ti, driver 615.78.08, Linux 7.2.10-1-cachyos,
  Python 3.12.15, torch 2.7.1+cu128 / CUDA 12.8, 6 CPU threads, seed 42. Peak allocated GPU memory
  **3,649.76 MiB**, peak process RSS **8,051.12 MiB**. `results/kits_robustness_test/machine.json` records
  baseline commit `e608d92`, uncommitted code state, and exact config/source/input hashes. Run code is committed
  with the results; `run_config.yaml` and `run_plan.json` preserve the approved setup.
- `[result]` Step 4 verification passed: exact 80-case × 2-variant × 2-model timing coverage and
  **640 prediction files / 303,793,357 bytes**, matching input/output shapes and affines, file SHA-256 hashes,
  and config/source hashes matching the approved plan. `results/kits_robustness_test/{verification.json,
  prediction_manifest.csv,post_run_checks.json}`. `report_source.py` there reproduces timing/provenance summaries.
  Prediction maps remain outside Git in `data/predictions/kits_robustness_test/`. Archived development evidence,
  `configs/kits_perturbed.yaml`, shared lock/environment, and locked G1 config/results remain unchanged.
- `[result]` Final complete suites: **113 passed, 36 skipped, 0 failed** in **2.76 s** (shared) and
  **2.47 s** (GPU). `results/kits_robustness_test/tests_{main,gpu}.txt`; skips are unchanged study/Chrome requirements.
- `[admin]` Checked step 4 and updated task notes/decisions/"Where we are", overview, and README.
  No test ground truth, Dice, uncertainty scores, or ranking evaluation was read/computed. Next: commit/push
  step 4 on `otto/robustness` to update PR #1, then explain step 5 and prepare the missing second-model maps
  for the original 20 dev scans (clean/lowres) for separate dev reporting. Keep all locked choices.
  Use Otto's authenticated terminal if the assistant's noninteractive Git still lacks HTTPS credentials.
  Steps 5–7 are untouched; Bjørn's report-scope question remains unanswered in task section 6.

- `[admin]` Saved completed step 4 in a local commit. The assistant's `git push origin otto/robustness`
  failed because noninteractive HTTPS Git cannot read a GitHub username. Otto must push the completed step
  from his authenticated terminal to update PR #1. Included this publication status in the same unpublished
  step commit; no extra status-only push is needed. The worktree is clean after committing.

- `[admin]` Otto reported pushing step 4. Verified with `git ls-remote --heads origin otto/robustness`
  that GitHub has `6fde679b767edb196503c33c4f9119c2664a001d`, matching local HEAD and publishing step 4
  to PR #1. Updated "Where we are"; this administrative confirmation will accompany the next work commit.
  Next: explain step 5. No additional inference, Dice, or uncertainty evaluation was started.

- `[decision]` Otto requested robustness step 5. Before inspecting new scores or test Dice, saved the fixed
  analysis in `configs/kits_robustness_eval.yaml` and `results/kits_robustness_eval/{analysis_plan.json,run_config.yaml}`.
  Keep lowres_8mm, primary model_diff_mean_region, secondary entropy_mean_region; compare with volume/random/oracle.
  Dice drop = clean minus perturbed; score rise = perturbed minus clean; positive change-correlation rho supports
  deterioration sensitivity. Clean/lowres/mixed queues and paired summaries stay separate for dev and test.
- `[decision]` Reuse G1's `evaluate_methods` engine with 2,000 bootstrap samples, 1,000 random orders, 95% CIs,
  seed 42, and both original bad rules (task threshold Dice < 0.83). Mixed queues bootstrap case IDs with both
  views retained; no independent-row rho p-value. Full-queue bad flags stay fixed through bootstrap, as in G1.
  Top-10% perturbed share and average-rank shift use fair ties. No new score selection or combinations.
  Files: `src/segreview/{evaluation,robustness_evaluation}.py`, `scripts/evaluate_robustness.py`.
- `[experiment]` Step 5 preparation will copy/hash-check 720 archived maps into the new experiment and predict
  only 40 missing dev second-model pairs. Rough runtime **6.61 min**, derived from step 4's 1,088.27 s
  second-model wall interval × dev/test voxel ratio **0.3641671**. Sources:
  `results/kits_robustness_test/{machine.json,planning_image_sizes.csv}`. Each stage is capped at 30 min;
  ask before any longer run/extension. Benchmark CPU scoring on two dev cases and a synthetic G1 queue before
  starting full evaluation. Original inference configs/results and locked G1 outputs remain unchanged.
- `[result]` Added 10 synthetic tests for the step 5 math and safeguards. Shared suite: **123 passed,
  36 skipped**, 8 expected constant-input warnings from tiny synthetic correlations, **2.63 s**.
  `results/kits_robustness_eval/preflight_tests_main.txt`. Step 5 is in progress; steps 6–7 are untouched.

- `[experiment]` Step 5 preparation completed: **404.57 s / 6.74 min**, 720 copied/hash-verified maps,
  40 missing dev second-model predictions, **800 maps** ready. `results/kits_robustness_eval/{prepare_machine.json,
  prepare_log.txt,imported_predictions.csv,second_model_times.csv,prediction_manifest.csv}`. Peak allocated
  GPU **496.21 MiB**, process peak RSS **7,241.65 MiB**. No scores or labels read in preparation.
- `[experiment]` CPU benchmark on two dev cases and a synthetic largest G1 queue projects **15.34 min**
  for evaluation, including a 1.5 safety factor: voxel-scaled score proxy **315.49 s**, synthetic queue
  **8.16 s × 12**, and Dice allowance **2 s × 100 cases**. `results/kits_robustness_eval/{benchmark_times.csv,
  benchmark_machine.json,runtime_projection.json}`. This is approximate runtime planning, not an accuracy
  result. Starting the fixed evaluation within the existing 30-minute cap; no test-based choices changed.

- `[experiment]` Completed the fixed step 5 CPU evaluation in **722.97 s / 12.05 min**, within its 30-minute
  cap, after 404.57 s GPU preparation and a 12.13 s timing benchmark. Scored all 200 views from model maps
  before loading labels for 400 per-model Dice evaluations. CPU AMD Ryzen 5 7500F, Linux, Python 3.12.15,
  torch 2.7.1+cu128 / CUDA build 12.8, 6 threads, seed 42; CPU peak RSS **6,413.74 MiB**, no GPU used for
  evaluation. GPU preparation used RTX 5060 Ti / driver 615.78.08. Separate metadata records baseline
  `6fde679`, dirty state, exact config/source hashes, machine/library versions, time and memory:
  `results/kits_robustness_eval/{prepare,benchmark,evaluate}_machine.json`. Run code is committed with results.
- `[result]` Main-model clean/lowres medians and median paired drops: dev **0.90330 / 0.86700 / 0.02795**,
  test **0.90955 / 0.87865 / 0.03010**. Dice < 0.83 counts dev **4 → 6/20**, test **11 → 21/80**, with
  **2 / 10** newly bad and no recoveries. Test Dice falls on **77/80** cases.
  Second-model clean/lowres medians and paired drops: dev **0.89510 / 0.89415 / 0.00745**, test
  **0.89430 / 0.88685 / 0.00855**; bad counts **7 → 7/20** and **16 → 16/80**, no newly bad/recovered.
  `results/kits_robustness_eval/{dice.csv,dice_per_model.csv,dice_degradation.csv,paired_changes.csv}`.
- `[result]` Spearman(Dice drop, score rise), dev then test, 95% patient bootstrap CI:
  primary **-0.074 [-0.529, 0.415] / 0.215 [-0.036, 0.459]**;
  secondary entropy **0.575 [0.104, 0.894] / 0.243 [0.004, 0.473]**;
  negative volume **0.849 [0.532, 0.980] / 0.743 [0.597, 0.845]**. All six have 2,000 finite bootstrap samples.
  Primary rises on **9/20 dev, 41/80 test** (median change **-0.000463 / 0.000611**), entropy on
  **20/20 dev, 79/80 test** (**0.037025 / 0.046093**). Primary response to degradation severity is inconclusive;
  entropy's modest positive association remains secondary. No new score selection or head-to-head superiority
  test, and no multiplicity adjustment, was added. `results/kits_robustness_eval/change_correlations.csv`.
- `[result]` Dice < 0.83 review-AUC (primary / entropy / volume / random / oracle):
  clean dev **0.7625 / 0.6875 / 0.5500 / 0.4978 / 0.9000**;
  lowres dev **0.7917 / 0.7167 / 0.5917 / 0.4969 / 0.8500**;
  mixed dev **0.7800 / 0.7250 / 0.5725 / 0.4964 / 0.8750**;
  clean test **0.8313 / 0.8949 / 0.3903 / 0.5045 / 0.9313**;
  lowres test **0.7967 / 0.7455 / 0.4926 / 0.5018 / 0.8688**;
  mixed test **0.8086 / 0.8068 / 0.4648 / 0.5030 / 0.9000**.
  Primary lowres minus volume **0.3042 [0.1490, 0.4709]**; mixed minus volume **0.3438 [0.1795, 0.5052]**.
  Mixed primary AUC CI **[0.7374, 0.8830]**. Raw ceilings vary with bad prevalence; keep oracle/random references.
  `results/kits_robustness_eval/g1_metrics.csv`, with all G1 rho/quality/CI columns retained.
- `[result]` Under worst10, primary test AUC is **0.8547 clean / 0.8047 lowres / 0.8520 mixed**.
  Lowres-vs-volume CI **[-0.1090, 0.6876]** includes zero; superiority is not established under every bad rule.
  Do not compare the task's threshold clean AUC directly with the original G1 worst10 headline 0.855.
  Source: `results/kits_robustness_eval/g1_metrics.csv` (both original bad rules saved).
- `[result]` Mixed test queue: **160 views / 80 case IDs**, **32 bad views**, patient-grouped bootstrap.
  Top 16 lowres views: primary **7**, entropy **13**, volume **8**. Median paired rank gains
  **2.0 / 55.5 / 6.0**, respectively. At top 10%, primary finds **12/32** bad segmentations, entropy
  **13/32**, volume **4/32**. Failure ranking remains useful under the threshold rule while the primary does
  not consistently promote degraded views. Entropy responds more consistently without a higher mixed AUC
  point estimate. `results/kits_robustness_eval/{queue_top_summary.csv,queue_rank_changes.csv,g1_curves.csv}`.
- `[result]` Post-run verification passed: **100 cases, 200 score rows, 400 model Dice rows, 100 paired rows,
  60 metric rows, 800 prediction files / 424,973,659 bytes**, **720 imported inputs unchanged**.
  Exact cohort/key coverage and config/source/stage hashes match the fixed pre-outcome plan; mixed CIs group
  case IDs and independent-row rho p-values are omitted. `results/kits_robustness_eval/{verification.json,
  post_run_checks.json,prediction_manifest.csv,key_results.json}`. `report_source.py` reproduces this audit and
  result extraction without rescoring or bootstrapping. Prediction maps remain outside Git in
  `data/predictions/kits_robustness_eval/`. Completed inference configs/results and locked G1 files unchanged.
- `[result]` Final suites in both environments: **123 passed, 36 skipped**, 8 expected constant-input
  warnings from tiny synthetic tests; **3.03 s shared / 3.04 s GPU**.
  `results/kits_robustness_eval/tests_{main,gpu}.txt`. Normalized progress line endings/trailing spaces in logs.
- `[admin]` Checked step 5 and updated task notes/"Where we are", overview, and README. Test outcomes have
  now been inspected; retain the locked resolution-only scope, primary score, and secondary entropy.
  Next: commit/push step 5 on `otto/robustness` to update PR #1, then explain step 6 (one figure plus the
  requested short report summary). Use Otto's authenticated terminal if noninteractive HTTPS Git still
  lacks credentials. Steps 6–7 have not started; Bjørn's report-scope question remains unanswered.

- `[admin]` Saved completed step 5 in a local commit. `git push origin otto/robustness` failed because
  noninteractive HTTPS Git cannot read a GitHub username. Otto must push from his authenticated terminal.
  Included the publication status in the same unpublished step commit; no extra status-only push is needed.

## 2026-10-21: robustness step 6, report figure and short summary

- `[admin]` Read task status, overview and contributing rules. `git pull --ff-only` was already up to date;
  offline `uv sync --locked` checked 133 packages. Verified GitHub's `otto/robustness` points to `4a0d89c`,
  matching local HEAD and publishing step 5. No extra status-only commit is needed.
- `[result]` Created one **3-panel** figure using `scripts/plot_robustness_summary.py` and the unchanged
  saved step 5 CSVs: paired main-model Dice, primary/secondary change correlations with saved 95% CIs,
  and mixed test review curves with volume/random/oracle references. This is a presentation after test
  evaluation; no scientific choice, score, model, bootstrap, or source result changed.
  Exports: `results/kits_robustness_eval/report/fig_robustness_summary_test.{pdf,png}`.
- `[result]` PDF: **1 page**, **30,465 bytes**, vector output with embedded text. PNG: **2160 × 1620 pixels,
  300 dpi**, **354,912 bytes**; figure size **7.2 × 5.4 inches**. Saved `caption.md` and `summary.md`
  (**8 numbered lines**) in the same report folder. PNG visually inspected; PDF page count/text extraction,
  PNG dimensions, input/output/config/script hashes, and summary length pass `report/verification.json`.
  Rendering used CPU only (AMD Ryzen 5 7500F, Linux, Python 3.12.15, torch 2.7.1+cu128 / CUDA build 12.8,
  Matplotlib 3.11.2). `report/figure_provenance.json` records baseline `4a0d89c`, dirty state and exact hashes.
- `[result]` Eight-line report summary (identical to task section 4 and `report/summary.md`):

  1. An 8 mm resolution perturbation was selected on 20 development scans before test scoring.
  2. On 80 test scans, median 3 mm Dice fell from 0.910 to 0.879; median paired loss was 0.0301.
  3. Segmentations below Dice 0.83 increased from 11/80 to 21/80.
  4. Primary score rise versus Dice loss was inconclusive: ρ = 0.215, 95% CI [-0.036, 0.459].
  5. Entropy rose on 79/80 scans and remains a secondary finding.
  6. Mixed-queue review-AUC was 0.809 for the primary score and 0.807 for entropy, versus volume 0.465, random 0.503, and oracle 0.900.
  7. The primary found 12/32 bad segmentations in the first 16 views; only 7/16 of those views were degraded copies.
  8. Failure ranking remains useful in this resolution stress test, with limited evidence for a response to degradation severity; other domain shifts are outside the tested scope.

- `[admin]` Checked step 6 and updated task notes/"Where we are", overview and README. Original configs,
  strength lock, saved analysis tables and locked G1 outputs remain unchanged; no scans, labels or prediction
  arrays were read. Next: commit/push report material on `otto/robustness` to update PR #1, then guide Otto's
  five-minute presentation in step 7. No presentation or external message to Bjørn has happened.

- `[result]` Final step 6 suites: **123 passed, 36 skipped**, 8 expected constant-input warnings from existing
  synthetic tests; **2.99 s shared / 3.12 s GPU**. `results/kits_robustness_eval/report/tests_{main,gpu}.txt`.
  Verified the eight summary lines match the report source, task section 4 and this log exactly;
  `results/kits_robustness_eval/report/verification.json`. Scientific inputs/configs remain unchanged.

- `[admin]` Saved completed step 6 in a local commit. The assistant's `git push origin otto/robustness`
  failed because noninteractive HTTPS Git cannot read a GitHub username. Otto must push from his authenticated
  terminal. Included publication status in the same unpublished work commit; no extra status-only push is needed.

## 2026-10-21: G3 phase 1 — GPU smoke test on Frederik's PC (RTX 4090, Windows)

Machine for every number below (`machine.json` in each result folder): Windows 11 (build 26200), Intel Core
i9-14900K, 31.7 GiB RAM, NVIDIA GeForce RTX 4090 (24,564 MiB, driver 617.14), Python 3.12, torch 2.2.2+cu121, CUDA
12.1, cuDNN 8.8.1 (`.venv` from `frederik/windows_setup.ps1`). Code: commit `9686315` plus the measurement changes
listed at the end of this section (in the next commit). Before the runs, other programs used 18.7 of 34.1 GB RAM
and 2.3 GB of the GPU's memory (games closed). Seed 42.

- `[experiment]` GPU smoke test (`scripts/g3_smoke_test.py`) for the 6 mm model at batch 2 and 13
  (`configs/g3_smoke_gpu.yaml`) and the 3 mm model at batch 2 (`configs/g3_smoke_gpu_3mm.yaml`), each with 0 and 16
  augmentation workers; 30 training steps per run (10 warm-up, not counted) and 10 validation steps. About 2.5 min
  per model. Results: `results/g3_smoke_gpu/`, `results/g3_smoke_gpu_3mm/` (`summary.csv`, `timing.csv`,
  `cases.csv`, `sanity.csv`, `machine.json`). No model was saved.
- `[result]` Fine-tuning runs on Windows: nnU-Net's trainer with spawned workers (16 for training, 8 for validation)
  works, and with 16 workers the GPU never waited for data (0.000 s per step).
- `[result]` Start from all weights confirmed (`sanity.csv`, loss on one batch at batch 2): random weights 4.86
  (6 mm) / 5.07 (3 mm); nnU-Net's default start with the last layer re-initialized 7.15 / 8.85, worse than random;
  all pretrained weights −0.83 / −0.91. Same pattern as on the Mac (6 mm: 5.38 / 7.86 / −0.77).
- `[result]` The data line up (`cases.csv`): kidney Dice of the model against the ground truth on the network grid
  6 mm 0.930 / 0.904, 3 mm 0.924 / 0.912 (case_00183 / case_00002). The correction changes 267 / 523 voxels (6 mm;
  the Mac: 267 / 522, so GPU and CPU differ in one voxel) and 2,225 / 3,692 voxels (3 mm).
- `[result]` Time per training step with 16 workers (mean of 20 steps; data wait + step): 6 mm batch 2 0.040 s,
  6 mm batch 13 0.181 s, 3 mm batch 2 0.176 s; per validation step 0.021 / 0.165 / 0.208 s. The Mac (CPU, batch
  2 / 13): 21 s / 586 s per step. Preparing one batch in a single process (0 workers, 1 thread): 6 mm 0.41 s
  (batch 2) and 2.15 s (batch 13), i.e. 0.17–0.21 s per 64³ patch (Mac: 0.8–0.9 s); 3 mm 2.23 s (batch 2). So about
  12–13 workers are needed for the GPU never to wait (2.15 / 0.181, 2.23 / 0.176). (`summary.csv`)
- `[result]` GPU memory (torch's peak allocated / reserved): 6 mm batch 2 2.2 / 2.9 GB, batch 13 12.4 / 17.3 GB;
  3 mm batch 2 11.7 / 16.3 GB. Fits in the 24 GB together with the ~2.3 GB Windows and other programs use.
- `[result]` RAM (`summary.csv`): with 16 workers the run's processes used 11.4 GB (6 mm batch 2), 12.7 GB (batch
  13) and 14.2 GB (3 mm) of RAM (private working sets; about 0.5 GB per worker); with 0 workers 2.3–2.4 GB. The PC's
  RAM in use reached 31.6 / 32.3 / 34.0 GB of 34.1 GB. Windows' commit (memory reserved against RAM + page file)
  reached 62 / 78 / 79 GB with 16 workers (2.3–2.5 GB per worker process, which loads CUDA torch) and 8–21 GB
  with 0 workers.
- `[result]` **On this PC the RAM, not the GPU, is the limit:** with 16 workers and the usual programs open, the
  RAM was full for the 3 mm model (34.0 of 34.1 GB). For long runs: close other programs (18.7 GB in use before the
  test), or use 12–14 workers (each about 0.5 GB RAM and 2.3–2.5 GB commit; at 12 the GPU may wait a little). If the
  commit passes RAM + page file, Windows stops the run ("the paging file is too small", WinError 1455).
- `[result]` Prediction time per scan on this GPU with G1's inference code (resampling, network, reduction,
  resampling back; `scripts/g3_smoke_estimate.py`, `results/g3_smoke_gpu/inference_times_gpu.csv`): 3 mm 6.4 / 8.5 s
  (mean 7.45 s), 6 mm 3.8 / 5.7 s (mean 4.75 s), for the 2 smoke-test scans (195 and 261 slices; kits100: mean
  224, median 132). The Mac (CPU, kits100 run): 138 s / 24 s.
- `[result]` **Estimates for planning, not results** (`scripts/g3_smoke_estimate.py`,
  `results/g3_smoke_gpu/estimates.csv`; one run = steps × training step + epochs × 50 validation steps, 16
  workers): one fine-tuning run of 2,500 / 6,250 steps takes 2 / 5 min (6 mm, batch 2), 9 / 22 min (6 mm, batch
  13) and 9 / 23 min (3 mm, batch 2). The whole plan: 11 fine-tuned 3 mm models × 6,250 steps 4.2 h + predicting
  kits100 (100 scans) with the 11 models and the original 2.5 h + the queue on the pool 0.3 h = about 7 h of GPU
  time (docs/g3_plan.md estimated one to two days on a V100). Not included: starting each run (seconds), the 6 mm
  stage and the grid of settings in phase 2, extra seeds. The prediction time rests on 2 scans.
- `[result]` Disk (`results/g3_smoke_gpu/disk.csv`): KiTS files of kits100 9.94 GB and of the G3 pool (positions
  101–200 of the draw) 8.26 GB (sizes from the dataset's server, nothing downloaded); preprocessed training data
  for 100 pool scans 0.07 GB (6 mm) / 0.43 GB (3 mm); checkpoints 0.33 GB per fine-tuned model (final + best),
  3.6 GB for the plan's 11 models. Predictions are not included (phase 2 decides what is saved). C: has 1,035 GB free.
- `[result]` The seed-42 draw order confirms the pool definition: its first 100 scans are exactly kits100, and
  positions 101–102 are the 2 smoke-test scans (checked in `scripts/g3_smoke_estimate.py`).
- `[experiment]` Two earlier runs the same night were replaced by the final run, because the RAM measurement was
  wrong: (1) the first measured Windows' commit and called it RAM (62–78 GB, more than the PC has); its step times
  matched the final run (6 mm batch 13: 0.177 s). (2) the second read the private working sets every 0.5 s, which
  paused the run: every 3rd step was 0.25–0.3 s slower (6 mm batch 13: mean 0.255 s, median 0.179 s).
- `[decision]` RAM measurement on Windows (`src/segreview/memory.py`): RAM = the private working sets of all the
  run's processes, read once when the steps are done (the workers are still running); commit and the PC's RAM in
  use are sampled every 0.5 s (cheap). In the final run the mean step time equals the median (0.181 / 0.181 s).
- `[admin]` New since commit `9686315`: `scripts/g3_smoke_estimate.py` with `src/segreview/g3_estimates.py`
  (settings in `configs/g3_smoke_gpu.yaml`, section `estimate`); `random_draw` and `all_case_ids` in
  `src/segreview/data.py` (the draw order, also needed for the pool in phase 2); the smoke test takes the machine
  info at its start, so its own new result files no longer count as uncommitted changes. Tests: 94 passed, 37
  skipped.

## 2026-10-21: supervisor advice on G3, task changes

- `[supervisor]` Kristine (meeting): the comparison "most uncertain first" vs. random order is a good way to see whether
  the most uncertain scans are just outliers. Evaluate the test set after each training step (adding 1 or e.g. 10
  corrected scans at a time, whichever is practical). If ranking helps, test Dice should rise faster when training on
  the most uncertain scans first than in random order.
- `[decision]` G3 is run as a learning curve: k = 0, 10, 20, … corrected pool scans, queue order vs. random order
  (several seeds), each point trained from the original model, test Dice after each point. Training settings are still
  chosen on the development set first; the test set is only used to draw the curves.
- `[result]` G3 GPU timing (Frederik, RTX 4090): about 0.04–0.18 s per training step with 16 data workers, so
  2,500 steps take about 7–8 min for both the 6 mm and the 3 mm model; GPU memory at most 17.3 of 24 GB. The PC's RAM
  (34 GB) was almost full with 16 workers.
- `[admin]` Otto's GPU (RTX 5060 Ti) is not supported by the project's torch 2.2.2; the robustness runs used a separate
  environment (`.venv-gpu`, torch 2.7.1 + CUDA 12.8, `requirements/robustness-gpu.txt`). The shared lock file is
  unchanged. To be mentioned in the report together with the other machines.
- `[decision]` Rasmus owns the user study (G2) and runs it independently
  ([docs/tasks/g2_user_study.md](docs/tasks/g2_user_study.md)); he asks the group for help when useful.
- `[decision]` Otto owns a new task: catching confident errors that uncertainty misses
  ([docs/tasks/g1_missed_errors.md](docs/tasks/g1_missed_errors.md)). The final check uses the
  untouched G3 pool once, coordinated with Frederik.
- `[decision]` **Locked test of a new ranking score on fresh scans** (written down before anyone has evaluated the ranking
  on these scans):
  - Fresh scans: the G3 pool (the next 100 KiTS scans of the same seed-42 draw after kits100). Frederik runs the 3 mm and
    6 mm models on them for G3.
  - Score tested: `far_disagree_per_volume` (3 mm vs. 6 mm disagreement more than 6 mm from the 3 mm edge, divided by
    the 3 mm volume; found on kits100, see 2026-10-20). Compared with the locked G1 score `model_diff_mean_region`;
    entropy (`entropy_mean_region`) and the volume baseline are reported as secondary.
  - Primary measure: review-AUC with "bad" = Dice < 0.83. The new score counts as better if the lower end of the 95 %
    paired bootstrap interval for (new − locked) is above 0 (2,000 resamples, seed 42). Worst-10 % review-AUC and
    quality-AUC are secondary.
  - Run once, after Frederik's model output for the pool exists, together with any check Otto locks in the
    missed-errors task, so the pool is only opened once; latest 2026-11-18. Until then nobody computes ranking
    metrics on the pool. Simulated corrections for G3 are fine.
- `[decision]` Working principle for everyone: tasks are large enough to work on independently; owners decide within
  their task and propose the next improvement themselves; questions are welcome; coordinate only where work touches
  shared code, shared data or another task (CONTRIBUTING.md, section 5).
- `[admin]` Large shared data are shared via the group's OneDrive (folder "delte store filer"), not git:
  `kits100.zip` → `data/predictions/kits100/`, `study_kits.zip` → `data/study/study_kits/`.
- `[decision]` (2026-10-28, G2) Rasmus is the pilot participant (T01) since he has not used the interface; another
  group member runs the pilot session. Study kits unzipped and checked (tests pass); `docs/tasks/g2_user_study.md`.
- `[decision]` (2026-11-04, G2) After pilot T01 (2026-11-03) and the display comparison: time limit stays 5 min (no
  timeouts, all scans under 2 min); heatmap display `contour` (pilot found `full` covering the border and preferred
  `contour`); mask fill opacity 0.45 → 0.2 (the fill hid the tissue under the mask). Open: are the study scans'
  errors visible enough (3 of 6 not edited), second pilot T03. P01 waits for the lock. `docs/tasks/g2_user_study.md`.
- `[decision]` (2026-11-18, G2) New study scans `study_kits_v2` (`selection.dice_max` 0.90 → 0.88, so scans with only
  thin-edge errors drop out; built by a teammate from the locked kits100 output). One round only (the study is two
  weeks late; presentation 2026-11-25). SUS added after each session. Stopping rule: sessions until 2026-11-23,
  analyze the largest multiple of 4 complete participants in ID order; at least 8 are needed for a possible
  p < 0.05. `docs/tasks/g2_user_study.md`, `docs/study/analysis_plan.md`.
- `[decision]` (2026-11-18 11:35, G2) Analysis plan locked by Rasmus in commit `17286c8e3953`: `contour`, 5 min,
  `study_kits_v2`, sessions until 2026-11-23, complete groups of 4. Participants: lay people without medical imaging
  training who have not seen the project (widened from fellow students before the lock).
- `[decision]` (2026-11-18, G2, after the lock, before P01, no data) Sessions also on group members' own computers:
  IDs in blocks of 4 per experimenter, stopping rule = complete ID blocks (keeps the balancing), computer/OS/input
  logged by hand, session folders in OneDrive `g2_sessions/`, consent and SUS as Google Forms. Recorded under
  "Changes after locking" in `docs/study/analysis_plan.md`.
- `[decision]` (2026-11-23 21:22, G2, before anyone looked at results) Last session day 2026-11-23 → 2026-11-24: P03 was lost
  to a server stop during scan 6 and could not be finished. Analysis 2026-11-24 evening or 2026-11-25 morning.
- `[decision]` (2026-11-29 11:57, G2, before any new session) One extra block P05–P08, four new participants run by Rasmus on one computer (the earlier P05 from another
  computer, never looked at, is not used). The locked
  n = 4 result stays primary; the n = 8 analysis is reported as post hoc next to it, because it was decided after
  the first result was known.
- `[result]` (2026-11-29, G2) P05–P08 run; post hoc n = 8 analysis (`results/study_kits/extension_n8/`): Dice gain
  per minute 0.0098 with vs 0.0115 without heatmap, difference −0.0017, CI [−0.0073, 0.0041], Wilcoxon p = 0.64,
  H1 not supported (same conclusion as the locked n = 4, p = 0.125). SUS for P05–P08 still to add.
- `[admin]` (2026-11-30, G2) `extension_n8/` was first written on 2026-11-29 by an inline call of
  `segreview.study_analysis.analyze(..., out_dir=results/study_kits/extension_n8)`; now `scripts/analyze_study_extension.py`,
  which reproduces it byte for byte. `study_gain_per_min_diff_strip.png` (slide, 2026-11-24) is made by
  `scripts/plot_study_diff_strip.py` (byte-identical). SUS for P05–P08 added 2026-11-29 (n = 8 mean 73.8).

## 2026-10-27: G3 phase 2 starts — learning-curve design, merge, Smart App Control blocks torch

- `[admin]` Frederik approved phase 2 (message from the group) and asked for `main` to be merged into `frederik/g3`:
  merge commit `c9f0018`. Conflicts only in PROJECT_LOG.md and PROJECT_OVERVIEW.md, resolved by keeping both sides
  (log sections in date order).
- `[admin]` Data from the group's OneDrive moved into place on Frederik's PC: `kits100` → `data/predictions/kits100/`
  (600 files: the 6 maps of all 100 kits100 scans, the same scans as `results/kits100/dice.csv`) and `study_kits` →
  `data/study/study_kits/` (manifest, 6 study scans, the practice scan, 10 demo-queue scans; no session data). G3
  does not need them, but with the prepared study the 30 study tests can run. Still missing for G3, public and
  downloaded by `scripts/download_data.py`: the KiTS scans of kits100 (9.9 GB) and of the G3 pool (8.3 GB).
- `[admin]` **Blocker:** Windows Smart App Control is on (the CodeIntegrity log shows it enforcing since 2026-10-15)
  and now blocks torch's DLLs (`torch_cpu.dll`, "an application control policy has blocked this file", WinError
  4551), so `import torch` fails in `.venv`. It worked on 2026-10-20/21; Smart App Control decides from the files'
  cloud reputation, which can change. Nothing that needs torch (tests, our download scripts, inference, training)
  runs on this PC until Frederik decides: turn Smart App Control off (Windows Security), or run G3 elsewhere.
  The setting was not changed by Claude (a security setting is the owner's decision).
- `[decision]` **G3 is run as a learning curve** (Kristine and the group, 2026-10-21), written into `docs/g3_plan.md`
  ("Design: learning curve") before anything is built. Fixed now: queue order (`model_diff_mean_region`, computed on
  this PC from the pool's model output, no ground truth) vs. random order (seeds 42, 43, 44; 45 and 46 if time
  allows); *k* = 0, 10, …, 100 corrected pool scans; every point fine-tuned from the original 3 mm model; 39 runs,
  plus one control run without correction at *k* = 100. The same steps *S* and learning rate *L* for every point,
  chosen on the 20 development scans from *S* ∈ {2,500, 6,250} × *L* ∈ {0.001, 0.0003}, each trained at *k* = 50 in
  queue order and in random order (seed 42), so the choice favors neither order; criterion: mean development Dice
  over both runs, within 0.001 the fewer steps. Kidney-only foreground oversampling; the final checkpoint is
  evaluated. Dice per scan and model on the 20 development and 80 test scans after every point; the test set only
  draws the curves. Primary summary: mean over *k* = 10, …, 90 of (queue − mean of the random seeds) test Dice,
  with a 95 % paired bootstrap over the 80 test scans (2,000 resamples, seed 42); training noise is judged from the
  spread of the random seeds and the *k* = 100 runs.
- `[dropped]` The earlier G3 comparison at fixed budgets (models A–D at *k* = 10/20/40; phase 2 as "the 6 mm model
  at *k* = 20"): replaced by the learning curve. The 6 mm model is used only for one pipeline test; on the RTX 4090 a
  training step costs the same for both models (0.18 s), so the curves use the 3 mm model directly.
- `[decision]` The locked ranking test on the pool (2026-10-21) is respected: G3 computes the queue and the simulated
  corrections and saves the pool's 3 mm/6 mm output in G1's format (`data/predictions/g3_pool/`) for that test, but
  computes no ranking metric on the pool; the size of each correction is saved but not compared with the queue order
  before the test.
- `[result]` Correction to the 2026-10-21 summary ("2,500 steps take about 7–8 min"): that is the training steps
  alone; with the validation steps of nnU-Net's 10 epochs it is about 9 min for both models
  (`results/g3_smoke_gpu/estimates.csv`).
- `[admin]` Estimate for the learning curve, from the smoke test: about 15–25 h of GPU time (settings grid about 2 h,
  40 curve runs 6–15 h, predicting 100 scans with each model about 8 h).

## 2026-10-27: G3 phase 2 — Smart App Control off, pipeline built, first stages started

- `[admin]` Frederik turned Windows Smart App Control off (state 0); torch loads again in `.venv`.
- `[admin]` Windows fixes in shared code so the whole test suite runs on Windows, behavior on Linux/macOS unchanged
  (**Otto, for your scripts**): four robustness scripts (`benchmark_robustness.py`, `evaluate_robustness.py`,
  `run_robustness_test.py`, `select_robustness_strengths.py`) imported the Unix-only `resource` module at the top; it
  is now optional (on Windows the process's peak memory is recorded as empty). `tests/conftest.py` links the prepared
  study folders with a directory junction where Windows does not allow symbolic links (the study files were checked
  to be unchanged after the tests).
- `[result]` **Otto's integrity checks fail on a Windows checkout although nothing changed:** they hash files byte for
  byte, and GitHub Desktop's git checks text files out with Windows line endings (CRLF). The hashes of
  `configs/kits_perturbed.yaml`, `configs/kits_robustness_dev.yaml` and `results/kits_robustness_dev/
  dev_degradation_summary.csv` differ on this PC, but with line endings normalized to LF all three equal the locked
  ones (so `tests/test_robustness_evaluation.py` failed only here). On this PC the three files were checked out again
  with LF (no change in git). Suggestion for Otto/Bjørn: hash LF-normalized content, or keep hashed files LF
  everywhere with `.gitattributes` (`eol=lf`).
- `[result]` Tests on Frederik's PC with all data in place: **186 passed, 7 skipped** (6 need Google Chrome, 1 needs
  Linux), 0 failed.
- `[admin]` Downloaded the KiTS scans of kits100 and of the G3 pool: 200 scans with labels, **18.20 GB in 679 s**,
  as estimated in `results/g3_smoke_gpu/disk.csv` (9.94 + 8.26 GB). Checked: the pool (`configs/g3_pool.yaml`) is
  exactly positions 101–200 of the seed-42 draw, shares no scan with kits100 and contains the 2 smoke-test scans.
- `[admin]` **G3 pipeline built** (docs/g3_plan.md, "What to build"): `configs/g3_pool.yaml`, `configs/g3_kits.yaml`,
  `src/segreview/finetune.py` (orders, runs, targets, nnU-Net's trainer on a list of scans), `src/segreview/g3_analysis.py`
  (curves, summary, bootstrap), `scripts/g3_prepare.py`, `g3_train.py`, `g3_evaluate.py`, `g3_run.py` (the stages),
  `g3_curves.py`, and `frederik/g3_chain.ps1` (runs stages as a process of its own on Windows). Shared code extended
  without changing existing behavior: `dataset.offset` (`src/segreview/data.py`, for the pool),
  `step_uncertainty(cfg, cases=...)` (scores the pool while its ground truth stays closed to G1's evaluation),
  `OrganSegmenter.predict(..., labels=True)` (all structures' labels, for the forgetting measure). New tests
  `tests/test_finetune.py`, `tests/test_g3_analysis.py`.
- `[decision]` G3 training uses 14 augmentation workers instead of 16: other programs use 17–19 GB of the PC's 34 GB
  RAM, and the smoke test needed about 12.7 workers for the GPU never to wait (`configs/g3_kits.yaml`).
- `[experiment]` Started 2026-10-27 20:08 as a process of its own (`frederik/g3_chain.ps1 prepare test grid`): the
  pool's model output and the queue, the training data, the 6 mm pipeline test, then the settings grid on the
  development set. Progress: `data/g3_kits/logs/chain_status.txt`.
- `[result]` Prepare stage done in 44.9 min: the pool's 3 mm and 6 mm model output (600 maps in
  `data/predictions/g3_pool/clean/`), its queue score, the four orders (`results/g3_kits/orders.csv`: queue and
  random 42/43/44) and the training data: 100 corrected and 100 uncorrected (control) 3 mm scans, 10 corrected 6 mm
  scans for the pipeline test. `results/g3_kits/targets_*.csv` hold only the grid size, the number of voxels the
  correction changes and timings: no Dice, and nothing is compared with the queue order.
- `[result]` 6 mm pipeline test (queue order, *k* = 10, 250 steps) passed: training starts from the pretrained weights
  (first epoch's training loss −0.77) and both checkpoints are written; Dice on 2 development scans 0.529
  (`case_00040`, the pelvic kidney) and 0.928 (`case_00051`). It only checks the chain; it is not a result.
- `[result]` First settings-grid run (queue order, *k* = 50, 2,500 steps, *L* = 0.001): 14.3 min, training loss
  −0.85 → −0.90 over the 10 epochs. RAM in use 15.9 GB before, system peak 29.1 of 34.1 GB, commit charge peak 69.9 GB
  (page file), GPU 11.6 GB allocated (14.7 reserved). The GPU waits for data augmentation about half of the time
  (mean utilization 72 %; 15 of 30 samples under 20 %), so a step takes about 0.34 s instead of the smoke test's
  0.18 s; the RAM leaves no room for more workers. New estimate: settings grid about 4 h, curves about 16 h with
  2,500 steps or about 30 h with 6,250.
- `[admin]` Memory in training runs: `peak_ram_gb` (private memory of the process tree, read once at the end on
  Windows) misses nnU-Net's augmentation workers, which have exited by then. For training runs use
  `peak_system_ram_gb` and `peak_commit_gb`. Not changed during the experiment.

## 2026-10-28: G3 settings grid interrupted by a shutdown, restarted

- `[result]` The grid stopped on 2026-10-27 at 23:10: the PC's power button was pressed at 23:10:25 (Windows
  Kernel-Power event 41 at the next start: short press, no crash code), and Windows ended the 7th grid run
  (`queue_k050_S6250_L0.0003`, epoch 4 of 25) with exit code 0x40010004. The PC was off until 08:27; the shutdown
  was not clean. Not caused by the G3 code; no automatic sleep is set on mains power.
- `[admin]` Checked after the restart: the 6 finished grid runs' final checkpoints load, with finite weights and the
  expected epochs, and their training logs are complete. The interrupted attempt was moved, not deleted, to
  `data/g3_kits/runs_interrupted/queue_k050_S6250_L0.0003_2026-10-27T2304/`. Its result is not used.
- `[experiment]` Grid restarted 2026-10-28 08:32 (`frederik/g3_chain.ps1 grid`): the 6 finished runs are skipped, and
  run 7 starts again from the pretrained weights, as every run does.
- `[decision]` **Training setting for every point of the learning curve: 2,500 steps, learning rate 0.001.** Chosen
  by the rule fixed beforehand (docs/g3_plan.md): the mean development Dice (kidney + tumor + cyst, 20 scans) over
  the queue run and the random run at *k* = 50. 6,250 steps with *L* = 0.001 scored 0.00018 higher, which is within
  the 0.001 margin, so the fewer steps win. Written by the code to `results/g3_kits/settings_choice.json`
  (2026-10-28 09:58:56) and `settings_grid.csv`, and logged here before any test scan was predicted by a fine-tuned
  model.

  | Steps | *L* | Queue run (dev) | Random run, seed 42 (dev) | Mean |
  |---|---|---|---|---|
  | 2,500 | 0.001 | 0.9383 | 0.9361 | **0.9372** (chosen) |
  | 2,500 | 0.0003 | 0.9378 | 0.9326 | 0.9352 |
  | 6,250 | 0.001 | 0.9406 | 0.9342 | 0.9374 |
  | 6,250 | 0.0003 | 0.9380 | 0.9331 | 0.9356 |

  The original model on the same 20 scans: 0.8472.
- `[result]` On the development set every fine-tuned model is far above the original model (0.933–0.941 vs. 0.847
  Dice; with tumors ignored 0.932–0.938 vs. 0.868). On average they relabel 1.1–1.6 % of the voxels the original
  model gives other structures (at most 2.2 % on one scan). The queue run is above the random run in all four
  settings (by 0.0005–0.0064). That is one random seed at one *k* on 20 scans, and these scans chose the setting, so
  it is not a result: the test-set curves answer it.
- `[admin]` Timing: this morning a 6,250-step run took 28.2 min, against 35–37 min last night, probably because fewer
  other programs ran after the restart. Predicting one development scan takes 8.7 s; the 9 models' development
  evaluation took 29.9 min.
- `[experiment]` **Learning curves started 2026-10-28 10:00** (`frederik/g3_chain.ps1 curves`). First the original
  model on the 80 test scans, then 38 training runs: 37 corrected plus the control without correction. The two
  *k* = 50 grid runs at the chosen setting are reused, and queue order and random seed 42 share the *k* = 100 run.
  Every model is evaluated on the 20 development and 80 test scans, in the order *k* = 10, 20, … (at each *k*:
  queue, random 42, 43, 44, then the control). Estimate about 18 h (training about 8 h, prediction about 10 h), so
  done around 04:00 on 2026-10-29. The PC must stay on.
- `[admin]` **G3 can be stopped and continued at any time** (Frederik's request). Until now a stopped training run
  started again from the beginning. Now `scripts/g3_train.py` has nnU-Net save the whole training state after every
  epoch (`checkpoint_latest.pth`: weights, optimizer, epoch, log), and a stopped run continues from it. A run counts
  as finished only when its `results/g3_kits/training/<run_id>.json` is written, as the last step. Checkpoints and
  result tables are written through a temporary file (`finetune.save_atomically`), so a stop while saving cannot
  leave a broken file. New scripts: `frederik/g3_start.ps1` (start or continue, as a process of its own; refuses
  while G3 is running) and `frederik/g3_stop.ps1` (stops G3 with all its processes). How runs train is unchanged;
  a continued run is marked in its JSON (`resumed_after_epochs`). New unit test in `tests/test_finetune.py`; tests
  187 passed, 7 skipped.
- `[result]` Tested before use: a throwaway 3-epoch 6 mm run, stopped by `g3_stop.ps1` during its 3rd epoch,
  continued after 2 of 3 epochs. The learning rate followed the same schedule as without a stop, and the log had all
  3 epochs. The test's files were deleted. For the test, the curves were stopped on 2026-10-28 from 12:13 to 12:18
  during the evaluation of `queue_k020_S2500_L0.001`; they continued with its remaining 56 of 100 scans.

## 2026-11-02: G3 curves interrupted by a shutdown, continued

- `[result]` The curves stopped on 2026-10-28 at 21:37, during the predictions of `queue_k080_S2500_L0.001` (24 of
  its 100 development and test scans done): the PC's power button was pressed at 21:37:07 (Kernel-Power event 41 at
  the next start: no crash code; Windows was shutting down when the PC went off). As on 2026-10-27, not caused by
  the G3 code. By then 28 of the 40 curve runs were trained and evaluated (*k* = 10–70 in all four orders), and
  `queue_k080` was trained.
- `[admin]` Checked before continuing: the interrupted evaluation's table was intact (24 scans, last written
  21:37:01), and no temporary file was left.
- `[experiment]` Curves continued 2026-11-02 11:19 (`frederik/g3_start.ps1`). Skipping the finished runs took 4 min,
  and at 11:23 the `queue_k080` evaluation continued with scan 25 of 100 (none evaluated twice). Left: its
  remaining scans, then 11 runs (*k* = 80 for the three random orders, *k* = 90 for all four, and at *k* = 100
  three runs plus the control), about 25 min each; done around 16:00.
- `[experiment]` **Learning curves done 2026-11-02 17:05** (`END curves exit 0`): all 40 runs (39 corrected plus the
  control without correction) trained and evaluated on the 20 development and 80 test scans; no step failed. About
  17.3 h in all (2026-10-28 10:00–21:37 and 2026-11-02 11:19–17:05). Today's steps took about 20 % longer than on
  2026-10-28 (training 13.7–14.3 min instead of 11.5–11.8, evaluation 15.6–16.7 min instead of 13.0); the cause was
  not checked. `scripts/g3_curves.py` wrote `results/g3_kits/curves.csv`, `summary.csv`, `seed_spread.csv`,
  `models.csv` and `figures/learning_curve_test.{png,pdf}`.
- `[result]` **Primary summary (fixed beforehand, docs/g3_plan.md): queue minus random, mean over *k* = 10–90, all 80
  test scans, kidney + tumor + cyst: +0.0019 Dice (95 % paired bootstrap CI −0.0009 to +0.0058).** The queue order
  is not clearly better than random order. At *k* = 100 all orders train on the same 100 scans, so their difference
  there (+0.0015) is training noise alone, and it is about as large as the primary estimate.
- `[result]` Correcting scans helps a lot, and early, in both orders: test Dice 0.870 with the original model, 0.94
  after 10 corrected scans, 0.95 from about 40, 0.955 at 70–100. The control (all 100 pool scans with the model's own
  prediction as target, no correction) reaches 0.877, so the gain comes from the corrections, not from training on
  the pool's scans.

  | *k* | Queue | Random, mean of 3 seeds | Queue − random | Spread of the 3 random seeds | Bad scans (n = 11): queue − random |
  |---|---|---|---|---|---|
  | 0 | 0.8700 | 0.8700 | | | |
  | 10 | 0.9410 | 0.9385 | +0.0025 | 0.0166 | +0.071 |
  | 20 | 0.9454 | 0.9450 | +0.0004 | 0.0015 | +0.039 |
  | 30 | 0.9487 | 0.9496 | −0.0009 | 0.0061 | +0.017 |
  | 40 | 0.9507 | 0.9489 | +0.0018 | 0.0008 | +0.017 |
  | 50 | 0.9536 | 0.9488 | +0.0048 | 0.0071 | +0.029 |
  | 60 | 0.9523 | 0.9500 | +0.0023 | 0.0065 | +0.033 |
  | 70 | 0.9545 | 0.9525 | +0.0020 | 0.0035 | +0.005 |
  | 80 | 0.9547 | 0.9522 | +0.0026 | 0.0008 | +0.003 |
  | 90 | 0.9546 | 0.9535 | +0.0012 | 0.0052 | −0.002 |
  | 100 | 0.9547 | 0.9532 | +0.0015 | 0.0044 | +0.002 |

  Mean test Dice (kidney + tumor + cyst) over all 80 test scans; spread: highest minus lowest random seed.
- `[result]` Secondary (11 scans, nine *k* values, intervals not corrected for multiple comparisons): on the 11 "bad"
  test scans (Dice below 0.83 with the original model; mean 0.608) the queue is ahead at small *k*: at *k* = 10
  0.913 against 0.842 (+0.071, CI +0.037 to +0.114); mean over *k* = 10–90 +0.023 (CI +0.009 to +0.048). The gap is
  gone from *k* = 70. The random seeds differ widely on these scans (at *k* = 10: 0.767–0.904). With tumors ignored
  the gap is smaller: on the bad scans +0.007 (CI −0.001 to +0.018); on all test scans the queue is slightly below
  random at *k* = 10–30 (−0.008 to −0.004), and the mean over *k* is −0.0010 (CI −0.0025 to +0.0010). So the queue's
  advantage on the bad scans may be mostly about tumors (counted as kidney in the primary definition); not checked.
  Development set (20 scans): +0.0019 (CI −0.0017 to +0.0067).
- `[result]` Limits: the intervals cover the choice of test scans, not training noise. The queue has one training
  seed, the random mean three, and the random seeds' spread at the same *k* (0.001–0.017) is larger than the
  queue − random difference at 8 of the 10 *k* values.
- `[result]` Forgetting: on average every fine-tuned model relabels 1.7–2.2 % of the test voxels the original model
  gives other structures (the control 1.6 %), so most of it comes from fine-tuning itself. Whether these changes are
  errors cannot be checked: KiTS has ground truth only for kidney, tumor and cyst.
- `[admin]` Logged per run (step 9): config, git commit (`c9f0018` plus the uncommitted G3 code), machine, loss,
  learning rate and time per epoch, the corrected scans and peak memory in `results/g3_kits/training/`; the voxels
  changed per corrected scan in `results/g3_kits/targets_fast.csv`; Dice and forgetting per scan and model in
  `results/g3_kits/dice/`. Not in git (for the OneDrive): the trained models in `data/g3_kits/runs/` (12 GB) and the
  predictions in `data/g3_kits/predictions/` (1.3 GB). Tests: 187 passed, 7 skipped.
- `[admin]` For the group's locked test (Otto), so the models need not run again: the pool's model output
  `data/predictions/g3_pool/` (600 files: per scan the 3 mm and 6 mm masks and probabilities, the entropy and the
  difference map; no ground truth) zipped as `data/g3_pool.zip` for the group's OneDrive folder "delte store filer".
  283.3 MB, entries under `g3_pool/clean/` (unzip into `data/predictions/`), SHA-256
  `4c0c0d68590527dd9e14c821969623ab7581523f8b3d51106994bf1f81c2c15d`. The group folder is not synced on this PC, so
  Frederik uploads it in the browser.

## 2026-11-03: provenance of the pool's model output for the locked test

- `[admin]` Asked by the group for the preflight of the joint locked test on the pool (`docs/tasks/g1_missed_errors.md`
  on `otto/missed-errors`). Checked on Frederik's PC:
  - The pool's model output (`data/predictions/g3_pool/`, shared as `g3_pool.zip`) was written by
    `scripts/g3_prepare.py` on 2026-10-27 20:08–20:45 with the public TotalSegmentator v2 weights, tasks 297 (3 mm)
    and 298 (6 mm), fold 0, not fine-tuned. The first fine-tuned model was created at 20:53, in `data/g3_kits/runs/`.
  - SHA-256 of the two `checkpoint_final.pth`: 3 mm `1e38e40356adc2706a662e365405a97f862d62a7da65f6bf81d025aee1b979ac`
    (164,939,235 bytes), 6 mm `3489323a4b759506ab46b489eb78b72142f2143aea6e6d828604d754bd7a9270` (164,951,587 bytes),
    last modified at the download on 2026-10-20. Identical to Otto's verified download
    (`results/robustness_setup/download_verification.json`) and to the hashes in Otto's lock
    (`results/kits_missed_fresh/lock.json` on `otto/missed-errors`).
  - The code that wrote the output (`scripts/g3_prepare.py`, `src/segreview/{inference,pipeline,uncertainty,data}.py`,
    `configs/g3_pool.yaml`, `configs/kits100.yaml`) was not changed after the run; it is committed unchanged in
    `de91651`.
- `[admin]` The locked ranking test has not been run: no review-AUC, Spearman or other ranking metric on the pool, and
  no such file in `results/g3_pool/` or `results/g3_kits/`. The pool's ground truth was used only for (a) G3's
  simulated corrections (allowed, 2026-10-21); their sizes per scan are in `results/g3_kits/targets_fast.csv` and
  `targets_fastest.csv`, never compared with the queue or the scores; and (b) the smoke tests before the lock: the
  model's kidney Dice on case_00002 and case_00183 (pool positions 101–102), 0.904–0.930 (Mac 2026-10-14,
  `results/g3_smoke/`; GPU 2026-10-21, `results/g3_smoke_gpu*/`).
- `[admin]` Frederik cannot confirm that Bjørn knows the exact locked check: per the task document Otto tells Bjørn,
  so Otto or Bjørn confirms it.

## 2026-11-16: G3 closed (pull request, report notes, predictions shared, task B; phase 3 dropped)

- `[admin]` Task list from the group for closing G3: (A, due 2026-11-15) a pull request from `frederik/g3` to `main`,
  step 9 ticked, the report notes, the predictions on the OneDrive; (B) what the queue's first pool scans contain,
  now allowed after the joint locked test on the pool (2026-11-04, on `otto/missed-errors`); (C) a phase 3 on the
  first ten scans, Frederik's if wanted.
- `[admin]` `main` merged into `frederik/g3` (`c8a23b7`, report-notes templates; no conflicts). Step 9 ticked (all
  per-run logging was in place on 2026-11-02). Report notes filled in for phase 2:
  `docs/report_notes/frederik_g3.md`.
- `[admin]` The curves' predictions (`data/g3_kits/predictions/`: 4,222 files, the development and test predictions
  of the original model, the 40 curve models, the 6 other grid models and the pipeline test) zipped as
  `data/g3_kits_predictions.zip` for the OneDrive folder "delte store filer": 1,363.0 MB, entries under
  `g3_kits/predictions/` (unzip into `data/`), SHA-256
  `eebb99eef7eab4e3bd0df16b8960df800783fd465d9da66e4883e838457bb38c`. Frederik uploads it in the browser (the group
  folder is not synced on this PC). The trained models (`data/g3_kits/runs/`, 12 GB) stay on this PC.
- `[result]` **Task B: the queue's first pool scans have very large tumors** (`scripts/g3_queue_content.py`;
  `results/g3_kits/queue_content.csv`, `pool_scan_content.csv`, `test_tumor_sizes.csv`; allowed after the joint
  locked test of 2026-11-04). Every pool scan has a tumor (KiTS has only tumor patients), so the size is what differs:

  | First *k* pool scans | Queue | Random 42 / 43 / 44 | Random, pooled |
  |---|---|---|---|
  | Tumor volume, median (mean), *k* = 10 | 527 ml (656) | 55 / 20 / 24 ml | 35 ml (139) |
  | *k* = 20 | 345 ml (462) | 63 / 33 / 45 ml | 47 ml (180) |
  | *k* = 30 | 174 ml (344) | 58 / 44 / 57 ml | 51 ml (168) |
  | Voxels changed by the correction, median (mean), *k* = 10 | 16,242 (24,601) | 3,352 / 2,368 / 2,481 | 2,721 (6,331) |
  | *k* = 20 | 9,729 (16,726) | 3,362 / 2,652 / 3,637 | 3,266 (7,136) |
  | *k* = 30 | 7,577 (12,674) | 3,362 / 2,914 / 3,356 | 3,260 (6,642) |

  Voxels on the 3 mm model's grid. Cysts are about as common in the queue's first scans as in the random orders'
  (4 of 10 against 4–6). The 11 bad test scans are also the large-tumor scans: median tumor 596 ml (mean 598) against
  30 ml (mean 73) for the other 69. So the queue's early lead on the bad test scans (+0.071 at *k* = 10), which is gone
  with the tumor left out, fits the model learning from the queue's large-tumor scans that the whole tumor counts as
  kidney: our label definition, as foreseen in docs/g3_plan.md ("Label definition"). Descriptive; it does not
  separate the definition from other features of large-tumor scans.
- `[decision]` **G3 phase 3: the first ten scans, a pre-specified follow-up** (written before any phase 3 run;
  details in docs/g3_plan.md, "Phase 3"). Not a new locked test: the test set already drew the phase 2 curves, and
  the results above are known.
  - Runs (30, the phase 2 setting unchanged: 2,500 steps, learning rate 0.001, no new tuning): *k* = 1, 2, 3, 5 in
    queue order with training seeds 42, 43, 44 and in the three random orders (24 runs); the queue with seeds 43 and
    44 at *k* = 10, 20, 30 (6 runs). Each model predicts the 20 development and 80 test scans. About 14 h.
  - **Primary number:** test set, kidney + tumor + cyst, the mean over *k* = 1, 2, 3, 5, 10 of (queue's three runs −
    the three random orders' runs), with a 95 % interval from a two-stage bootstrap over test scans and, within each
    arm and *k*, over its three runs (2,000 resamples, seed 42). Always reported with the same number with the tumor
    left out; a lead that is only there with the tumor counts as the label definition, not as better error fixing.
  - Secondary: each *k*; the bad test scans; the development set; the spread of the queue's seeds next to the random
    orders' at *k* = 10, 20, 30; forgetting. Overfitting at *k* = 1 (many passes over one scan) is reported as a
    limitation: Dice against the original model and the share of test scans that get worse.
- `[decision]` **G3 phase 3 dropped, before any run** (Frederik, the same day). Phase 3 was optional (task C), and
  Frederik chose not to spend another 14 h of training on the PC. Nothing of phase 3 was trained or evaluated.
  - Its code from `f26c5ee` was removed again: the `phase3` section of `configs/g3_kits.yaml`,
    `finetune.phase3_runs`, the `phase3` stage of `scripts/g3_run.py`, `scripts/g3_phase3.py` and
    `g3_analysis.arm_difference_with_ci`. The run code and the config are as they were for phase 2, and
    `frederik/g3_start.ps1` starts the curves stage by default again, as before.
  - The design stays in docs/g3_plan.md, "Phase 3", as written, marked as dropped. The optional random seeds 45 and
    46 (2026-10-27) were not run either.
  - Two limitations stay in the report. There are no points below *k* = 10, where over 80 % of the gain happens, so
    it is open whether the order matters for the first few corrected scans. The queue has one training seed, so its
    lead on the bad test scans at *k* = 10 (+0.071) is not checked against training noise.
  - G3 is done: phase 2 and task B.
- `[admin]` Pull request [#3](https://github.com/Ottohesten/02830-medical-segmentation/pull/3) from `frederik/g3`
  to `main` opened at `d81a500` (no conflicts with `main`). Its description lists the changes to shared code and why,
  what is not changed (`uv.lock`, `pyproject.toml`, locked results, no data) and the test result.

---

## 2026-11-02: missed-errors step 1, setup and input checks

- `[admin]` Read "Where we are", task rules, overview, CONTRIBUTING and relevant README instructions.
  `git pull --ff-only` on main was already up to date (`0fe9216`); created `otto/missed-errors` before writing.
  Step 1 is complete; step 2 has not started. No direct messages to group members were sent.
- `[result]` Offline `uv sync --locked` checked **133 packages** without dependency changes/downloads.
  Shared `uv run --locked --offline pytest`: **123 passed, 36 skipped, 8 warnings in 3.32 s**; skips need
  prepared study data or Chrome, warnings are existing synthetic constant-input correlations.
  Command/result record: `results/kits_missed_errors/setup_tests.txt`.
- `[result]` Local setup audit found **100 CT scans, 100 label maps and 600 saved prediction/heatmap files**
  (**349,419,984 prediction bytes**); all **800** canonical header geometries match their CT.
  Saved `dice.csv`/`scores.csv` cover all 100 IDs, and `g1_scores_clean_dev.csv`/`g1_scores_clean_test.csv`
  cover the original **20/80** IDs, without duplicates. `results/kits_missed_errors/{setup_audit.json,
  setup_inventory.csv}`. Presence/header validation does not establish full payload integrity or archive origin.
- `[result]` Saved SHA-256 fingerprints for **600** maps and **61** locked result files; all result hashes
  stayed unchanged during the audit. `results/kits_missed_errors/{setup_inventory.csv,
  setup_locked_results_sha256.json}`. No downloads, inference, new scores/Dice/ranking evaluation, label-voxel
  reading or G3-pool access. No shared code changed.
- `[admin]` Setup machine: **AMD Ryzen 5 7500F**, Linux **7.3.1-1-cachyos**, Python **3.12.15**,
  torch **2.2.2+cu121**, CUDA build **12.1**, NumPy **1.26.4**; CPU-only audit, seed **42**.
  GPU/driver query unavailable in this session; no GPU used. `results/kits_missed_errors/setup_machine.json`
  records baseline commit `0fe9216`, working-tree state and exact source-config/lock hashes.
- `[decision]` Use all 100 kits100 cases as development data for this follow-up, retaining original G1 split
  labels for traceability. Step 1 reads the original selection config only; add an independent analysis config
  with explicit read-only sources before step 2 outputs. Setup evidence stays in `results/kits_missed_errors/`.
- `[dropped]` GPU-specific environment work is deferred for step 1 because the setup audit needs only CPU.
  Reuse the saved predictions and shared lock; new kits100 inference is prohibited. No detector ideas tested yet.
- `[decision]` Fresh scans remain reserved for the one joint evaluation already locked on 2026-10-21
  (`far_disagree_per_volume` vs. locked G1). Before opening the G3 pool, lock our one or two checks and
  criteria, tell Bjørn and coordinate model-output reuse with Frederik; latest 2026-11-18.
- `[idea]` Next (step 2): list Dice < 0.83 cases outside the top 20% of the exploratory 100-case locked-score
  queue; keep score/rank/error descriptions in a reusable table and inspect several slices per miss.
  A single `show_case.py` slice may hide the missed structure. First-results target remains 2026-11-04.
- `[admin]` Updated task step 1, decisions and "Where we are", plus overview status/next steps. Corrected the
  overview's stale fresh-score choice to the existing 2026-10-21 lock; no scientific lock changed.
  Step 1 was committed as `3f9b975` and pushed to `origin/otto/missed-errors`, with upstream tracking set.
- `[admin]` Opened [draft PR #2](https://github.com/Ottohesten/02830-medical-segmentation/pull/2) into main
  for the ongoing task. The app's GitHub integration returned 403 (insufficient integration access), so the
  local authenticated `gh pr create` was used successfully. No merge or direct group message; group review
  remains required before merging. Updated "Where we are" with the verified publication status.

## 2026-11-02: missed-errors step 2, exploratory inspection

- `[admin]` Resumed from "Where we are" on `otto/missed-errors`; pull was up to date and offline sync checked
  133 packages. Use the existing saved inputs. No shared `src/segreview/` code or G3-pool files are changed/read.
- `[decision]` `configs/kits_missed_errors.yaml` fixes the inspection: pool the same seed-42 kits100 cohort,
  sort saved `model_diff_mean_region` descending, break exact ties by case ID ascending, inspect Dice < 0.83
  cases outside ceil(20% × N). Original G1 split labels remain descriptive metadata. All results are exploratory.
- `[experiment]` Added isolated `scripts/inspect_missed_errors.py` and synthetic tests. It checks cohort/join
  coverage, source/output separation and saved Dice; saves multiple axial error peaks plus a coronal view.
  GT is used to select/describe errors only, never to order score ties or create a detector. The original
  `show_case.py` couples source/output names, so this task uses separate read/write configs without shared edits.
- `[decision]` Characterize missed voxels by GT kidney/tumor/cyst label, saved p <= 0.10, location outside the
  existing 5 mm uncertainty region, and recovery by the 6 mm mask. These are descriptive error diagnostics,
  not new queue scores. Saved probabilities are quantized to 1/255; saved zeros are not proof of exact
  zero probability before quantization. Inspect one case for timing before processing the remaining misses;
  each command is capped at 30 minutes, with permission required before any longer run.
- `[result]` Pooled exploratory queue: **100 cases**, **15** with Dice < 0.83, **11** in the first **20**,
  **9** nonbad cases in that budget, **4** missed bad cases. No tie at the boundary. Misses: **case_00236,
  rank 23, Dice 0.8023; case_00406, 42, 0.8004; case_00040, 46, 0.6607; case_00184, 56, 0.8176**.
  `results/kits_missed_errors/{exploratory_queue.csv,exploratory_missed_cases.csv,
  exploratory_queue_summary.json}`. Original split labels retained; this is not the locked 80-case G1 result.
- `[result]` Assistant visually inspected all **4** CT/mask/probability/entropy montages (**19** selected
  axial/coronal views). case_00236: partly excluded large tumor and kidney tissue; case_00406: almost entire
  protruding tumor absent from both masks (**99.2%** of GT tumor omitted); case_00040: pelvic kidney absent
  from both reviewed masks; case_00184: multiple omitted tumor/cyst regions (**42.1% / 77.2%** of those GT
  labels), with 6 mm Dice **0.8547** despite remaining omissions. Otto's own review not recorded.
  `results/kits_missed_errors/{exploratory_missed_review.csv,exploratory_review.md,figures/}`.
- `[result]` Within each miss, **98.5–99.9%** of wrong voxels are omissions. Among its missed organ voxels,
  **59.6–89.1%** have saved p <= 0.10 and **48.8–86.8%** lie outside the existing 5 mm uncertainty region;
  the 6 mm mask covers only **2.0–26.8%**. These descriptive measurements support confident shared errors;
  low rank alone is insufficient evidence. Saved zeros are quantized. `results/kits_missed_errors/
  {exploratory_error_diagnostics.csv,exploratory_inspection_summary.json}`.
- `[result]` The severe task example case_00516 is already **rank 3**, saved Dice **0.0027**, in the pooled
  queue, so it is not a miss under this budget. `results/kits_missed_errors/exploratory_queue.csv`.
- `[experiment]` First-case timing: **3.92 s**; remaining cases **5.43 / 14.71 / 9.63 s**;
  sum of case processing **33.69 s**. CPU AMD Ryzen 5 7500F, Linux 7.3.1-1-cachyos, Python 3.12.15,
  torch 2.2.2+cu121 / CUDA build 12.1, 6 threads, seed 42, no GPU used. Exact input/config/code hashes,
  baseline `8b59d58`, working-tree state, selected slices and timings:
  `results/kits_missed_errors/{exploratory_images_machine.json,exploratory_inspection_evidence.json}`.
- `[result]` Verification passed: **100 queue rows**, exact four-case diagnostic/review coverage, saved
  3 mm/6 mm Dice reproduced within rounding, valid figure/input/code/config hashes and **61 locked result
  files / 600 source maps unchanged**. No inference, new ranking score, combinations or fresh-pool access.
  `results/kits_missed_errors/exploratory_verification.json`.
- `[result]` Complete suite: **139 passed, 36 skipped, 8 existing constant-input warnings, 2.99 s**,
  including **16** new synthetic checks for tie/budget selection, invalid data, diagnostics, slice selection
  and source/output isolation. `results/kits_missed_errors/exploratory_tests.txt`.
- `[dropped]` Single-maximal-organ-slice inspection as the only visual check: it can hide the pelvic kidney
  while showing the other kidney correctly. Replaced with label-specific error peaks and a coronal view.
- `[idea]` Step 3: first reuse missing-side/per-side size information, then try per-kidney shape deficits.
  Measure false alarms on all 100 cases, allowing for normal kidney concavity and entirely missing masses
  with plausible remaining contours. CT-intensity checks remain a later option if needed. These are hypotheses;
  no new detector is established by reviewing four misses. First detector results targeted for 2026-11-04.
- `[admin]` Checked step 2 and updated task/decisions/"Where we are", overview and README. No shared-code
  edits or direct group messages; G3-pool coordination/lock remains unchanged. Ready to commit/push on
  `otto/missed-errors` and update draft PR #2; publication outcome follows.
- `[admin]` Automatic approval rejected the first step 2 commit attempt because it included four CT-derived
  PNG montages with mask/probability overlays, citing CONTRIBUTING's data prohibition. The commit/push did
  not run. Removed those images from staging and added a Git ignore rule. They remain local and reproducible
  with the inspection script; only code, small tables/metadata and notes are committed. Updated the README,
  task and review guide to state this. No CT-derived images are published.
- `[admin]` Saved the safe step 2 version as `eaf9ed0` and successfully pushed it to
  `origin/otto/missed-errors`. Updated draft PR #2 title/description to the final inspection scope via local
  `gh`; CT montages remain local/ignored and can be regenerated. Updated "Where we are" with publication
  status and step 3 size/shape checks. No merge or direct group message.

## 2026-11-02: missed-errors step 3, standalone checks

- `[admin]` Read "Where we are", contributing rules and overview. Pull on `otto/missed-errors` was up to
  date; offline sync checked 133 packages. Step 3 uses a separate config/output name (`kits_missed_checks`)
  so completed inspection settings/provenance remain unchanged. No shared `src/segreview/` edits or G3 access.
- `[decision]` Before inspecting new outcomes, fixed the small screen in `configs/kits_missed_checks.yaml`:
  existing missing-side/asymmetry, negative minimum saved side volume, maximum component convex-hull deficit,
  and maximum component compactness deficit. References: locked G1, entropy, total volume, and saved
  `far_disagree_per_volume` / `far_6mm_adds_per_volume`. No GT-based feature inputs, fitted weights or combinations.
- `[decision]` Shape uses the two largest 6-connected predicted components of at least 20 ml (existing
  plausibility threshold). Hull deficit = 1 - occupied voxel volume / convex hull of voxel boxes. Compactness
  deficit = 1 - 36*pi*V^2/A^3, with physical voxel-face area. Empty/only-tiny predictions get deficit 1;
  a single convex component does not imply a missing side. These are component proxies, not anatomical labels.
- `[decision]` Score all 100 development cases before attaching saved Dice. Use unchanged G1 evaluation:
  both bad rules, review/quality AUC, Spearman/partial rho, 2,000 case resamples, 95% CIs, seed 42,
  paired differences against locked G1. At top 20%, report expected finds/false alarms and each original
  miss's average tied rank/inclusion probability. Multiple exploratory comparisons are not fresh-test evidence;
  no multiplicity adjustment or candidate lock is claimed at this stage.
- `[experiment]` Added an isolated script and synthetic geometry/tie/source-protection tests. Benchmark
  small/median/large image grids plus a synthetic evaluation before real extraction/evaluation. Twofold
  runtime safety factor and 1,800 s stage caps; ask before a projected longer run. No model inference,
  data download, CT-derived plots or probability/mask files will be written.
- `[experiment]` Timing benchmark passed: three masks took **4.14 s** total and the synthetic evaluation
  **1.47 s**. Voxel-scaled projection with a twofold safety factor: **207.18 s / 3.45 min** for features,
  **117.34 s / 1.96 min** for evaluation; both below the 1,800 s stage cap. No real Dice/GT read by benchmark.
  `results/kits_missed_checks/{exploratory_benchmark_cases.csv,exploratory_runtime_projection.json,
  exploratory_benchmark_machine.json}`. All **15** new synthetic tests passed before the benchmark.
- `[result]` GT-free feature extraction finished in **84.10 s**, with **100 case rows / 195 retained
  component rows**. Loaded mask volumes match saved source volumes; all shape scores are finite/in [0, 1].
  No Dice columns or label maps were used. `results/kits_missed_checks/{exploratory_features.csv,
  exploratory_components.csv,exploratory_feature_inputs.csv,exploratory_features_machine.json}`.
  Starting the fixed evaluation from these saved features; the original inspection config is unchanged.
- `[result]` Fixed evaluation finished in **50.30 s**. At the 20-case budget, expected bad / false alarms /
  original misses included: locked **11 / 9 / 0**; entropy **13 / 7 / 2**; total volume **3 / 17 / 2**;
  missing-side **4.17 / 15.83 / 1.50**; asymmetry **6 / 14 / 2**; minimum-side size **4 / 16 / 2**;
  hull **9 / 11 / 1**; compactness **7 / 13 / 0**; far disagreement **12 / 8 / 1**; far 6 mm additions
  **12 / 8 / 2**. Ties are expected random orders, not arbitrary case-ID choices.
  `results/kits_missed_checks/{exploratory_budget.csv,exploratory_miss_ranks.csv}`.
- `[result]` Missing-side flag: **4 actual alerts, 2 bad / 2 nonbad**: case_00040 (Dice **0.6607**),
  case_00516 (**0.0027**), false alarms case_00293 (**0.9475**) and case_00563 (**0.8779**). Remaining
  top-20 slots are random among 96 unflagged cases; the 1.50 expected original misses includes 0.50 by chance.
  Pelvic case fair rank **46 → 3**. `results/kits_missed_checks/exploratory_flag_cases.csv`.
- `[result]` Hull ranks: case_00236 **23 → 9**, case_00406 **42 → 21** (still outside budget),
  case_00184 **56 → 36**, case_00040 **46 → 95**. Threshold review-AUC locked **0.8170**, hull **0.7543**,
  difference **-0.0627 [-0.1905, 0.0556]** (95% paired case-bootstrap CI). Worst10 locked **0.8550**,
  hull **0.7500**, difference **-0.1050 [-0.2857, 0.0543]**. Hull is not established as superior.
  `results/kits_missed_checks/{exploratory_metrics.csv,exploratory_paired_vs_locked.csv}`.
- `[result]` Existing far-disagreement threshold review-AUC **0.8577**, difference to locked
  **+0.0407 [0.0000, 0.0967]**; the lower CI bound is exactly zero, not above zero. Worst10 **0.8870**,
  difference **+0.0320 [-0.0100, 0.0775]**. This remains exploratory; the 2026-10-21 fresh-pool lock is
  unchanged. Both bad rules, quality-AUC, Spearman/partial rho and paired intervals are retained for all methods.
- `[decision]` Shortlist missing-side flag and hull deficit for step 4 combinations with locked G1: they
  promote different misses and are GT-free, but neither replaces G1 alone. Keep asymmetry, entropy and
  directional disagreement as existing controls. No combinations, fresh-test score selection or new lock yet.
- `[dropped]` Deprioritize the current voxel-face compactness queue: **7 bad / 13 false alarms**, no original
  miss in top 20, threshold AUC **0.6623**. Deprioritize minimum-side volume as the main queue:
  **4 bad / 16 false alarms**, AUC **0.4497**. Save these results rather than tune many variants before
  2026-11-04; this does not disprove all compactness/size ideas. CT-intensity/alternative shape estimators
  remain options if the simple combinations fail. Task section 6 records the same dated reasons.
- `[result]` Verification passed: **100 cases / 195 components / 24 metric rows / 36 paired rows /
  2,424 curve rows / 40 target-rank rows**. Independent average-rank AUC identities and curve areas match,
  fair budget/false-alarm sums and component maxima/volumes match, and all code/config/input hashes match
  their stages. **61 locked results / 600 prediction maps** and step 2's config remain unchanged.
  `results/kits_missed_checks/exploratory_verification.json`. No CT/GT-label voxels, inference or fresh pool.
- `[result]` Full suite: **154 passed, 36 skipped, 8 existing constant-input warnings, 3.08 s**, including
  **15** new geometry/tie/source-isolation tests. `results/kits_missed_checks/exploratory_tests.txt`.
- `[admin]` Machine: AMD Ryzen 5 7500F, Linux 7.3.1-1-cachyos, Python 3.12.15, torch 2.2.2+cu121 /
  CUDA build 12.1, NumPy 1.26.4, SciPy 1.17.1, 6 threads, seed 42, CPU only. Exact config/code/input hashes,
  baseline `e9e63dc`, dirty state and stage runtimes in `results/kits_missed_checks/exploratory_*_machine.json`;
  config snapshot `run_config.yaml`. Only aggregate tables/metadata are written; no CT-derived images.
- `[admin]` Checked step 3 and updated task/decisions/"Where we are", overview and README. Readable
  interpretation and false-alarm case lists: `results/kits_missed_checks/{exploratory_checks_summary.md,
  exploratory_false_alarm_cases.csv,exploratory_key_results.json}`. Ready for commit/push and PR #2 update;
  publication outcome follows. No shared-code edits or direct group messages.
- `[admin]` Step 3 committed as `4f00ca0` and successfully pushed to `origin/otto/missed-errors`.
  Updated draft PR #2 title/description through the local authenticated GitHub client to cover the final
  standalone screen, its limitations and the next combination step. Updated "Where we are" with confirmed
  publication. No merge or direct group message; group review remains required before merging.

## 2026-11-02: missed-errors step 4, fixed rank combinations

- `[admin]` Resumed from "Where we are", contributing rules and overview on `otto/missed-errors`.
  Pull was up to date (`29de99a`); offline sync checked 133 packages. This step reuses committed aggregate
  features only; no scans/maps, inference, downloads, shared-code edits or G3-pool access.
- `[decision]` Before new outcome evaluation, fixed six combinations in `configs/kits_missed_combinations.yaml`:
  G1 + missing-side, G1 + hull, G1 + both; each with the existing `mean_rank` and `max_rank` rules.
  Eight standalone controls include G1, entropy, volume, the two checks, asymmetry and both saved far scores.
  Primary comparison: threshold review-AUC vs. locked G1. Entropy/far-disagreement are secondary references.
- `[decision]` No fitted weights or threshold/budget changes. Mean rank requires broadly suspicious scores;
  max rank lets one high score promote a case. Preserve exact ties on the mathematical rank lattice after
  calling the unchanged G1 combiner, so floating-point roundoff cannot decide a case's place. Evaluation
  resamples the fixed full-cohort scores, matching the existing G1 procedure; no refitting within bootstrap.
- `[decision]` One provisional development recommendation at most: higher threshold review-AUC and no lower
  expected bad capture in the first 20 than G1; choose highest review-AUC, then quality-AUC, then config order
  (numerical tolerance 1e-12). Report all six outcomes and every gained/lost bad/nonbad inclusion. Selection
  uses all 100 cases, not only the four misses. This is not a fresh-test lock or multiplicity-adjusted evidence.
- `[experiment]` Isolated `scripts/combine_missed_errors.py` reuses the unchanged G1 engine and step 3 helper
  functions. Added synthetic checks for exact ties, GT exclusion, selection and lost-case accounting.
  Benchmark a synthetic full-width comparison before evaluation; twofold runtime safety factor and a 1,800 s
  cap. Scores are saved before attaching real Dice. Results go to `results/kits_missed_combinations/`.
- `[experiment]` All **13** new synthetic tests passed. Synthetic evaluation took **1.80 s**;
  projected full evaluation **143.77 s / 2.40 min**, including a twofold safety factor, below the
  1,800 s cap. `results/kits_missed_combinations/{exploratory_runtime_projection.json,
  exploratory_benchmark_machine.json,run_config.yaml}`. Starting the fixed real comparison without
  changing candidates, thresholds or the selection rule.
- `[result]` Fixed aggregate-only comparison finished in **65.14 s**. Threshold review-AUC / bad / false
  alarms in first 20: G1 **0.8170 / 11 / 9**; missing-mean **0.8237 / 11 / 9**; missing-max
  **0.8110 / 11 / 9**; hull-mean **0.8277 / 11 / 9**; hull-max **0.8190 / 10 / 10**;
  both-mean **0.8470 / 11 / 9**; both-max **0.8397 / 11 / 9**. No combination increases top-20 bad
  capture; all six threshold difference CIs vs. G1 include zero.
  `results/kits_missed_combinations/{exploratory_metrics.csv,exploratory_budget.csv,exploratory_paired.csv}`.
- `[decision]` The rule fixed before evaluation selects **g1_missing_hull_mean** provisionally.
  Threshold AUC difference to G1 **+0.0300 [-0.0320, 0.0864]**; worst10 **0.8690 vs. 0.8550**,
  difference **+0.0140 [-0.0685, 0.0883]** (95% paired case-bootstrap CIs). This is not established
  superiority or a fresh-test lock. All alternatives remain saved; no weights/criteria changed.
  `results/kits_missed_combinations/exploratory_recommendation.json`.
- `[result]` Selected top-20 changes: gains case_00236 (**Dice 0.8023, rank 23 → 9**), loses
  case_00582 (**Dice 0.4605, rank 17 → 45**), and swaps **7 nonbad cases for 7 others**. More original
  misses caught does not imply net benefit. Simulated mean Dice after 20 perfect corrections is
  **0.92248 vs. G1 0.92554** (worse). Full quality-AUC **0.95398 vs. 0.95242**, difference
  **+0.00157 [-0.00188, 0.00439]**. `results/kits_missed_combinations/{exploratory_selected_changes.csv,
  exploratory_queue_changes.csv,exploratory_tradeoffs.csv,exploratory_curves.csv}`.
- `[result]` Selected original misses: case_00040 **46 → 43**, case_00184 **56 → 45**, case_00236
  **23 → 9**, case_00406 **42 → 27**. Both-max captures case_00040 and case_00236 but displaces
  case_00426 and case_00582 (two new bad / two lost), still no top-20 gain. Earlier missing-side false
  alerts case_00293/case_00563 are selected ranks **31 / 26**, outside budget; no extra CT review performed.
- `[result]` Descriptive first-10 capture: selected **9/15 vs. G1 5/15**, with both **11/15** after 20.
  This was not a new endpoint/selection rule. Threshold AUC difference vs. entropy
  **+0.0060 [-0.0764, 0.0921]**, vs. existing far disagreement **-0.0107 [-0.0800, 0.0440]**;
  no superiority established. Full curves and all three-reference paired results are retained.
- `[dropped]` G1+hull maximum as the fresh candidate: it fails the fixed capture gate (10 bad cases vs.
  G1's 11). Do not switch to first-10/worst10 after seeing results or fit example-specific weights to hide
  the severe displaced error. Keep the provisional mean-of-three candidate and all limitations visible;
  any later change must be dated before fresh data. Task section 6 records the same reasons.
- `[result]` Audit passed: **100 cases / 6 combinations / 32 metric rows / 132 paired rows /
  3,232 curve rows / 56 target-rank rows / 600 case-change rows**. Independent rank-lattice/AUC/curve
  checks, standalone control metrics/CIs, fair budget/displacement totals and the fixed selection rule
  reproduce exactly. **61 locked results / 600 source maps / 23 earlier-stage output fingerprints**
  unchanged (map checks are compressed-file hashes only; no image/label voxels loaded).
  `results/kits_missed_combinations/exploratory_verification.json`.
- `[result]` Full suite: **167 passed, 36 skipped, 8 existing warnings, 2.69 s**, including **13** new
  tests. `results/kits_missed_combinations/exploratory_tests.txt`. CPU AMD Ryzen 5 7500F, Linux
  7.3.1-1-cachyos, Python 3.12.15, torch 2.2.2+cu121 / CUDA build 12.1, NumPy 1.26.4, SciPy 1.17.1,
  6 threads, seed 42, no GPU. Benchmark **1.86 s**; metadata records baseline `29de99a`, dirty state,
  config/code/input hashes and runtime. `exploratory_{benchmark,evaluate}_machine.json`, `run_config.yaml`.
- `[admin]` Checked step 4 and updated task/decisions/"Where we are", overview and README. Summary:
  `results/kits_missed_combinations/exploratory_combination_summary.md`; key results and exact selected
  changes saved alongside it. Next: prospective lock preparation and Bjørn/Frederik coordination for one
  joint fresh evaluation by 2026-11-18. No pool access, new lock, shared-code edits or direct group message.
  Step 4 is ready for commit/push and draft PR #2 update; publication outcome follows.
- `[admin]` Step 4 committed as `7648905` and successfully pushed to `origin/otto/missed-errors`.
  Updated draft PR #2 through the local GitHub client to describe the final six-combination comparison,
  lack of established superiority/top-20 gain and the severe displaced case. Updated "Where we are" with
  confirmed publication and step 5 preparation. No fresh pool, merge or direct group message.

## 2026-11-02: missed-errors step 5, prospective lock preparation

- `[admin]` Read "Where we are", overview and contributing rules. Pull on `otto/missed-errors` was up to
  date (`a9bf46b`); offline sync checked 133 packages. Fresh outputs are absent from local prediction folders;
  the expected `configs/g3_kits.yaml` was not found on `frederik/g3` through the connected GitHub tool.
  No fresh outcomes were read. Otto will check Bjørn/Frederik coordination and file location and return.
- `[decision]` Exact prospective recipe: `docs/missed_errors_fresh_protocol.md` and
  `configs/kits_missed_fresh.yaml`. One selected combination (`g1_missing_hull_mean`) vs. locked G1;
  preserve the existing 2026-10-21 far-score comparison in the same single outcome stage. For each named
  comparison: threshold review-AUC, 2,000 paired case resamples, seed 42, 95% CI lower bound above zero
  (1e-12 numerical-zero tolerance). These are two per-comparison tests with unadjusted CIs, not a familywise
  5% claim. Report both outcomes, including null results; no extra fresh candidates or fitted weights.
- `[decision]` Prespecify quality/capture/false alarms after ceil(20% × N), paired CIs and all gained/lost
  cases with continuous Dice. A primary AUC gain with worse top-20 quality is a tradeoff, not overall workflow
  superiority. Keep worst10, quality-AUC and Spearman as secondary. No new severity threshold selected.
- `[decision]` Preserve the originally agreed next 100 seed-42 cases, including case_00183/case_00002,
  already used in G3's earlier feasibility smoke test (`docs/g3_plan.md`). Disclose that prior exposure;
  do not replace cases after seeing their earlier GT/feasibility use. Holdout means unused for this ranking
  development question, not never seen by every G3 activity. Require original baseline weights, not fine-tuned maps.
- `[decision]` Checked the [official KiTS23 data description](https://kits-challenge.org/kits23/): its
  patient-based cohort uses each case's most recent preoperative CT. Treating distinct case IDs as independent
  units follows that description and the G1 protocol; this is an inference, not an independent identity audit.
  Resolve any contrary patient/overlap information before fresh outcome access. Recorded this in the protocol.
- `[experiment]` Added isolated `scripts/fresh_missed_errors.py` with deterministic freezing, a real
  coordination/data preflight, GT-free scoring, old-data reproduction/timing and an exclusive one-time
  outcome stage for both comparisons. No shared source edits. Synthetic tests cover pool isolation,
  missing coordination, checkpoint/header mismatch, GT-free scoring, primary criteria, quality and reopening.
- `[result]` Initial unpublished lock written **2026-11-02 04:46:58 Europe/Copenhagen**: **100 IDs, draw positions
  101–200, zero kits100 overlap, 19 scientific-file fingerprints, 2 checkpoint hashes**.
  Archived at `results/kits_missed_fresh/prepublication_draft/{lock.json,run_config.yaml}`; the cohort is
  unchanged in the parent folder. The two earlier smoke cases are
  explicitly identified. No new joint ranking outcomes were accessed before freezing.
- `[result]` **19 new synthetic tests passed**. Full suite **186 passed, 36 skipped, 8 existing warnings,
  3.15 s**; `results/kits_missed_fresh/tests.txt`. Tests cover a full four-case synthetic joint outcome
  stage and refusal to reopen it; this is not real fresh-pool evaluation.
- `[experiment]` Initial old-data benchmark **42.54 s**, cases **case_00574 / case_00563 / case_00135** chosen by
  small/median/large development grids. Reproduced saved GT-free scores and both model Dice within archived
  rounding. Per-grid-voxel scoring **1.53228e-7 s**, Dice I/O/evaluation **2.21358e-8 s**; synthetic metric/
  secondary-bootstrap projection **63.65 s** with safety factor 2. Full fresh stage projection awaits actual
  header sizes and includes Dice I/O, not only bootstrap. `old_benchmark_cases.csv`, `runtime_benchmark.json`,
  `benchmark_machine.json` in `results/kits_missed_fresh/prepublication_draft/`. No fresh arrays read.
- `[result]` Preparation audit passed: frozen cohort/offset/no overlap, exact scientific/config/checkpoint
  hashes, unchanged G1/earlier results, and no fresh input inventory, score table, Dice or outcome marker.
  Preflight is **ready: false**, with no fresh header/voxel reads. `results/kits_missed_fresh/
  {preparation_verification.json,preflight.json}`. Lock state refers to this joint ranking question;
  prior G3 feasibility/GT exposure remains disclosed.
- `[admin]` CPU AMD Ryzen 5 7500F, Linux 7.3.1-1-cachyos, Python 3.12.15, torch 2.2.2+cu121 / CUDA build
  12.1, 6 threads, seed 42, no GPU. Stage machine files record baseline `a9bf46b`, dirty state, lock hash and
  timing; preparation verification records NumPy/SciPy/nibabel versions. No shared source files changed.
- `[admin]` Otto said he will check coordination/output location and return. Keep actual fresh evaluation
  pending; do not fabricate notification or provenance. Prepared `docs/missed_errors_fresh_handoff.md`
  (message draft, not sent) and `handoff_template.json` with input contract/reference hashes. No direct
  group message, fresh data download, inference or >30-minute run was started.
- `[dropped]` Do not replace missing full-pool outputs with two old smoke cases or rerun inference to
  manufacture a final result. Preserve the agreed cohort and reuse Frederik's original maps after handoff.
- `[admin]` Updated task step 5 notes/decisions/"Where we are", overview and README. Steps 1–4 remain
  complete; step 5 stays unchecked because only its lock/preparation is complete. Ready to commit/push
  the protocol, code and small preparation files and update draft PR #2; publication outcome follows.
- `[decision]` Prepublication review found one missing dependency fingerprint: `configs/datasets/kits23.yaml`
  controls organ label definitions. Added its fingerprint before any fresh access; archived the initial draft
  and its timing/audit files rather than hiding the amendment. `prepublication_revision.json` records why.
  Cohort, all scientific settings, code and checkpoint hashes are unchanged; no fresh outcomes opened.
- `[result]` Final lock written **2026-11-02 05:08:09 Europe/Copenhagen**, with **20 file fingerprints
  including 2 baseline checkpoints** and the same 100 cases. SHA-256
  `a0aec5eeba9f2bf0b1ea1324b606b303abf844b6c4ecd6e0daf91e9171132f84`.
  Repeated old-data reproduction under the final lock: **43.39 s**, scoring **1.55355e-7 s/grid voxel**,
  Dice I/O/evaluation **2.33924e-8 s/grid voxel**, metrics/secondary-bootstrap projection **67.76 s** with
  safety factor 2. Final evidence is in `results/kits_missed_fresh/`; preflight remains pending with no
  fresh headers/voxels read. The full duration still depends on actual fresh grid sizes.
- `[result]` Final preparation audit passed: **20 pinned files, 100 disjoint case IDs, 61 unchanged G1
  result files, 600 unchanged saved maps and 43 matching earlier-experiment output hashes**. The 27 small
  text preparation/archive artifacts are fingerprinted in `results/kits_missed_fresh/preparation_verification.json`.
  No real fresh scores, Dice or outcome-stage markers exist. Verified using the existing virtual environment;
  no packages downloaded or changed.
- `[admin]` Preparation committed as **`7703fac`** and successfully pushed to `origin/otto/missed-errors`.
  Updated draft PR #2 to "Develop and lock missed-error ranking checks", including the fixed recipe,
  development tradeoff, tests and pending real coordination/input handoff. "Where we are" now records
  confirmed publication. Step 5 remains unchecked; wait for Otto's coordination/data update before pool access.

## 2026-11-03: missed-errors step 5, pool upload and download preparation

- `[admin]` Read "Where we are", overview and contributing/task rules. `otto/missed-errors` was clean;
  `git pull --ff-only origin otto/missed-errors` was up to date at `a508f37`. Offline locked sync checked
  all 133 packages. No dependencies or shared source files changed.
- `[result]` Otto's uploaded pool maps are at `data/predictions/g3_pool/clean`, rather than `data/g3_pool`.
  Filename/presence audit: **600 files, 283,184,552 bytes**, exactly the **100 frozen IDs × 6 map kinds**,
  no missing/unexpected filenames. **0/100 CTs and 0/100 labels** are local. No map/CT/label headers or
  voxel arrays read, scores calculated or fresh outcomes opened. `results/kits_missed_fresh/
  {upload_inventory.csv,upload_audit.json,upload_audit_machine.json}`. This is not yet geometry/content validation.
- `[admin]` Otto relayed Bjørn's instruction to use Frederik's `g3_pool.zip`, retrieve `configs/g3_pool.yaml`
  from `frederik/g3`, download its scans, and lock the check in the log before opening the pool. Original
  message timestamp was not supplied. The scientific lock was already committed/pushed on 2026-11-02.
  No direct group message was sent by the assistant.
- `[decision]` Retrieved `configs/g3_pool.yaml` unchanged through the GitHub connector, blob
  `5086b7356820b02e5f41a6373fce1c2281366835`, SHA-256
  `2872fd4bb598db2f43ace331f640b122adcfb2635f8b6d50d54478e8dc584e2c`. Seed 42, offset 100 and count 100
  reproduce the frozen pool exactly. The config declares baseline 3 mm/6 mm fold-0 models and no pool
  ranking evaluation; this is a source declaration, not an independent verification of the uploaded maps.
- `[result]` Retrieved upstream `results/g3_kits/prepare_machine.json` as
  `results/kits_missed_fresh/source_prepare_machine.json`: Windows 11, Intel i9-14900K, RTX 4090,
  torch 2.2.2+cu121, Python 3.12.14; reported source `c9f0018` with dirty state, run **2,693 s**.
  It does not include checkpoint hashes. `handoff_sources.json` records exact source links/blob IDs and
  evidence limits. Listed upstream result filenames but did not read pool score or GT-result tables.
- `[result]` Found a branch compatibility issue: local `select_case_ids` ignores `dataset.offset`, unlike
  Frederik's version. Calling it with the retrieved config selects **100 kits100 IDs and 0 frozen pool IDs**.
  `upload_audit.json`. Do not run the generic download command on this branch.
- `[decision]` Added isolated `scripts/prepare_fresh_download.py`. Its offline plan verifies the upstream
  config against the published cohort and lists exactly **200 missing CT/label files** in
  `results/kits_missed_fresh/download_plan.csv`. Its download stage requires the unchanged reviewed plan,
  preserves existing files and the locked case list, and stops between files at the configured 1,800 s cap.
  No inference, new ranking choice, pool replacement or GT evaluation. No CT/label download started.
- `[dropped]` Do not cherry-pick the shared offset implementation just for this download: it changes a pinned
  scientific dependency and touches shared code. The isolated file-transfer helper resolves the compatibility
  issue without altering the scientific lock or requiring a broader source merge.
- `[result]` **7 new logistics tests passed**. Full suite **193 passed, 36 skipped, 8 existing warnings,
  4.10 s**, `results/kits_missed_fresh/upload_tests.txt`. Covers the exact next-draw IDs, offline planning,
  changed settings/cohort rejection, preservation of existing files/list, and the between-file time cap.
  Scientific lock unchanged (`a0aec5eeba9f2bf0b1ea1324b606b303abf844b6c4ecd6e0daf91e9171132f84`);
  all **20 pinned files** verified. Prior preparation evidence remains preserved.
- `[admin]` Requested Otto's approval for the 200-file download, following his standing instruction. File
  sizes and transfer duration are not yet measured; no estimate is presented as an observed result. Finish
  the real handoff/provenance, header checks and full runtime projection before the single joint evaluation.
  Updated task/decisions/"Where we are", overview, handoff draft and README. Step 5 remains unchecked.
- `[admin]` Published the upload audit/config/download helper and plan as **`a67a013`** on
  `origin/otto/missed-errors`; updated draft PR #2 with the current handoff and 193 passing tests.
  Final formatting review normalized the inventory CSV line endings and updated its byte fingerprint;
  data values and the scientific lock are unchanged. Download approval remains pending; no fresh results.

## 2026-11-03: missed-errors step 5, approved CT/label download

- `[admin]` Otto explicitly approved the prepared download ("Lad os hente filerne"). Read "Where we are",
  overview and contributing rules; pull on `otto/missed-errors` was up to date at `105ae54`, offline sync
  checked 133 packages. The reviewed plan still contains exactly 200 missing files and has SHA-256
  `901d98b2ba915d4138b9ca24eb07388a3eda3e51797affe51e0133bf8a4d41cf`.
- `[experiment]` Started the isolated approved download with the unchanged frozen cohort/recipe and no
  inference/evaluation. Command: `scripts/prepare_fresh_download.py --config configs/kits_missed_fresh.yaml
  --pool-config configs/g3_pool.yaml --stage download`. Existing inputs and the source case list are
  preserved; 1,800 s between-file time cap. `results/kits_missed_fresh/download_approval.json` records
  approval, machine, source commit and lock/plan hashes; progress is in `download_run.txt`.
- `[experiment]` The first transfer attempt stopped on a remote connection reset after **195/200 files**.
  Preserved its log as `download_attempt_1.txt` and recorded `download_attempt_1_machine.json` (336.75 s
  since approval when the failure was recorded). Resumed the same reviewed plan for the remaining five
  files; existing files are skipped. An external timeout keeps the retry within the original total
  1,800 s budget. No scientific stage, header/voxel access or analysis choice was involved.
- `[result]` Download completed: **100 CTs + 100 labels, 8,262,473,787 bytes**, exact frozen-plan coverage,
  nonempty files and no remaining planned `.part` files. All 200 compressed files have SHA-256 fingerprints
  in `results/kits_missed_fresh/download_inventory.csv`; `download_verification.json` passed in **6.04 s**.
  These are local byte/presence checks, not server-checksum, file-format or geometry validation.
- `[result]` Retry fetched **5 files in 12.85 s**, preserved **195 complete files**; all 200 were local
  **368 s after approval was recorded**, below the original 1,800 s budget. `download_result.json`,
  `download_download_machine.json`, `download_run.txt` and the preserved first-attempt evidence.
- `[result]` Prepared `handoff_inputs.csv` for the frozen 100 cases; all **600 CT/label/required-model-map
  paths exist**. All **20 scientific fingerprints, 61 locked G1 result files and 600 kits100 model maps**
  remain unchanged. No fresh headers/voxel arrays, scores, Dice or outcome-stage markers were opened/created.
- `[decision]` Keep the existing cohort and approved plan after the connection reset. Drop restarting the
  entire transfer: resuming only five missing files avoids repeat downloads and preserves complete inputs.
  No case-list rewrite, new inference, shared-code merge or scientific amendment was needed.
- `[result]` Full suite **193 passed, 36 skipped, 8 existing warnings, 3.86 s**;
  `results/kits_missed_fresh/download_tests.txt`. CPU AMD Ryzen 5 7500F, Linux 7.3.1-1-cachyos, Python
  3.12.15, torch 2.2.2+cu121; no GPU used, seed 42. Download metadata and verification record the machine,
  baseline `105ae54`, library versions and unchanged plan/lock hashes.
- `[admin]` Updated task/"Where we are", overview and handoff draft. Download substep is complete; step 5
  remains unchecked. Next: complete real baseline provenance/coordination fields, header checks and full
  runtime preflight before scoring and the single joint outcome stage. No direct group message sent.
- `[admin]` Download records/verification and updated notes committed as **`cb72790`** and confirmed pushed
  to `origin/otto/missed-errors`. Draft PR #2 now records all inputs local, the transfer retry, 193 passing
  tests and pending source-provenance/header/runtime preflight. Updated "Where we are" with confirmed
  publication. Data arrays remain ignored/outside Git; step 5 evaluation remains unopened.

## 2026-11-03: missed-errors step 5, source handoff and pending preflight

- `[admin]` Resumed from "Where we are", overview and contributing/task/protocol rules. Pull on
  `otto/missed-errors` was up to date at `cec2b3f`; offline sync checked 133 packages. No new data download,
  inference or shared-source edits. All science files remain frozen.
- `[result]` Verified exact equality of the **model, uncertainty and plausibility** sections between
  kits100 and the retrieved pool config, **100 frozen IDs / 600 existing required input paths**, and all
  **20 scientific fingerprints**. `results/kits_missed_fresh/handoff_provenance_audit.json`. This checks
  intended settings and source identity, not which checkpoint files produced the uploaded predictions.
- `[result]` Rechecked upstream G3 preparation metadata through GitHub: blob
  `516fddba6516e5b1b20d1d178d24e89cf29171f8` is unchanged and still has no checkpoint hashes. Upstream
  `results/g3_pool/` lists only inference times, scores and second-model times. Read filenames/metadata
  only, not the score table or GT results. Updated `handoff_sources.json` to reflect the completed download.
- `[experiment]` Prepared an honest pending handoff at `data/handoffs/kits_missed_fresh.pending.json`
  (ignored by Git), with existing path/metadata links, reported evidence and separate expected hash values.
  Confirmed hashes/dates/prior-ranking status remain null. Ran the unchanged frozen preflight with it:
  **ready: false; no fresh headers/voxel arrays opened**. `preflight.json`, `preflight_run.txt`,
  `preflight_machine.json`; earlier preflight files preserved in `preflight_history/2026-11-02_pending/`.
- `[decision]` Four facts remain pending: exact-check notification to Bjørn, Frederik's baseline-archive
  confirmation, no previous evaluation of these joint ranking questions, and hashes from the original-run
  checkpoint files. Do not substitute matching config filenames or local reference hashes for these facts.
  Preserve the published gate; no scientific recipe amendment, cohort replacement or new inference.
- `[admin]` Asked Otto for actual group replies while completing independent checks. Expanded
  `docs/missed_errors_fresh_handoff.md` with the exact two PowerShell hash commands, expected values,
  pending handoff path and preflight command. This is a draft for Otto; no direct group message sent.
- `[result]` Full suite **193 passed, 36 skipped, 8 existing warnings, 3.20 s**;
  `results/kits_missed_fresh/handoff_tests.txt`. CPU AMD Ryzen 5 7500F, Linux 7.3.1-1-cachyos, Python
  3.12.15, torch 2.2.2+cu121 / CUDA build 12.1, seed 42, no GPU computation. Audit/preflight metadata
  record baseline `cec2b3f`, dirty state, machine and unchanged scientific lock hash.
- `[admin]` Updated task/decisions/"Where we are" and overview. Source-setting checks are complete;
  header validation, full runtime projection, fresh scores and the joint outcome stage remain pending.
  Step 5 stays unchecked. Next: record actual confirmations, rerun preflight, and ask before any projected
  stage above 30 minutes. No fresh ranking results or numerical changes.
- `[admin]` Source-setting audit, honest pending preflight and expanded handoff guide committed as
  **`84aaf8a`** and confirmed pushed to `origin/otto/missed-errors`. Updated draft PR #2 and "Where we are"
  with this publication and the four pending group facts. No header/array access or joint test execution.

## 2026-11-04: missed-errors step 5, supplied checkpoint verification

- `[admin]` Read "Where we are", overview and contributing rules. Pull on `otto/missed-errors` was up to
  date at `4de7c52`; offline locked sync checked 133 packages. Otto reports Frederik supplied the two
  checkpoint files, now local at `models/g3_pool_source_3mm/3mm_checkpoint_final.pth` and
  `models/g3_pool_source_6mm/6mm_checkpoint_final.pth`. No model download or inference performed.
- `[result]` Both supplied checkpoints are **byte-identical by SHA-256 to the locked references**:
  3 mm/task 297 **164,939,235 bytes**; 6 mm/task 298 **164,951,587 bytes**. Exact paths/hashes and machine
  in `results/kits_missed_fresh/source_checkpoint_verification.json`. CPU streaming hash verification
  took **0.48 s**; files were not deserialized or executed. Scientific lock and all 20 pinned files unchanged.
- `[decision]` Keep the supplied paths/names and locked references. No rename, overwrite, new checkpoint
  download or inference is needed. Verified file identity resolves the hash item; it does not itself
  establish that those weights generated the shared pool predictions.
- `[experiment]` Recorded the computed supplied-file hashes and linked verification in the private pending
  handoff. Reran the unchanged frozen preflight: **ready: false, 3 remaining issues** (exact-check
  notification to Bjørn, Frederik confirms baseline archive linkage, no prior joint ranking evaluation).
  No dates or communications invented. Earlier four-issue preflight preserved in
  `results/kits_missed_fresh/preflight_history/2026-11-03_pending/`. No fresh NIfTI headers, voxel arrays,
  scores, Dice or outcome markers opened/created.
- `[result]` Full suite **193 passed, 36 skipped, 8 existing warnings, 3.84 s**;
  `results/kits_missed_fresh/checkpoint_tests.txt`. AMD Ryzen 5 7500F, Linux 7.3.1-1-cachyos, Python
  3.12.15, torch 2.2.2+cu121 / CUDA build 12.1, seed 42, no GPU computation. Metadata record baseline
  `4de7c52`, code/lock hashes, dirty state and machine details.
- `[admin]` Updated task/decisions/"Where we are", overview, handoff sources and message draft to mark the
  hash/upload request complete. Remaining action: record the three actual group facts, rerun header
  preflight and project runtime before the single joint outcome stage. Step 5 remains unchecked. No direct
  group message sent; model weights remain outside Git.
- `[admin]` Checkpoint verification, updated handoff and three-issue preflight committed as **`2304af2`**
  and confirmed pushed to `origin/otto/missed-errors`. Updated draft PR #2 and "Where we are" with the
  two exact hash matches and remaining coordination facts. No fresh header/array access or outcome run.

## 2026-11-04: missed-errors step 5, confirmed handoff and joint fresh test

- `[admin]` Otto relayed Bjørn's explicit reply: Frederik's pool outputs use the original 3 mm/6 mm
  models via `configs/g3_pool.yaml`, not fine-tuned G3 models; the joint ranking test has not run; Bjørn
  has seen and approved the exact locked `g1_missing_hull_mean` check. Recorded on 2026-11-04; original
  message timestamp was not supplied. This is project-lead attestation via Otto, not a direct Frederik
  reply. `results/kits_missed_fresh/coordination_confirmation.json` and the private handoff preserve that
  distinction. All handoff facts are now resolved; no scientific recipe/cohort changes.
- `[result]` Frozen preflight passed for **100 cases / 600 required input files**: canonical CT/GT
  geometry, model-map shapes/affines, uint8 1/255 probability representation and input hashes checked.
  **ready: true**, headers/compressed bytes only; no voxel arrays, scores or fresh outcomes read yet.
  `input_inventory.csv`, `preflight.json`, `preflight_machine.json`; earlier pending stage preserved in
  `preflight_history/2026-11-04_pending/`. All 20 scientific fingerprints remain unchanged.
- `[experiment]` Measured old-data benchmark scaled to **4,864,341,504 grid voxels** across the frozen
  cohort: score projection **1,511.40 s / 25.19 min**, evaluation projection **295.34 s / 4.92 min**, both
  including safety factor **2**, below the per-stage 1,800 s cap. `runtime_projection.json`. Proceed with
  unchanged GT-free scoring, then both locked comparisons in one outcome stage; no new permission needed.
- `[result]` All **100 GT-free scores** are frozen before GT access. Scoring finished in **713.23 s**
  (resource-wrapper wall time), peak resident memory **9,224,491,008 bytes**. `score_machine.json`,
  `score_resources.json`, `score_run.txt`, `scores_provenance.json`; score-table SHA-256
  `2e40f88ea65fde5bd32c2833c361d3ba78acf6678a04a6ef45bd615f0efaae0e`.
- `[result]` Pre-outcome verification passed: exact 100-case coverage, finite scores, no GT columns,
  independently checked mean-rank formula, unchanged lock/input hashes and no prior outcome marker/Dice
  table. `pre_outcome_verification.json`. No fresh GT voxels have been read yet. Proceeding with the
  unchanged one-time joint outcome stage; no new choices or thresholds. Independent aggregate-only
  verification will check rank-AUC identities, curve areas, fixed-budget totals and queue changes.
- `[result]` One joint outcome stage completed for **100 cases / 10 bad (Dice < 0.83)**, with
  **2,000/2,000** finite primary resamples. Threshold-bad and worst10 identify exactly the same cases here.
  Primary review-AUC: G1 **0.9210**, selected combination **0.9070**, difference **-0.0140 [-0.0900,
  0.0429]**; far disagreement **0.9360**, difference **+0.0150 [-0.0100, 0.0500]**. Neither primary
  improvement criterion is met. These are named per-comparison 95% CIs, with no familywise claim.
  `evaluation_completed.json`, `metrics.csv`, `paired.csv` in `results/kits_missed_fresh/`.
- `[result]` Prespecified first-20 budget: G1/combination/far capture **9 / 9 / 10 of 10 bad cases**, with
  **11 / 11 / 10 false alarms**. Combination gains case_00527 (**Dice 0.778522, rank 23 → 11**) but loses
  case_00560 (**0.777604, rank 4 → 39**); far ranks them **11 / 9** and loses no bad case. Nonbad changes
  and fair tie probabilities are saved. `budget_statistics.csv`, `queue_changes.csv`, `tradeoffs.csv`,
  `far_queue_changes.csv`, `far_tradeoffs.csv`, `case_rankings.csv`. Far case diagnostics were exported
  from the saved fixed scores/Dice for the already prespecified comparison, with no extra outcome opening.
- `[result]` Secondary combination quality-AUC **0.957772 vs G1 0.956697**, difference **+0.001075
  [0.000079, 0.001878]**; Spearman rho **-0.706779 vs -0.524740**, difference **-0.182039
  [-0.290077, -0.089880]**. These unadjusted prespecified signals do not replace the primary criterion.
  Simulated mean Dice after 20: combination **0.932528 vs 0.931545**, difference **+0.000983 [-0.002274,
  0.005166]**; far **0.932524**, difference **+0.000978 [-0.001145, 0.004858]**. No actual human-time or
  correction-performance claim. Full interpretation: `results/kits_missed_fresh/fresh_summary.md`.
- `[result]` Outcome-stage wall time **168.11 s**, peak resident memory **2,744,385,536 bytes**.
  Score/evaluate metadata and resource logs record AMD Ryzen 5 7500F, Linux 7.3.1-1-cachyos, Python
  3.12.15, torch 2.2.2+cu121 / CUDA build 12.1, 6 threads, seed 42, no GPU computation; baseline `d7bea17`
  and dirty state. Both stages completed below 30 minutes. Config and all scientific hashes unchanged.
- `[result]` Independent saved-aggregate audit passed: **100 cases / 14 metric rows / 16 paired rows /
  1,414 curve rows**, rank-AUC/curve/budget identities, both locked decisions, frozen-before-GT order and
  queue changes. No fresh GT arrays reopened. All **20 science fingerprints / 61 locked G1 result files /
  600 kits100 saved maps** unchanged. `fresh_verification.json`. Full suite **193 passed, 36 skipped,
  8 existing warnings, 4.24 s**, `fresh_tests.txt`.
- `[decision]` Report both null primary findings and retain G1 as the project's locked reference. Preserve
  the secondary quality/rho nuance without changing the primary outcome. Drop further score/weight tuning,
  case replacement, sample extension or pool reopening to obtain a positive result. The practical next
  work is the step 6 figure, short summary and group presentation using saved aggregates.
- `[admin]` Marked step 5 complete and updated task/decisions/"Where we are", overview and confirmed
  handoff guide. All raw outcomes and score/provenance/guard files are preserved. Step 6 remains open;
  publication outcome follows. No direct group message sent.
- `[admin]` Completed joint test and final step 5 notes committed as **`402dd91`** and confirmed pushed
  to `origin/otto/missed-errors`. Draft PR #2 is now titled "Evaluate missed-error checks on 100 fresh
  scans" and reports both primary null findings, the descriptive budget result and secondary nuance.

## 2026-11-04: missed-errors step 6, report materials and presentation preparation

- `[decision]` Use one two-panel figure: paired primary intervals alongside all three fixed-budget
  captures. Drop a budget-only figure because it would hide the uncertainty around the far score's 10/10
  point. Keep the secondary quality-AUC nuance in the caption/summary rather than change the primary claim.
- `[experiment]` Added `scripts/plot_missed_fresh.py`, which reads only verified saved aggregate tables,
  binds config/lock/source hashes, and uses the two locked decisions. No CT/model/GT arrays or new metrics.
  Exported PDF/PNG plus `figure_source_data.csv` in `results/kits_missed_fresh/report/`. Generation
  **0.56 s**, Matplotlib **3.11.2**, CPU, seed 42; `figure_machine.json` records Linux 7.3.1-1-cachyos,
  Python 3.12.15, torch 2.2.2+cu121, baseline `402dd91`, dirty state and all code/config/input/output hashes.
- `[result]` Figure verification passed: **1-page PDF**, extracted numeric labels, **2220×1110 PNG**
  visually inspected by the assistant, plotted values match verified primary/budget tables. All frozen
  outcome hashes and scientific lock unchanged. `report_verification.json`; no repeated fresh evaluation.
- `[result]` **3 new source-binding tests passed**, covering primary-rule/locked-method selection, changed
  verified data and a missing primary interval. Full suite **196 passed, 36 skipped, 8 existing warnings,
  3.43 s**, `results/kits_missed_fresh/report/report_tests.txt`. Updated README with the regeneration command.
- `[admin]` Caption, eight-line summary and five-minute speaking/exam guide are ready in the report folder;
  figure/summary are also linked in task section 5. Written step 6 materials are complete; the checkbox
  remains open until Otto actually presents to the group. No group message or presentation was performed
  by the assistant. Next: present the figure, explain the primary/secondary distinction and log group feedback.
- `[result]` 1/8 — Four threshold-bad cases outside the original first-20 queue motivated GT-free missing-side and hull checks on 100 development scans.
- `[result]` 2/8 — Six fixed combinations were compared; mean ranks of G1 + missing-side + hull were locked before one joint fresh test with the far-disagreement question.
- `[result]` 3/8 — On the next 100 seeded scans, 10 are below Dice 0.83: G1 review-AUC is 0.921; the combination is 0.907, difference -0.014 (95% paired CI [-0.090, 0.043]).
- `[result]` 4/8 — Far disagreement reaches 0.936, difference +0.015 [-0.010, 0.050]; neither candidate meets the predeclared primary improvement criterion.
- `[result]` 5/8 — At 20 reviews, G1/combination/far find 9/9/10 bad cases, with 11/11/10 false alarms; the two bad rules identify the same 10 cases here.
- `[result]` 6/8 — The combination promotes case_00527 (Dice 0.778522, rank 23 → 11) but displaces case_00560 (0.777604, rank 4 → 39); raw counts alone hide this swap.
- `[result]` 7/8 — Its secondary quality-AUC gain is +0.001075 [0.000079, 0.001878], unadjusted; this broader quality signal does not replace the primary result or measure human effort.
- `[result]` 8/8 — All scores preceded GT and both questions were evaluated once; preserve G1 and the complete fresh results, with the disclosed prior G3 smoke exposure, without tuning on this pool.
- `[admin]` Written report materials, plotting code/tests and final notes committed as **`3584a1b`** and
  confirmed pushed to `origin/otto/missed-errors`; draft PR #2 updated. "Where we are" records completed
  step 5 and ready step 6 materials. Only Otto's actual group presentation/feedback remains. No merge or
  direct group message; group code review remains required before merging.

## Open questions (update when answered, with the date)

Closed 2026-11-30, before writing the report. Each question keeps its original wording; the status says how it
ended, including what the project did not get to.

- Does G3 become core in response to Kristine's training question? Which cases to correct for training: top of the
  queue, random, or diverse cases? Fine-tune TotalSegmentator or train a smaller model ourselves? Who gets HPC access?
  - **Status 2026-11-30:** G3 was run as an addition, not as core. TotalSegmentator's 3 mm model was fine-tuned on
    *k* = 10–100 corrected pool scans, queue order against three random orders (seeds 42–44); diverse selection and
    training a smaller model were not tried. Training ran on Frederik's RTX 4090 (about 17 h), so the DTU HPC was
    never used. Result: queue − random +0.0019 [−0.0009, +0.0058], not clearly better
    ([docs/report_notes/frederik_g3.md](docs/report_notes/frederik_g3.md)).
- Is a tumor the model leaves out an error or a label-definition difference? Matters for G3.
  - **Status 2026-11-30:** partly answered, exploratory only. In G3 the queue's early lead on the 11 bad test scans
    shrinks from +0.071 to +0.016 [−0.003, +0.045] at *k* = 10 when the tumor is left out, so much of it is the model
    learning our tumor-counts-as-kidney definition. The data cannot fully separate the definition from other
    features of large-tumor scans (frederik_g3.md).
- Pilot: which heatmap display mode, and is 5 minutes per scan enough? Then lock the analysis plan.
  - **Status 2026-11-30:** answered. Pilot T01 (2026-11-03) led to the contour display, mask fill 0.2 and 5 minutes
    per scan (2026-11-04). Analysis plan locked 2026-11-18 in commit `17286c8`, before P01.
- Who runs the pilot and sessions; recruit ≥ 16; rooms; fill in `[contact e-mail]` and `[date]` in the consent form;
  where to back up session data.
  - **Status 2026-11-30:** Rasmus ran the pilot and the study; group members ran sessions from home on their own
    computers in ID blocks of 4, so no rooms were booked. Consent, SUS and session log were moved online, and the
    consent form has a contact address. The target of 16 participants was not reached: 8 took part (P01–P04 locked
    primary analysis, P05–P08 post hoc extension), which is a limitation for the report
    ([docs/report_notes/rasmus_g2_user_study.md](docs/report_notes/rasmus_g2_user_study.md)).
- Group confirmation of the plan and of G1 "go".
  - **Status 2026-11-30:** G1 stayed the primary score through all later work. The locked test on 100 fresh scans
    (2026-11-04) gave review-AUC 0.921, and no candidate met the improvement criterion
    ([docs/report_notes/otto_robustness_missed_errors.md](docs/report_notes/otto_robustness_missed_errors.md)).
- `configs/hpc.yaml` still points to MSD Spleen.
  - **Status 2026-11-30:** not done. The HPC was never used (G3 trained on a local GPU), so the file was left as it
    was and is not part of any reported result.
- KiTS patient units: official case-based data description checked 2026-11-02; the fresh protocol uses case
  independence as a documented assumption. Any contrary identity/overlap evidence must be resolved before opening.
  - **Status 2026-11-30:** unchanged. No contrary evidence was found; case independence remains a documented
    assumption and belongs in the report's limitations.
- Report sections and contribution appendix not divided yet.
  - **Status 2026-11-30:** each member wrote report notes for their own part in `docs/report_notes/`; the report is
    drafted from the four files, and each member reviews and is responsible for the sections on their own part.

## 2026-11-18: missed-errors PR integration with current main

- `[admin]` Fetched origin and integrated `origin/main` at `b55e807` into `otto/missed-errors` from
  `21a50e7`. Only `PROJECT_OVERVIEW.md` had textual conflicts, in its update date and next steps.
  Kept both G3 completion/task B/phase-3 cancellation and the completed joint fresh ranking test.
  Replaced obsolete instructions to open the pool with review/reporting/presentation next steps.
- `[decision]` Keep incoming shared code and CONTRIBUTING unchanged. Main's newer
  `src/segreview/data.py` differs from the historical fresh-test fingerprint; do not rewrite the
  scientific lock or rerun outcomes to make current code match. Original execution source remains in
  `402dd91`; added this integration note to the handoff guide. Saved-aggregate reporting remains available.
- `[dropped]` Reject choosing either complete overview version: that would lose either the fresh-test
  status or G3 progress. Reject amending the old lock after outcomes; it records the actual executed recipe.
- `[admin]` Followed new CONTRIBUTING section 7 by filling only Otto's report-notes file from existing
  robustness/development/fresh result tables, with intervals, paths, limitations and contribution attribution.
  Other owners' notes remain byte-identical to main. No new scientific experiment or external message.
- `[result]` Offline `uv sync --locked` checked 133 packages without dependency changes. Integrated suite:
  **230 passed, 38 skipped, 8 existing warnings, 4.72 s**; Python 3.12.15 on Linux 7.3.4-1-cachyos.
  Skips: 30 unprepared-study, 6 Chrome and 2 Windows-only; warnings are existing constant-input
  correlations in synthetic robustness tests. `results/kits_missed_integration/tests.txt`.
- `[result]` Integration audit passed: all **348** prior-branch result files and **413** incoming main
  result files preserve their exact Git blob bytes, including all locked G1/fresh outputs. All **35**
  incoming shared-code/rule/dependency files and **4** other-owner notes/index files match main; the
  owned frozen recipe/runner files match the prior branch. Earlier task log lines and incoming log
  additions are preserved. `results/kits_missed_integration/merge_verification.json`.
- `[admin]` Publication target is existing draft PR #2. No GitHub review submissions were present when
  checked; group review remains required before merging into main. Step 6 still awaits Otto's actual
  presentation. Practical next improvements: review the combined branch, then present the primary-CI
  figure and gained/lost-case tradeoff and record actual group feedback. No fresh scoring or evaluation rerun.

## 2026-11-18: Otto's report notes checked and completed for joint synthesis

- `[admin]` Otto relayed Bjørn's report-notes assignment: fill each owner's own file, no report prose;
  deadline 2026-11-20, then update when new results arrive. Fetched origin and ran `git merge main` on
  `otto/missed-errors`: already up to date, main `b55e807` is an ancestor. Offline locked sync checked
  133 packages without downloads/dependency changes.
- `[decision]` Reviewed the initially filled notes against both task documents, configs, recorded run
  provenance and saved tables. Expanded only `docs/report_notes/otto_robustness_missed_errors.md` within
  the report-notes folder; retained English notes, completed all ten sections, and prioritized three
  findings for the joint synthesis. Other owners' files and all numerical results are unchanged.
- `[result]` Notes now explain the strength-selection rule and resolution simulation; GT-free score
  definitions; confident-omission evidence; all fresh AUC intervals and paired comparisons; secondary
  entropy/quality signals; the severe development displacement; target-label mismatch, patient grouping,
  probability precision and assistant-review limits. Every result points to its saved source. No new
  metric computation, model inference, pool opening or scientific-lock amendment.
- `[dropped]` Do not write a chapter or duplicate the full log in the notes: Bjørn will combine the four
  files before report writing and chapter allocation. Do not run more experiments for this handoff;
  the completed evidence and its limitations answer the current request before the deadline.
- `[result]` Checked ten completed sections, exactly three priority findings, all 29 code-formatted
  source/figure references and the saved primary/secondary estimates used in the notes. `git diff`
  confirms no changes to code, configs, dependencies, result folders or the frozen protocol. Full suite:
  **230 passed, 38 skipped, 8 existing warnings, 4.27 s**, from
  `MPLCONFIGDIR=/tmp/otto-missed-mpl UV_CACHE_DIR=/tmp/otto-uv-cache uv run --locked --offline pytest -ra`.
- `[admin]` Updated the task decisions and "Where we are". The notes are complete for the experiments
  finished by today. Next practical improvements: include the file in the four-owner synthesis; review
  Otto's assigned chapter against the cited tables; add actual presentation/group feedback when available.
  The actual group presentation remains pending; this completed notes handoff does not mark it delivered.

## 2026-11-29: G2 results recorded, branches integrated for the report

- `[result]` (G2; analysis run once by Rasmus on 2026-11-24 as locked, recorded here because the log had no entry)
  Locked analysis of P01–P04, 24 corrected scans, no exclusions: Dice gain per minute 0.0066 with vs 0.0125 without
  the heatmap, difference −0.0059, 95 % bootstrap CI [−0.0127, −0.0013], rank-biserial r = −1.0, exact Wilcoxon
  p = 0.125 (the smallest possible with 4 pairs); H1 not supported. Raw NASA-TLX 32.1 vs 34.6, not tested. SUS mean
  76.3, CI [52.5, 92.5]. `results/study_kits/study_tests.csv`, `study_participants.csv`, `study_sus_summary.csv`.
- `[result]` (G2) SUS for P05–P08 added to the post hoc n = 8 analysis: mean 73.8, 95 % bootstrap CI [60.6, 85.9],
  median 81.2 (`results/study_kits/extension_n8/study_sus_summary.csv`). This closes "SUS for P05–P08 still to
  add" in the G2 entry of 2026-11-29 further up.
- `[admin]` Branch `bjorn/report-base` = `main` (`b8bfb57`) + `rasmus/user-study` (`0d5c4a7`) + `frederik/g3`
  (`411128a`), so the four report-note files are complete in one place. One conflict, in PROJECT_OVERVIEW.md (next
  steps 5–6), resolved by keeping the `main` wording. `uv run pytest` on the merged branch: 265 passed, 6 skipped
  (MacBook Air, macOS, Python 3.12.15). PROJECT_OVERVIEW.md updated with the G2 status.
