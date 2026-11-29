# Project overview — Where to Look First

**Start here.** This file explains what the project is, where it stands, and where to find code, results and the
reasons behind every choice. Keep it up to date: when something changes, update this file and add a dated entry to
[PROJECT_LOG.md](PROJECT_LOG.md).

*Last updated: 2026-11-29 (G2 user study done: locked analysis of 4 participants and a post hoc extension to 8; all
four report-note files are together on `bjorn/report-base`). Before: 2026-11-18 (integrated G3 completion and
missed-errors fresh results; report notes updated).
G3 task B is complete and phase 3 was dropped before any run; missed-errors group presentation is pending.*

| | |
|---|---|
| Course | DTU 02830 Advanced Project in Digital Media Engineering, autumn 2026 |
| Group | 2 — Bjørn, Otto, Rasmus, Frederik |
| Supervisor | Kristine Aavild Sørensen, PostDoc, DTU Visual Computing (proposed the project) |
| Course responsible | Jakob Eg Larsen |
| Repository | github.com/Ottohesten/02830-medical-segmentation |

---

## 1. The project in plain words

An AI model can outline organs in CT scans in seconds, but it sometimes gets it wrong and does not say so. A human
therefore has to check its work, and human time is the bottleneck, not the model's accuracy.

Our idea: **sort the scans so the human checks the ones the AI most likely got wrong first**, and when a scan is
opened, **show where in the scan the AI is unsure**. The goal is the most improvement per minute of human work
("Dice per unit human effort"), not the highest possible Dice.

- **Organ:** kidneys (including tumors and cysts) in CT scans from the public dataset KiTS23.
- **Model:** TotalSegmentator (built on nnU-Net), used as released. We do not train it in G1/G2.
- **Dice:** overlap between the AI's outline and the correct outline (ground truth). 1 = perfect, 0 = no overlap.

## 2. Goals and status

| Goal | What | Status (2026-10-19) |
|---|---|---|
| **G1** (core) | Rank scans by likely failure, without ground truth | **Done.** Locked and tested once on 80 test scans |
| **G2** (core) | Review interface with an uncertainty heatmap + user study | **Done** (2026-11-29). Locked analysis of 4 participants (2026-11-24): Dice gain per minute 0.0066 with vs. 0.0125 without the heatmap, exact Wilcoxon p = 0.125; H1 not supported. Post hoc extension to 8 participants: p = 0.64 ([task](docs/tasks/g2_user_study.md)) |
| **G3** (stretch) | Fine-tune the model on corrections | **Learning curve done** (2026-11-02): 10 corrected scans raise test Dice from 0.870 to 0.94; the queue order is not clearly better than random order (+0.002 Dice, 95 % CI −0.001 to +0.006) ([task](docs/tasks/g3_finetuning.md)) |

### G1 — how the ranking works and how well it does

We run two versions of TotalSegmentator on every scan: a detailed 3 mm model (its outline is what the human corrects)
and a coarser 6 mm model. **The more they disagree about where the kidney is, the higher the scan goes in the queue.**
The usual trick (ask several copies of the same model) is impossible because only one copy ("fold 0") is published.

- Data: 100 random KiTS23 scans (seed 42). 20 = development set (all choices made here), 80 = test set (opened once,
  after all choices were locked on 2026-09-24).
- Result on the 80 test scans (review-AUC: how quickly the bad scans are found when working down the queue):
  **0.855**, vs. random order 0.506, sorting by organ size 0.488, and a perfect ranking 0.950 → about 79 % of the
  possible gain. Beats the organ-size baseline on all three locked measures.
- A simpler score (entropy) did better on test (0.894), but we kept the method locked in advance. Entropy is reported
  as a secondary finding.
- Limitation: errors the model is *confident* about (e.g. a kidney in the pelvis it never finds) cannot be caught by
  any uncertainty score.
- Exploratory follow-up (2026-10-19, after the lock; `scripts/compare_models.py`): the 6 mm model alone is a bit
  worse than the 3 mm model (test median Dice 0.894 vs. 0.910; below 0.83 in 16 vs. 11 of 80 scans), and 4 of the
  top 10 in the queue are false alarms caused by the 6 mm model being wrong (6 are real finds).
- Where the two models disagree: about 89 % of the disagreeing voxels lie within 6 mm of the 3 mm outline, i.e. the
  coarser grid. The remaining ~11 % are real differences, mostly tumor (79 % on test), and they concentrate in the
  bad scans and the false alarms. So the score mixes a large grid effect with a smaller signal about tumors.
- Exploratory scores from only the real differences (2026-10-20, `scripts/explore_disagreement_scores.py`; kits100
  used as development data for this new question). Counting only disagreement where the 6 mm model adds organ far
  from the 3 mm outline removes all 4 false alarms from the test top 10 (8 real finds instead of 6), but does not
  rank better overall (review-AUC 0.848). Leaving out only the grid band (`far_disagree_per_volume`) gave 0.887 on
  test, better than the locked measure (0.831 with this "bad" rule; paired CI above 0) and level with entropy
  (0.895). The rule fixed in advance picked a different score on the 20 dev scans (the control direction, 0.747 on
  test), so nothing here is a result yet: a chosen score must be tested once on new scans (the G3 pool).

- Robustness (Otto, 2026-10-21; own experiment, locked G1 unchanged): dev-selected lowres_8mm reduces test
  median 3 mm Dice from 0.90955 to 0.87865 (median paired loss 0.03010); Dice < 0.83 rises from 11 to 21/80.
  Primary score change versus Dice loss is inconclusive (rho 0.215, 95% CI [-0.036, 0.459]), while the
  mixed-queue review-AUC under that threshold is 0.8086 versus volume 0.4648 and random 0.5030.
  Entropy rises in 79/80 cases but remains secondary. This supports failure ranking under resolution loss,
  with a limitation in detecting the degradation itself; it does not establish general domain-shift robustness.
  Full dev/test, both-model, both-rule results: `results/kits_robustness_eval/`. The report figure (PDF/PNG),
  caption, and eight-line summary are ready in `results/kits_robustness_eval/report/`; group presentation is next.

- Confident-error follow-up (Otto, 2026-11-04): steps 1–5 are complete on `otto/missed-errors`. In a pooled
  exploratory queue of all 100 kits100 cases, 4/15 cases below Dice 0.83 lie outside the first 20:
  case_00236, case_00406, case_00040 and case_00184. Multiple-slice review shows a missed pelvic kidney and
  shared tumor/cyst omissions. Among missed voxels, 59.6–89.1% have saved p <= 0.10 across these cases.
  Review, diagnostics and evidence: `results/kits_missed_errors/exploratory_review.md` and
  `exploratory_inspection_summary.json`. Standalone checks now tested on all 100: hull deficit moves
  case_00236 from rank 23 to 9, but finds 9 bad cases / 11 false alarms in its first 20 versus G1's 11 / 9.
  The existing missing-side flag catches the pelvic case and flags two nonbad cases. Six combinations now
  tested: the predeclared rule selects mean ranks of G1 + missing-side + hull provisionally. Threshold
  review-AUC **0.847 vs. 0.817**, paired difference **+0.030 [-0.032, 0.086]**, with no top-20 count gain
  (11/15 each) and worse simulated quality after 20 corrections. It promotes one original miss but displaces
  a more severe bad case. No established superiority. The fresh recipe, 100 next-draw IDs and baseline
  checkpoint hashes are now locked (`docs/missed_errors_fresh_protocol.md`, `results/kits_missed_fresh/`).
  The once-only fresh test is now complete on the next 100 seeded cases, after Bjørn's explicit coordination
  confirmation and baseline checkpoint/input verification. **10 cases below Dice 0.83**; G1 review-AUC
  **0.921**, selected combination **0.907**, paired difference **-0.014 [-0.090, 0.043]**; locked far score
  **0.936**, difference **+0.015 [-0.010, 0.050]**. Neither meets the primary improvement criterion.
  First 20 capture **9 / 9 / 10 bad cases**, respectively. The combination swaps one bad case for another;
  its small positive secondary quality-AUC signal (difference **+0.001075 [0.000079, 0.001878]**, unadjusted)
  does not replace the primary criterion. Both bad rules identify the same 10 cases here.
  Full fresh results/verification: `results/kits_missed_fresh/{fresh_summary.md,fresh_verification.json}`.
  All scores were frozen before GT, both questions ran together once, and locked G1 outputs remain unchanged.
  Step 6 figure/short summary and five-minute speaking notes are ready in
  `results/kits_missed_fresh/report/`; actual group presentation is pending. Preserve the fresh results without retuning.
  Full development comparison:
  `results/kits_missed_combinations/exploratory_combination_summary.md`.
  Task/working notes: [g1_missed_errors.md](docs/tasks/g1_missed_errors.md).

### G2 — interface and user study

- Browser interface (NiiVue + small Python server), Chrome on a MacBook trackpad, English UI. The heatmap shows voxel
  entropy (chosen on the development set because it points best at wrong voxels). Known risk: it mostly lights up the
  edge of the outline.
- Exploratory simulation (2026-10-19, `scripts/simulate_voxel_correction.py`): correcting the 10 % most uncertain
  voxels by entropy raises Dice by 0.034 on average (test), slightly more than correcting by distance to the edge
  (0.032), twice as much as by |p_3mm − p_6mm| (0.017), four times random order (0.008); a perfect order gives 0.067.
  About 12 % (median scan) of the Dice gap lies outside the region the heatmap covers and can never be fixed this way.
- Study: each participant corrects 3 scans with and 3 without the heatmap (balanced order, 5 min per scan), then
  fills in NASA-TLX (workload) after each condition. Outcome: (Dice after − Dice before) / minutes, compared with a
  paired Wilcoxon test. At least 16 participants (power simulation); group members only as pilots.
- **Result (analysis locked 2026-11-18, run once 2026-11-24; 4 lay participants, P01–P04, no exclusions):** Dice gain
  per minute 0.0066 with the heatmap vs. 0.0125 without; difference −0.0059 (95 % bootstrap CI −0.0127 to −0.0013),
  all 4 lower with the heatmap, exact Wilcoxon p = 0.125, the smallest possible with 4 pairs. H1 is not supported and
  the result is descriptive only. Raw NASA-TLX 32.1 vs. 34.6 (not tested). SUS mean 76.3
  (`results/study_kits/study_tests.csv`, `study_sus_summary.csv`). The target of 16 participants was not reached.
- Post hoc extension (decided 2026-11-29, after the first result was known; P05–P08, same code, config and scans):
  with 8 participants the difference is −0.0017 (CI −0.0073 to 0.0041), p = 0.64; SUS mean 73.8
  (`results/study_kits/extension_n8/`). The locked n = 4 analysis stays the primary result. The four extension
  sessions were much shorter (mean 0.66 minutes per scan against 1.31). Details and limitations:
  [docs/report_notes/rasmus_g2_user_study.md](docs/report_notes/rasmus_g2_user_study.md).

### G3 — learning from corrections

Kristine's question (2026-10-06): are the scans with the biggest errors also the ones where correction helps future
training most? G3 answers it with a **learning curve** (design 2026-10-27, Kristine's advice). The model is
fine-tuned on *k* = 0, 10, …, 100 corrected pool scans, taken in queue order (most uncertain first) or in random
order (3 seeds), each point from the original model, with test Dice after each point. If the queue picks useful
scans, its curve rises faster; if the most uncertain scans are mainly outliers, it rises more slowly. Details, the
settings choice on the development set and the primary summary: [docs/g3_plan.md](docs/g3_plan.md), "Design:
learning curve".

**Result (2026-11-02; 40 fine-tuning runs, 17 h on Frederik's RTX 4090):** correcting scans helps a lot, and early.
Test Dice is 0.870 with the original model, 0.94 after 10 corrected scans and 0.955 after 70–100, in both orders; a
control trained on the model's own predictions instead of corrections reaches only 0.877. **The queue order is not
clearly better than random order:** queue minus random, mean over *k* = 10–90 on the 80 test scans, is +0.0019 Dice
(95 % CI −0.0009 to +0.0058), about the size of the training noise. On the 11 test scans where the original model
did worst (Dice below 0.83), the queue is ahead with few corrected scans (+0.07 Dice at *k* = 10, gone from
*k* = 70); a secondary finding. Task B (2026-11-16) explains it: the queue's first pool scans have very large tumors
(median 527 ml in the first 10, against 20–55 ml in the random orders), and so do those 11 test scans (596 ml against
30 ml), so the model learns our tumor-counts-as-kidney definition faster; with the tumor left out the lead is gone.
Figure: `results/g3_kits/figures/learning_curve_test.png`; details: PROJECT_LOG.md, 2026-11-02 and 2026-11-16.
A phase 3 (*k* = 1, 2, 3, 5 and three training seeds for the queue) was designed on 2026-11-16 and dropped before
any run ([docs/g3_plan.md](docs/g3_plan.md), "Phase 3"), so the curve has no points below *k* = 10.

## 3. Where things are

| What | Where |
|---|---|
| **Dated log of everything tried, measured, decided or dropped** | [PROJECT_LOG.md](PROJECT_LOG.md) |
| How to install and run each part | [README.md](README.md) |
| Working rules (git, locked results, logging) | [CONTRIBUTING.md](CONTRIBUTING.md) |
| **Report notes: one file per group member; the report is written from them** | [docs/report_notes/](docs/report_notes/README.md) (complete by 2026-11-20, then kept up to date) |
| Configurations (one per environment, one per dataset) | `configs/`, `configs/datasets/` |
| Shared code | `src/segreview/` (inference, uncertainty, evaluation, heatmaps, plausibility, UI server, study analysis) |
| Runnable steps | `scripts/` (`run_g1.py` runs all of G1; `run_ui.py` starts the interface; `analyze_study.py` after the study) |
| Review interface | `ui/` (`app.js` flow, `viewer.js` slice viewer) |
| Tests | `tests/` (`uv run pytest`) |
| G1 results (locked) | `results/kits100/` — `g1_metrics_clean_test.csv` is the final G1 result; `report/` has figures and LaTeX tables |
| Exploratory follow-up (3 mm vs. 6 mm, simulated voxel correction) | `results/kits100/model_dice_3mm_vs_6mm*.csv`, `queue_top_3mm_vs_6mm.csv`, `model_disagreement_*.csv`, `voxel_correction_*.csv`, `figures/model_disagreement_where.png`, `figures/voxel_correction_gain.png` |
| Heatmap evaluation | `results/kits100/heatmap_eval_*.csv` |
| Power simulation | `results/study_kits/` |
| User-study documents | `docs/study/` — session guide, consent form, pilot plan, analysis plan (locked after the pilot) |
| G3 plan and smoke test | `docs/g3_plan.md`, `results/g3_smoke/` (Mac), `results/g3_smoke_gpu*/` (RTX 4090) |
| Task documents (owner, steps, status) | `docs/tasks/` — [g1_robustness.md](docs/tasks/g1_robustness.md) (Otto; steps 1–6 complete; report figure/summary ready; group presentation next), [g2_user_study.md](docs/tasks/g2_user_study.md) (Rasmus), [g1_missed_errors.md](docs/tasks/g1_missed_errors.md) (Otto), [g3_finetuning.md](docs/tasks/g3_finetuning.md) (Frederik) |
| Robustness report material | [Figure PDF](results/kits_robustness_eval/report/fig_robustness_summary_test.pdf), [PNG](results/kits_robustness_eval/report/fig_robustness_summary_test.png), [caption](results/kits_robustness_eval/report/caption.md), [eight-line summary](results/kits_robustness_eval/report/summary.md) |
| HPC job scripts (never run on the cluster) | `jobs/` |
| Running on Frederik's Windows GPU PC (G3) | [frederik/README.md](frederik/README.md) |
| Scans, model output, weights (not in git) | `data/`, `models/` — download with `scripts/download_data.py` and `download_model.py` |

## 4. Rules everyone should know

The full working rules (git, branches, locked results, new experiments, what to log) are in
[CONTRIBUTING.md](CONTRIBUTING.md). The most important ones:

- **Ground truth is only used for evaluation**, never in a score or shown in a study scan.
- **The test set is evaluated once.** Choices are made on the development set and locked first. Changes after
  opening the test set must be logged with date and reason.
- **The locked G1 results are reproduced from the saved predictions**, never recomputed with new inference
  (a different machine gives slightly different numbers).
- **Never invent or estimate results.** Every number in the log or report comes from code that was run; say which file.
- **Data and weights never go in git.** Each config writes to `results/<config name>/`, without dates in file names.
- Code, comments, docs and the report in English (American spelling).
- **Log as you go:** every result, experiment, idea and decision gets a dated entry in [PROJECT_LOG.md](PROJECT_LOG.md),
  also when it is dropped (with the reason).
- **Report notes instead of report text:** nobody writes report text in the repository. Each of us collects what
  our part found in our own file in [docs/report_notes/](docs/report_notes/README.md); the report is written from
  the four files (CONTRIBUTING.md, section 7).

## 5. Timeline

| Date | What |
|---|---|
| Week 8 (by 2026-10-28; course weeks skip the autumn break) | Pilot with a group member; choose heatmap display; lock the analysis plan |
| 2026-10-28 | Lecture on scientific writing |
| Weeks 9–10 (2026-11-02 – 11-13) | User study (≥ 16 participants) |
| 2026-11-25 | Final presentation |
| 2026-12-02 | Report hand-in (ACM two-column, max 5 pages for 4 people, plus contribution appendix and declaration of generative-AI use) |
| 2026-12-18 | Defense |

## 6. Next steps (updated 2026-11-29)

1. Send Kristine the three follow-up results (6 mm alone, where 3 mm and 6 mm differ, simulated voxel correction;
   see the log of 2026-10-19) and decide with the group what goes into the report (as exploratory results).
2. The joint fresh-pool test of Otto's missed-errors check and `far_disagree_per_volume` completed once on
   2026-11-04. Neither met its primary improvement criterion (section 2). Review
   [PR #2](https://github.com/Ottohesten/02830-medical-segmentation/pull/2), present the prepared figure to the
   group, and use the saved results for reporting; preserve the lock and do not reopen this pool.
3. Everyone installs the project and tries the demo (`README.md` → Quick start).
4. G2 (Rasmus): done (section 2). Pilot 2026-11-03, analysis plan locked 2026-11-18, locked analysis 2026-11-24,
   post hoc extension 2026-11-29. The raw session folders are in the OneDrive folder `g2_sessions/` (not in git).
5. G3 (Frederik): done. The learning curve (2026-11-02, section 2;
   [docs/tasks/g3_finetuning.md](docs/tasks/g3_finetuning.md)) and task B (2026-11-16); phase 3 dropped before any
   run (2026-11-16). PR #3 is merged into `main`. The predictions are in the
   OneDrive folder "delte store filer" (`g3_pool.zip`, `g3_kits_predictions.zip`; not in git; SHA-256 in the log).
6. Write the report from the four [report notes](docs/report_notes/README.md) (hand-in 2026-12-02) and divide the
   sections (the Trello board exists). All four files are complete on `bjorn/report-base` (`main` plus
   `rasmus/user-study` and the last two commits of `frederik/g3`); merge it into `main` by pull request.

Open questions are listed at the bottom of [PROJECT_LOG.md](PROJECT_LOG.md).
