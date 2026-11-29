# Report notes: G2 background theory and interface versions

Material for the report writer: the theory behind the G2 user study, and how the review interface changed between
versions (with screenshots). Results are in [rasmus_g2_user_study.md](rasmus_g2_user_study.md). References at the end;
only sources we actually rely on.

## 1. Background theory

### 1.1 AI segmentation needs a human check

- Automatic organ segmentation (here TotalSegmentator, Wasserthal et al. 2023) is good on average but makes local
  mistakes: missed tumor parts, leaks into neighboring organs, wrong edges. In clinical use a person must review and
  correct the outline, and that review costs time.
- Overlap with the true outline is measured with the **Dice score** (Dice 1945): 2·|A∩B| / (|A|+|B|), from 0 (no
  overlap) to 1 (identical). It is the standard measure in segmentation challenges such as KiTS (Heller et al. 2021).
- The idea behind G2: if the interface shows the reviewer **where the model is unsure**, the reviewer can go straight
  to the likely errors instead of searching the whole scan, and correct more per minute.

### 1.2 Uncertainty and the heatmap

- A segmentation network gives each voxel a probability p of being kidney. The **entropy**
  H = −p·log₂ p − (1−p)·log₂(1−p) is 0 when the model is sure (p near 0 or 1) and 1 bit when p = 0.5. It is a cheap
  measure of uncertainty that needs only one model run.
- More expensive uncertainty estimates exist: Monte Carlo dropout (Gal & Ghahramani 2016), deep ensembles
  (Lakshminarayanan et al. 2017) and test-time augmentation (Wang et al. 2019). Kendall & Gal (2017) separate
  uncertainty from noise in the data (aleatoric) from uncertainty of the model itself (epistemic).
- In G1 the entropy map was locked as the heatmap on the development set: voxel AUC 0.875 (dev) / 0.864 (test) for
  finding wrong voxels, against 0.849 / 0.841 for simple distance to the mask edge (`results/kits100/heatmap_eval_*`).
  The known catch: entropy is highest exactly on the mask edge, so the heatmap mostly marks the outline itself. That
  is why "does it help people" was an open question, not a formality.

### 1.3 People and AI advice

- Decision support can help or hurt. **Automation bias** is the tendency to follow the system's cue and stop
  searching elsewhere (Parasuraman & Manzey 2010; in medicine Goddard et al. 2012). A heatmap can therefore make
  people fix what is marked and miss what is not, or edit where nothing is wrong.
- Good use of AI needs **calibrated trust**: trusting the system as much as it deserves (Lee & See 2004).
  Uncertainty displays are meant to support this, but how they are shown changes how they are read (Padilla, Kay &
  Hullman 2022). In our study one participant said the blue line made him feel he "had to color it".
- So the interface had to show the uncertainty without hiding the image or the mask, which drove most of the version
  changes below.

### 1.4 Study design

- **Within-subject design:** every participant works with and without the heatmap, so each person is compared with
  themselves. This removes differences in skill between people and needs fewer participants than comparing two
  groups (MacKenzie 2013).
- **Counterbalancing:** the order of conditions and scan sets is balanced over 4 participant types (heatmap first or
  second × scan block A or B), so learning and tiredness do not favor one condition. Hence participants in blocks of 4.
- **Pilot before the real study:** one pilot (T01) to find problems in the setup, not to measure the effect; decision
  rules for what the pilot could change were written in advance.
- **Locked analysis plan (preregistration):** hypotheses, outcome, test and stopping rule were fixed and committed
  before the first participant (Nosek et al. 2018). This protects against choosing the analysis after seeing the
  data; every later change is logged with its time and reason. The n = 8 extension was decided after the first result
  and is therefore reported as post hoc (Simmons, Nelson & Simonsohn 2011, on why this matters).

### 1.5 Measures and statistics

- **Primary outcome, Dice gain per minute:** (Dice after − Dice before) / minutes used. It combines quality and speed
  into "how much better per minute of work", which is what the heatmap is supposed to improve.
- **NASA-TLX** (Hart & Staveland 1988): six 0–100 scales for workload (mental demand, physical demand, time pressure,
  performance, effort, frustration). We use the raw TLX, the plain mean of the six, without the pairwise weighting
  (Hart 2006). Asked after each condition block.
- **SUS, System Usability Scale** (Brooke 1996): ten statements answered 1–5, turned into a score 0–100. About 68 is
  average across many systems (Sauro 2011); Bangor, Kortum & Miller (2009) link scores to words such as "good" and
  "excellent".
- **Wilcoxon signed-rank test** (Wilcoxon 1945): paired test on the per-person difference that does not assume normal
  data, fitting small samples. Exact p-values are used. With 4 pairs the smallest possible two-sided p is 0.125, with
  8 it is 0.0078.
- **Effect size, rank-biserial correlation r** (Kerby 2014): from −1 (all differences negative) to +1 (all positive).
- **Bootstrap confidence interval** (Efron & Tibshirani 1993): resampling the participants to get an interval for the
  mean difference; unreliable with very few participants.
- **Power:** a simulation before the study showed 16 participants for 80 % power at a large effect (d_z = 0.8); with 8
  the power is about 43 % (`results/study_kits/power_simulation.csv`). A non-significant result is therefore weak
  evidence that there is no effect.

### 1.6 Iterative design

- The interface was improved in short build–test–fix rounds (Nielsen 1993): a self-test by a group member, then
  fixes; a pilot with a person who had not seen it, then fixes. Usability problems were noted with Nielsen's severity
  scale 0–4 (Nielsen 1994). The comments from P01–P08 (blue marks on the slice bar unclear, wish for a fill tool and a
  bigger brush) are the input for a version 2 that was not built or tested.

## 2. Interface versions

The review interface was improved in four steps. Screenshots are real renders of each version from git (same
viewer at 1440×900, Chrome, practice scan with the heatmap on), saved in
`results/study_kits/figures/interface_versions/`. Versions 1–3 used the old scan set (`study_kits_v1`, practice
case_00184); the final version uses `study_kits_v2` (practice case_00236).

| # | Version (commit, date) | What changed, and why | Screenshot |
|---|---|---|---|
| 1 | First version (`166b29c`, 2026-09-24) | NiiVue viewer in the browser with a small Python server that saves masks, logs every stroke and enforces the conditions. Danish text, mouse controls, heatmap drawn over the mask. | `1_v1_first_version_2026-09-24.png` |
| 2 | After the self-test (`5e0643e`, 2026-09-24) | A group member's self-test found that the heatmap covered the mask and drawing gave no visible feedback. Fixes: English UI; mask always above the heatmap with see-through fill and a solid outline; blue heatmap (warm colors were hard to tell from the red mask); round visible brush; trackpad control (paint, move, pinch zoom); slice slider with uncertain slices marked in blue; guide screen and a practice scan with the correct answer afterwards. | `2_v2_after_self_test_2026-09-24.png`, `2b_v2_guide_screen.png` |
| 3 | Display modes, NASA-TLX (`812e988`, 2026-10-14) | Heatmap display made configurable (`full`, `top` = only the most uncertain 10 %, `contour` = a line around them) so the pilot could choose; legend on screen; NASA-TLX after each block; settings saved in every session so a change mid-study is caught. Still `full` with mask fill 0.45. | `3_v3_before_pilot_2026-10-14.png` |
| 4 | After the pilot (`c67d973`, 2026-11-04; final, used for P01–P08) | Pilot T01 found that the full heatmap covered the kidney border and the red fill hid the tissue under it. Changed to `contour` and mask fill 0.45 → 0.2; time limit kept at 5 min (no scan hit it). Same scan before and after: `4a` (pre-pilot settings rendered with the final code) vs `4b` (final). | `4a_pilot_before_full_heatmap_fill045.png`, `4b_pilot_after_contour_fill02_final.png` |
| – | Final, other screens | The correct answer after the practice scan (red = marked and kidney, yellow = missed kidney, blue = marked but not kidney) and the start page. | `5_final_practice_answer.png`, `6_final_start_page.png` |

Suggested figure for the report: `4a` next to `4b` (the pilot's effect on the same slice), and `1` next to `4b`
(first vs final version).

Not built (input for a version 2, from P01–P08 comments and SUS): explain the blue marks on the slice bar; a fill
tool (circle an area and fill it) instead of painting the inside; bigger brush; make zoom easier to find; swap the
"perfect/failure" ends of the TLX performance scale.

## References

- Bangor, A., Kortum, P., & Miller, J. (2009). Determining what individual SUS scores mean: Adding an adjective rating
  scale. *Journal of Usability Studies*, 4(3), 114–123.
- Brooke, J. (1996). SUS: A "quick and dirty" usability scale. In *Usability Evaluation in Industry*, 189–194.
  Taylor & Francis.
- Dice, L. R. (1945). Measures of the amount of ecologic association between species. *Ecology*, 26(3), 297–302.
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian approximation: Representing model uncertainty in deep
  learning. *ICML*.
- Goddard, K., Roudsari, A., & Wyatt, J. C. (2012). Automation bias: A systematic review of frequency, effect
  mediators, and mitigators. *Journal of the American Medical Informatics Association*, 19(1), 121–127.
- Hart, S. G. (2006). NASA-Task Load Index (NASA-TLX); 20 years later. *Proceedings of the Human Factors and
  Ergonomics Society Annual Meeting*, 50(9), 904–908.
- Hart, S. G., & Staveland, L. E. (1988). Development of NASA-TLX (Task Load Index): Results of empirical and
  theoretical research. *Advances in Psychology*, 52, 139–183.
- Heller, N., et al. (2021). The state of the art in kidney and kidney tumor segmentation in contrast-enhanced CT
  imaging: Results of the KiTS19 challenge. *Medical Image Analysis*, 67, 101821.
- Kendall, A., & Gal, Y. (2017). What uncertainties do we need in Bayesian deep learning for computer vision?
  *NeurIPS*.
- Kerby, D. S. (2014). The simple difference formula: An approach to teaching nonparametric correlation.
  *Comprehensive Psychology*, 3, 11.IT.3.1.
- Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and scalable predictive uncertainty estimation
  using deep ensembles. *NeurIPS*.
- Lee, J. D., & See, K. A. (2004). Trust in automation: Designing for appropriate reliance. *Human Factors*, 46(1),
  50–80.
- MacKenzie, I. S. (2013). *Human-Computer Interaction: An Empirical Research Perspective*. Morgan Kaufmann.
- Nielsen, J. (1993). Iterative user-interface design. *IEEE Computer*, 26(11), 32–41.
- Nielsen, J. (1994). *Usability Engineering*. Morgan Kaufmann.
- Nosek, B. A., Ebersole, C. R., DeHaven, A. C., & Mellor, D. T. (2018). The preregistration revolution. *PNAS*,
  115(11), 2600–2606.
- Padilla, L., Kay, M., & Hullman, J. (2022). Uncertainty visualization. In *Wiley StatsRef: Statistics Reference
  Online*.
- Parasuraman, R., & Manzey, D. H. (2010). Complacency and bias in human use of automation: An attentional
  integration. *Human Factors*, 52(3), 381–410.
- Sauro, J. (2011). *A Practical Guide to the System Usability Scale*. Measuring Usability LLC.
- Simmons, J. P., Nelson, L. D., & Simonsohn, U. (2011). False-positive psychology. *Psychological Science*, 22(11),
  1359–1366.
- Wang, G., Li, W., Aertsen, M., Deprest, J., Ourselin, S., & Vercauteren, T. (2019). Aleatoric uncertainty
  estimation with test-time augmentation for medical image segmentation with convolutional neural networks.
  *Neurocomputing*, 338, 34–45.
- Wasserthal, J., et al. (2023). TotalSegmentator: Robust segmentation of 104 anatomic structures in CT images.
  *Radiology: Artificial Intelligence*, 5(5), e230024.
