# Report notes: G2 user study and interface improvements

| | |
|---|---|
| **Owner** | Rasmus |
| **Branch** | `rasmus/user-study` |
| **Where the details are** | [docs/tasks/g2_user_study.md](../tasks/g2_user_study.md), [docs/study/](../study/), `results/study_kits/` |
| **Last updated** | 2026-11-30 (study done: 8 participants; locked primary analysis n = 4 (P01–P04, 2026-11-24), post hoc extension n = 8 (P01–P08, 2026-11-29)) |

How to fill this in: [README.md](README.md). Notes, not report text. Every number with its interval and file path.

## 1. What was done

Question: does showing the model's uncertainty heatmap help people correct the AI's kidney outline faster?

- Data: 6 study scans and 1 practice scan from kits100 (`study_kits_v2`: case_00045, case_00406, case_00260 /
  case_00470, case_00546, case_00184; practice case_00236), chosen by a fixed rule on Dice and wrong volume
  (`configs/study.yaml`, `selection:`), cropped around the kidneys.
- Method: within-subject. Each participant corrects all 6 scans in our review interface, 3 with the heatmap and 3
  without, after a guide and a practice scan. Scans 1–3 / 4–6 form two blocks; which block gets the heatmap, and
  which condition comes first, is balanced over 4 participant types set by the ID number. 5 minutes per scan.
- Outcomes: Dice gain per minute ((Dice after − Dice before) / minutes, H1, primary), raw NASA-TLX after each block
  (H2, tested only if H1 holds), SUS once at the end (descriptive).
- Test: Wilcoxon signed-rank on the per-participant difference (with − without), two-sided, α = 0.05, exact
  p-value; rank-biserial r and mean difference with 95 % bootstrap CI always reported.
- Fixed beforehand: [docs/study/analysis_plan.md](../study/analysis_plan.md), locked 2026-11-18 11:35 in commit
  `17286c8`, before any participant. Changes after the lock (before P01, no data seen) are listed in the plan under
  "Changes after locking"; sessions run commit `42d404d`.
- Participants: lay people without medical imaging training who have not seen the project; no group members.
- Extension: one more block (P05–P08) decided 2026-11-29 after the n = 4 result, before any new session; analyzed
  once as post hoc n = 8 (`scripts/analyze_study_extension.py` → `results/study_kits/extension_n8/`). The n = 4
  result stays the primary one.

## 2. Results

Analysis run once on 2026-11-24 as locked; 4 participants (P01–P04, one complete block), 24 corrected scans, no
exclusions (`results/study_kits/study_exclusions.csv` empty). All locked unless marked exploratory.

- **H1, Dice gain per minute:** with heatmap 0.0066, without 0.0125; difference −0.0059, 95 % bootstrap CI
  [−0.0127, −0.0013]; rank-biserial r = −1.0 (all 4 lower with the heatmap); exact Wilcoxon p = 0.125 (the smallest
  possible with 4 pairs) → **not supported** (`results/study_kits/study_tests.csv`).
- **H2, raw NASA-TLX:** 32.1 with vs 34.6 without, difference −2.5, CI [−11.5, 7.7]; **not tested** (H1 not
  supported; fixed sequence) (`study_tests.csv`).
- Exploratory: Dice after 0.853 vs 0.856; Dice gain per scan 0.012 vs 0.015; median minutes per scan 1.4 vs 0.9; no
  timeouts; 1 unchanged scan (with heatmap); heatmap on for a median 99.9 % of the time (`study_conditions.csv`,
  `study_tests.csv`).
- Exploratory, SUS: mean 76.3, 95 % bootstrap CI [52.5, 92.5], median 85; per participant 95, 90, 80, 40
  (`study_sus_summary.csv`, `study_sus.csv`).
- Per participant difference (with − without): −0.0045, −0.0003, −0.0159, −0.0029 (`study_participants.csv`).
- Note: the bootstrap CI excludes 0 while p = 0.125. With 4 participants the bootstrap interval is unreliable (it
  can only resample 4 values); the locked test is the Wilcoxon p.

Pilot (T01, 2026-11-03, not analyzed, old scans `study_kits_v1`; source: task document, step 3):

- All 6 scans ended with Done, none hit the 5-minute limit; times 30–110 s per scan; session about 14 minutes.
- 3 of 6 scans were saved unchanged (0 strokes): case_00259, case_00460, case_00554.
- Scan 1 got slightly worse (Dice 0.847 → 0.835); scans 5 and 6 improved (0.888 → 0.910, 0.723 → 0.783).

Post hoc extension, n = 8 (decided 2026-11-29 after the first result, so not the primary result; run once on
2026-11-29 into `results/study_kits/extension_n8/`, same code, config and scans; P05–P08 run by Rasmus on one
computer, in person, no exclusions):

- **H1, Dice gain per minute:** with 0.0098, without 0.0115; difference −0.0017, CI [−0.0073, 0.0041];
  r = −0.22; exact Wilcoxon p = 0.64 → not supported. 3 of 8 gained more with the heatmap (P05, P06, P07).
- **H2, raw NASA-TLX:** 34.4 vs 37.6, difference −3.2, CI [−11.7, 5.3], p = 0.46; not tested (H1 not supported).
- Exploratory: Dice after 0.852 vs 0.853 (p = 0.38); minutes per scan 1.00 vs 0.97 (p = 0.84).
- Per participant difference P05–P08: 0.0052, 0.0134, 0.0006, −0.0090.
- Exploratory, SUS (n = 8): mean 73.8, 95 % bootstrap CI [60.6, 85.9], median 81.2; P05–P08: 82.5, 62.5, 52.5,
  87.5 (`extension_n8/study_sus*.csv`). Comments P05–P08: blue marks on the slice bar unclear; bigger brush; a way
  to select an area instead of filling it; "very nice".
- Session length (from the scan logs, `extension_n8/study_scans.csv`): median seconds per scan P01 121, P02 130,
  P03 18, P04 54, P05 61, P06 36, P07 20, P08 18. P05–P08 ran back to back on one computer: starts 15:07, 15:19,
  15:28, 15:32 UTC, 1–3 minutes between the end of one session and the start of the next.

## 3. What it means, and what it does not show

- No sign that the heatmap helps lay people correct faster: all 4 gained less Dice per minute with it, and the
  workload was about the same. With n = 4 this is not evidence that it hurts either: the test cannot reach
  p < 0.05, and the result is reported descriptively, as the plan said before the data.
- Possible reasons, from the comments (not tested): the blue line made one participant feel he "had to color it";
  three did not understand the blue marks on the slice bar; red and blue together made details hard to see.
- The interface itself was rated above average (SUS 76; ~68 is commonly read as average), with one low score (40).
- This matches G1's finding that the heatmap mostly marks the edge of the outline (next point).

Already clear from the design and the pilot:

- The heatmap mostly marks the edge of the AI's outline: on the development set the 10 % most uncertain voxels hold
  43 % of the wrong voxels near the kidney, the 10 % closest to the edge hold 41 % (`results/kits100/heatmap_eval_dev_summary.csv`,
  `top_entropy`; pilot plan). So "does it help people" is a real open question, not a formality.
- The pilot is one person and says nothing about the effect; it only shaped the setup.

## 4. Limitations

- Few participants: sessions stop on 2026-11-23, original target was 16. With 8 the test has about 43 % power for
  d_z = 0.8 and 61 % for d_z = 1.0; with 4 it cannot reach p < 0.05 at all (smallest exact p = 0.125)
  (`results/study_kits/power_simulation.csv`). A non-significant result is weak evidence of no effect.
- Lay participants, not clinicians: errors that need anatomy knowledge may go unfixed in both conditions (the pilot
  found one demo scan "too imprecise to judge as a non-expert").
- Several computers and experimenters: each ID block of 4 runs on one computer and holds all 4 types, and every
  participant does both conditions on the same computer, so this adds noise, not bias. Computer, OS and
  trackpad/mouse are logged by hand.
- Only one pilot (a group member, who knew the project); no second pilot with the final scans and display.
- 6 scans, all from one dataset (KiTS23) and one model (TotalSegmentator).
- One round only: no tested version 2 of the interface.
- The n = 8 extension was decided after the n = 4 result was known, so it is post hoc.
- Very short scans in three sessions: P03 (in the primary n = 4), P07 and P08 have a median of 18–20 s per scan
  (P01–P02: about 2 minutes). Short scans mean few corrections, so Dice gain per minute there rests on little work.
  The session log has no note explaining it. Rasmus (experimenter) reports no deviations or problems in the P05–P08
  sessions.

## 5. Decisions and rejected alternatives

- 2026-11-04 — Heatmap display `contour` (thin line about 3 mm around the most uncertain voxels) instead of `full`
  (whole heatmap) or `top` (10 % most uncertain). Pilot: `full` together with the red mask hid the border between
  kidney/tumor and the tissue next to it; `contour` was "the best". Rule fixed before the pilot (pilot plan).
  `top_percent` and margin not tuned on the pilot.
- 2026-11-04 — Mask fill opacity 0.45 → 0.2 (outline unchanged): in all three displays the red fill hid what was
  under the mask; 0.2 judged "much better". Same in both conditions.
- 2026-11-04 — Time limit stays 5 minutes: no timeouts, all scans under 2 minutes (pilot plan rule).
- 2026-11-04 — Guide text: first sentence now says "including any tumor or cyst" (pilot was unsure at first).
- 2026-11-18 — New scans (`study_kits_v2`, `selection.dice_max` 0.90 → 0.88): the unchanged pilot scans had errors
  that were almost only a thin edge along the outline (a teammate's check against G1 numbers); a rule change before
  P01, not hand-picking.
- 2026-11-18 — One round instead of two (Build-Measure-Learn with a version 2): not possible before the
  presentation. Think-aloud dropped with round 2. SUS kept (cheap, standard).
- 2026-11-18 — Stopping rule: sessions until 2026-11-23, analyze only complete ID blocks (P01–P04, P05–P08, ...),
  so the balancing holds; independent of results.
- 2026-11-18 — Participants widened from "fellow students" to lay people without medical imaging training.
- 2026-11-18 — Sessions also on group members' own computers, IDs in blocks of 4 per experimenter; consent and SUS
  as Google Forms, nothing printed.

## 6. What went wrong, and surprises

- The first scan set was unsuitable: in the pilot 3 of 6 scans were not edited at all. Their errors were almost
  only a thin edge, which a lay person can neither see nor fix in 5 minutes, with or without the heatmap. That would
  have given about zero gain in both conditions on half the scans. Found by the pilot, fixed with a stricter rule.
- The pilot thought he had edited every scan; the logs showed no strokes on 3 scans. A browser test was added to
  rule out a saving bug (`tests/test_ui_browser.py::test_painting_is_saved_on_every_study_scan`, passes): nothing
  was lost. Lesson: trust the logs over memory.
- The red mask fill, not the heatmap, was the biggest visibility problem in the pilot.
- The study started later than planned (pilot 2026-11-03 instead of 2026-10-28), so the plan was adapted: fewer
  participants, one round, sessions on several computers.

## 7. Figures and tables for the report

- `results/study_kits/figures/study_gain_per_min.png`: one line per participant from without to with the heatmap.
  **Pick this one if there is room for only one.**
- `results/study_kits/figures/study_gain_per_min_diff_strip.png`: the same data as one dot per participant
  (with − without), wide format for the presentation slide (made 2026-11-24 for the slide; same numbers).
- Table: H1/H2 from `results/study_kits/study_tests.csv` (n, mean difference with CI, r, p).
- n = 8 (post hoc): `results/study_kits/extension_n8/figures/study_gain_per_min.png`, tables in
  `results/study_kits/extension_n8/` (made by `scripts/analyze_study_extension.py`).
- The strip figure is made by `scripts/plot_study_diff_strip.py` (default: the n = 4 data).
- Interface versions (screenshots, captions): `results/study_kits/figures/interface_versions/`,
  [rasmus_g2_background.md](rasmus_g2_background.md) section 2; `4a` next to `4b` shows the pilot's effect.
- Optional: the pilot table (task document, step 3) to show why the scans were changed.

## 8. Top 3 points for the report

1. No sign that the heatmap helps: with 4 lay participants, Dice gain per minute was lower with the heatmap for all
   4 (0.0066 vs 0.0125, difference −0.0059, p = 0.125, the smallest possible with n = 4); descriptive only. The post
   hoc n = 8 gives the same conclusion (0.0098 vs 0.0115, difference −0.0017, CI [−0.0073, 0.0041], p = 0.64;
   3 of 8 better with the heatmap).
2. The pilot changed the study before any data: thin-edge errors were invisible to a lay person (scans replaced),
   and the mask fill and heatmap display were changed so people can see what they correct.
3. The analysis was locked before the first participant; every change after that is dated and explained, and the
   stopping rule depends only on the date and IDs.

## 9. Contribution

- Ran the user study task (owner): pilot participant (T01), display comparison, decisions in section 5.
- Locked the analysis plan; recruiting and running sessions P01–P08; Google Forms for consent and SUS.
- Code and documents: SUS scoring and the stopping rule in `src/segreview/study_analysis.py` (with tests), the browser
  test for saving on every study scan, test updates for the new settings, session guide, consent form, `sus.md`,
  the n = 8 extension script, the strip figure script, interface-version screenshots and the background notes.

## 10. Specific to this part

- Pilots: one pilot (T01, Rasmus, 2026-11-03/04). Showed: time is enough; old scans had invisible thin-edge errors;
  red fill too strong; `full` heatmap hides the border; tumor instruction unclear at first. Changed: scans, mask
  fill, display, guide text (section 5). A short test run (T02, 3 of 6 scans) with the final scans showed no problems.
- Participants: 8 (P01–P04 primary, P05–P08 extension), all recruited and run by Rasmus; P01–P02 remotely on their own Windows PCs with a mouse
  (P01 in Firefox, kept by a decision before any results), P03–P04 in person on Rasmus's MacBook in Chrome. One
  earlier P03 was lost when the server stopped during scan 6 (excluded, ID reused); the last session day was moved
  from 2026-11-23 to 2026-11-24 because of it (before any results). P05–P08 on 2026-11-29, in person on Rasmus's
  MacBook with trackpad in Chrome; the first P05 attempt was restarted after the practice scan (no study scan saved,
  `excluded/P05_restart_1/`). An earlier P05 run by a group member on another computer (2026-11-18) was never
  looked at and is not used (analysis plan, "Changes after locking"). One SUS row typed as P07 is P06's (fixed by
  timestamp). Balancing: 4 types by ID number, analyzed only in complete blocks of 4.
- Feedback to changes: each change in section 5 came from a pilot observation; checked by the pilot looking at the
  same scans again (mask fill) or by comparing the three displays on the demo queue. Not checked with new
  participants (no round 2).
- What participants said (SUS comments, anonymous): the blue marks on the slice bar were not understood (3 of 4);
  wish for a tool that fills a circled area instead of painting it (2); the NASA-TLX performance scale
  ("perfect/failure") felt reversed (2); unclear what "Done" applies to; the blue line felt like pressure to paint
  ("I had to color it, otherwise I made a mistake"); red/blue made details hard to see; one did not know zoom
  existed; one thought only the first slice had to be checked. P05–P08 added: blue marks on the slice bar unclear;
  bigger brush; select an area instead of filling it; "very nice". These are the version-2 list.
