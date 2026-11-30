# Task: Run the user study — does the heatmap help people correct faster?

| | |
|---|---|
| **Owner** | Rasmus |
| **Contact / lead** | Bjørn (lead; not part of running the study) |
| **Branch** | `rasmus/user-study` |
| **Created** | 2026-10-20 |
| **Status** | Steps 1–8 done (analysis 2026-11-24); step 9: presentation 2026-11-25 |
| **Way of working** | Independent: Rasmus runs the study and makes its decisions. The task is large enough to keep going without waiting for new instructions; questions to Bjørn or the group are welcome, and keep the group posted. |
| **Deadlines** | Pilot run by **2026-10-28** · analysis plan locked before the first participant · study in weeks 9–10 (**2026-11-02 – 11-13**) · analysis done by **2026-11-18** (before the final presentation 2026-11-25) · **revised 2026-11-18:** sessions until 2026-11-23, analysis 2026-11-24, report notes 2026-11-20 |

This document is the task description **and** the working notes. Whoever works on the task updates it after every
step: tick the box, write the date and what was done, and update "Where we are" at the bottom. Then anyone in the
group, or a new chat, can see the status and continue.

---

## 1. The idea in plain words

G2 is the part of the project with real people. Participants correct the AI's kidney outline in our review
interface, 3 scans **with** the uncertainty heatmap and 3 **without**. We measure how much they improve the outline
per minute (Dice gain per minute) and how demanding it felt (NASA-TLX). **Question: does the heatmap help people
correct faster?**

Why it is a real open question: an analysis on 2026-10-19 showed that the heatmap mostly highlights the edge of the
outline, and that simply "looking at the edge" would work almost as well. It may still help people, or it may not.
Both answers are results for the report. See [PROJECT_LOG.md](../../PROJECT_LOG.md) (2026-10-19).

## 2. Starting points

Everything needed to run the study already exists. Do not rewrite it; use it and improve it where the pilot shows
a problem:

- How to start the interface, test ids (T01 …) and cleanup: [README.md](../../README.md) (Quick start, "Review interface").
- [docs/study/pilot_plan.md](../study/pilot_plan.md) — what the pilot must answer, what to note, and decision rules
  agreed before the pilot (heatmap display mode, time limit).
- [docs/study/session_guide.md](../study/session_guide.md) — how to run a session, the script to read, what to do if
  something goes wrong, the session log.
- [docs/study/consent_form.md](../study/consent_form.md) — still has `[contact e-mail]` and `[date]` to fill in.
- [docs/study/analysis_plan.md](../study/analysis_plan.md) — hypotheses and tests; its "Lock" table is filled in after
  the pilot and **before the first real participant** (P01).
- Analysis: `uv run python scripts/analyze_study.py --config configs/study.yaml` (run once, after the last session).
- General rules: [CONTRIBUTING.md](../../CONTRIBUTING.md). Participant data never goes in git.

Specific to this task:

- The study runs in **Google Chrome on a MacBook with a trackpad**. Use one Mac for all sessions if possible (same
  screen, same speed).
- **Group members can only be pilot participants**, never real participants (they know the design).
- **No peeking:** do not look at results before the last session; do not change settings after P01.
- Recruit at least **16 participants** (a multiple of 4), plus 2–3 spare. Rasmus leads recruiting and the sessions
  and asks the group for help when it is useful.

## 3. Steps

Tick each box when done and write the date and a short note under it.

- [ ] **1. Get started.** Install the project (`uv sync`) and run `uv run pytest`. Get the prepared study
  folder `data/study/study_kits/` (about 280 MB) from the group's OneDrive (folder "delte store filer", `study_kits.zip`) and unzip it so it lands in `data/study/study_kits/`.
  Do **not** run `prepare_study.py` yourself: it needs the locked kits100 model output, and everyone must use exactly
  the same prepared scans. Then try the demo queue and one test session (T01).
  Read the pilot plan and the session guide. Be able to explain G2 in two sentences.
  *Notes:* 2026-10-28: `uv sync` OK. `study_kits.zip` unzipped to `data/study/study_kits/` (282 MB, without the
  `__MACOSX` files): 6 study scans, 1 practice scan (case_00184), 10 queue scans, heatmap `entropy`. `uv run pytest`:
  159 passed with the kits in place (one earlier run had 6 errors that did not come back; probably flaky browser
  tests, watch for it). Server started with `--no-browser` and checked over its API: settings (`full`, 5 min), demo
  queue, T01 plan (scans 1–3 without, 4–6 with heatmap), heatmap refused (403) in the "without" condition and
  ground truth refused for all study scans. The hand click-through in Chrome is skipped on purpose: Rasmus is the
  pilot participant and has not seen the interface, so he must not see it before the pilot.
  G2 in two sentences: participants correct the AI's kidney outline on 6 scans, 3 with and 3 without the
  uncertainty heatmap, and we compare Dice gain per minute and NASA-TLX between the conditions. It tells us whether
  the heatmap helps people correct faster, which is open because the heatmap mostly marks the edge of the outline.

- [x] **2. Plan the pilot.** Agree on a pilot participant from the group who has not used the interface, a time and a
  place. Decide which heatmap display modes the pilot tries (see the pilot plan).
  *Notes:* 2026-11-03: Rasmus is the pilot (has not used the interface), on his own MacBook with Chrome and trackpad.
  No separate experimenter: Rasmus ran it alone, so there are no live observations, only the logs and the interview.
  T01 with `full`; the mode comparison on the demo queue afterwards.

- [x] **3. Run the pilot (by 2026-10-28).** Follow the pilot plan; take notes in its observation form; ask the
  interview questions. Use a T id. Clean up test data afterwards.
  *Notes:* 2026-11-03 (6 days late), T01, `full`, 5 min per scan. Whole session 16:38–16:52 (about 14 min, without
  consent and debriefing). Flow guide → practice → answer → 3 scans → TLX → 3 scans → TLX → end worked; all files saved.

  | # | Scan | Condition | End | Time (s) | Strokes | Dice before → after |
  |---|------|-----------|-----|---------:|--------:|---------------------|
  | 1 | case_00470 | without | done | 110 | 14 | 0.847 → 0.835 |
  | 2 | case_00259 | without | done | 46 | 0 | 0.897 → 0.897 |
  | 3 | case_00460 | without | done | 30 | 0 | 0.890 → 0.890 |
  | 4 | case_00554 | with | done | 44 | 0 | 0.892 → 0.892 |
  | 5 | case_00438 | with | done | 76 | 9 | 0.888 → 0.910 |
  | 6 | case_00426 | with | done | 95 | 13 | 0.723 → 0.783 |

  No timeouts. Only adding, never erasing; on scan 1 the added voxels were mostly outside the kidney.
  Interview: time was enough; hardest was the last scan (several "bubbles" on one tumor); the blue map made it
  easier; at the start unsure whether to mark kidney only or kidney and tumor, the task text ("including any
  tumor") answered it; the trackpad worked very well; TLX questions clear. The pilot believes he edited every scan
  and could see errors, but cannot remember which scans 2 and 4 were.
  Scans 2–4 have no stroke events at all and unchanged masks. To rule out a bug, a new browser test paints on all 6
  study scans across the scan changes and the questionnaire (`test_painting_is_saved_on_every_study_scan`): it
  passes, so most likely nothing was painted there, not lost.
  Mode comparison (2026-11-04, demo queue scans 1–2 `full`, 3–4 `top`, 5–6 `contour`): `full`: the blue together
  with the red made it hard to see the border between kidney/tumor and the tissue next to it (pilot turned the
  heatmap off and used High contrast). `top`: easier to see what lies behind; scan 4 was good, scan 3 hard to judge
  (outline looked imprecise, "not expert enough to correct it"). `contour`: "the best so far". In all modes the red
  fill (`mask_opacity` 0.45) hid the tissue under the mask. Tried 0.2 on the same scans: "MUCH better".
  T01 data and demo-queue edits deleted afterwards (`clean_test_data.py`).

- [ ] **4. Decide from the pilot.** Using the decision rules in the pilot plan, propose: heatmap display mode, time
  limit per scan, and any fixes to the interface or the session script. Write the proposal and the reasons here and in
  the log, and tell the group. Rasmus decides; ask the group if a choice is unclear.
  *Notes:* 2026-11-04, decided (see section 5): time limit 5 min, `heatmap_display.mode: contour`,
  `viewer.mask_opacity` 0.45 → 0.2. Four tests assumed `full` or the old opacity; they now test against the config
  (160 passed). Guide screen: the first sentence now says "covers the kidneys exactly, including any tumor or
  cyst" (before, it only came further down the list); the session guide already answers the question. Still open
  before step 5: (b) a second pilot T03 (heatmap first) with `contour`, if a group member who has not seen the
  interface is available, (c) are the errors on the study scans visible enough (section 6)?

- [x] **5. Lock the analysis plan.** Fill in the "Lock" table in `docs/study/analysis_plan.md` (date, who, commit,
  display mode, time limit, study scans), commit it, and from now on change nothing in the setup.
  *Notes:* 2026-11-18 11:35, locked by Rasmus in commit `17286c8e3953`: `contour`, 5 min, `study_kits_v2`, last session
  day 2026-11-23, complete groups of 4. Before the lock: participants widened from "fellow students" to lay people
  without medical imaging training who have not seen the project; consent form contact and deletion date
  (2026-11-23) filled in; a short test run (T02, 3 scans) showed no problems and was deleted.

- [ ] **6. Recruit and schedule.** Fill in the consent form placeholders, print forms, book rooms, make a schedule for
  weeks 9–10 that the group can sign up to run, and agree where session data are backed up (not git). Track:
  confirmed participants per person.
  *Notes:*

- [ ] **7. Run the study (weeks 9–10).** Sessions P01, P02, … in order. After each day: back up the session data and
  write the session log (no results, only whether the session was complete and any problems).
  *Notes:*

- [ ] **8. Analyze (after the last session, by 2026-11-18).** Run the analysis script once, exactly as the locked plan
  says. Write the main numbers and the figure path in the log and in section 4.
  *Notes:*

- [ ] **9. Present to the group** (5 minutes): what we did, what came out, what it means.
  *Notes:*

## 4. Results summary

2026-11-24, analysis run once as locked, n = 4 (P01–P04). H1 Dice gain per minute: 0.0066 with vs 0.0125 without
heatmap, difference −0.0059 (95 % CI −0.0127 to −0.0013), r = −1.0, p = 0.125 → not supported (smallest possible p
with 4). H2 NASA-TLX 32.1 vs 34.6, not tested. SUS 76.3 (CI 52.5–92.5). Files: `results/study_kits/`, figure
`results/study_kits/figures/study_gain_per_min.png`. Details: report notes.

## 5. Decisions made in this task

*(Date — decision — why. Also add each one to PROJECT_LOG.md.)*

- 2026-10-28 — Rasmus is the pilot participant (T01); another group member runs the session — Rasmus has not used
  the interface, and pilots must be group members who have not seen it. So he skipped the hand click-through in step 1.
- 2026-11-04 — Time limit stays 5 min — no scan hit the limit, all ended under 2 min (pilot plan rule).
- 2026-11-04 — Heatmap display `contour` — the pilot found `full` covering the border and preferred `contour`;
  the pilot plan's rule then takes the preferred mode. `top_percent` and `contour_margin_mm` unchanged (not tuned on
  pilots). One pilot only.
- 2026-11-18 — Study scans `study_kits_v2` (study: 00045, 00406, 00260, 00470, 00546, 00184; practice 00236),
  `selection.dice_max` 0.88 — the v1 scans that the pilot left unchanged had errors that were almost only a thin
  edge along the outline (group's check against G1 numbers); a rule change, not hand-picking, before P01. The v1 set
  is kept in `data/study/study_kits_v1/`.
- 2026-11-18 — One round, not two — the study is two weeks late and the presentation is 2026-11-25; a round 2
  with a version 2 of the interface is left for after the presentation, if at all. Think-aloud dropped with it.
- 2026-11-18 — SUS added (10 standard items after each session, `docs/study/sus.md`), reported descriptively.
- 2026-11-18 — Stopping rule: sessions until 2026-11-23, analyze the largest multiple of 4 complete participants
  in ID order (`analysis.complete_groups_only`) — replaces the target of 16, which cannot be reached; fixed before
  P01 and independent of results. At least 8 are needed for the test to be able to reach p < 0.05.
- 2026-11-04 — Mask fill `mask_opacity` 0.45 → 0.2, outline (2 px) unchanged — in all three modes the fill hid the
  tissue under the mask; 0.2 tried on the same scans and judged much better. Same in both conditions.

## 6. Questions for Bjørn or the group

*(Write questions here and tell Bjørn or the group.)*

- 2026-11-04 (group): In the pilot, 3 of 6 study scans (case_00259, case_00460, case_00554, Dice 0.89–0.90 before)
  were not edited at all, and the pilot found one queue scan too imprecise to judge as a non-expert. Are the errors
  in the study scans visible enough for lay participants? Changing scans needs a new shared `study_kits.zip`
  (`prepare_study.py` with the locked kits100 output): who would do it, and is it worth it given one pilot?
- 2026-11-04 (group): Is anyone who has not seen the interface available for a second pilot (T03)?
  - Answered by the group: (1) a teammate rebuilt the scans with `selection.dice_max` 0.90 → 0.88, so scans whose
    error is only a thin edge drop out (`study_kits_v2.zip`); (2) use the first recruit as pilot, or skip the second
    pilot. Also proposed: two rounds (Build-Measure-Learn), SUS, problem list → hypotheses, think-aloud.

## 7. Where we are

*(Update at the end of every work session: date, last finished step, what is half done, the next concrete action.
A new chat starts by reading this section.)*

- 2026-10-20: Task created. Next action: step 1.
- 2026-10-28: Step 1 done (click-through skipped, see notes). Next action: steps 2–3: Rasmus is the pilot
  participant, so another group member who knows the interface runs the session as experimenter (session guide,
  observation form) as T01 with `full` (deadline today).
- 2026-11-03: Pilot T01 run (steps 2–3). Half done: the mode comparison on the demo queue. Next action: mode
  comparison, then step 4 (proposal), then clean up T01. P01 cannot start before step 5 (lock).
- 2026-11-04: Step 3 done (incl. mode comparison), step 4 mostly decided: 5 min, `contour`, mask fill 0.2.
  Guide text clarified (tumor/cyst). Next action: ask the group the two questions in section 6;
  then second pilot (if possible) and step 5 (lock). The study weeks have started (2026-11-02): P01 is delayed
  until the lock. Note: the pilot plan's rule for "too hard" scans says to rerun `prepare_study.py`, but
  that is no longer allowed locally (shared kits); if that rule fires, ask the group who rebuilds `study_kits.zip`.
- 2026-11-18: Main merged in (tests pass on Mac). `study_kits_v2` unzipped (v1 kept as `study_kits_v1`); config
  `dice_max` 0.88; SUS and the stopping rule added to the plan, the session guide and the analysis code (192 tests
  pass). Next action: Rasmus does a short test run (T02) with the new scans; fill in the consent form contact and
  date; then lock the analysis plan (step 5) and start P01. Report notes due 2026-11-20.
- 2026-11-18 11:35: Step 5 done, analysis plan locked (`17286c8e3953`). Nothing in the setup changes from now on. Next
  action: sessions P01, P02, ... until 2026-11-23 (at least 8 for a testable result; Rasmus expects to find 4, the
  group helps); report notes by 2026-11-20; analysis once on 2026-11-24.
- 2026-11-18 (after the lock, before P01): sessions also at home on group members' computers. IDs in blocks of 4
  per experimenter (Rasmus P01–P04), stopping rule changed to complete ID blocks, computer/OS/input in the session
  log, session folders in OneDrive `delte store filer/g2_sessions/`, usability problems with severity 0–4 in the
  log (for the report's version-2 list). Consent and SUS as Google Forms (links in the session guide). All in the
  analysis plan under "Changes after locking".
- 2026-11-23 21:22: P01, P02 complete; P03 lost (server stopped during scan 6 on 2026-11-18, participant could not finish;
  `excluded/P03_stopped/`, ID reused). Last session day moved to 2026-11-24 (analysis plan, "Changes after
  locking"). Next action: run P03 and P04 on 2026-11-24 (server started by Rasmus in his own Terminal); ask about
  P05–P08; analysis 2026-11-24 evening or 2026-11-25 morning.
- 2026-11-29 11:57: Extension decided before any new session (analysis plan, "Changes after locking"): block P05–P08 = four new
  participants run by Rasmus on one computer; the group member's earlier P05 (another computer, results never
  looked at) is not used, and its SUS row is dropped. Primary result stays n = 4; n = 8 reported as post hoc next to it. Next
  action: run P05–P08, then analyze once into
  `results/study_kits/extension_n8/`.
- 2026-11-29: P05–P08 complete (Rasmus, one computer, in person; first P05 attempt restarted after the practice
  scan, `excluded/P05_restart_1/`). n = 8 analysis run once into `results/study_kits/extension_n8/`: H1 p = 0.64,
  not supported (n = 4 locked: p = 0.125). Next action: export SUS form again and add SUS for P05–P08.
- 2026-11-30: extension script and strip-figure script added (reproduce the committed outputs byte for byte);
  report notes updated to n = 8.
- 2026-11-29: SUS for P05–P08 added (n = 8 mean 73.8; one P06 row typed as P07, fixed by timestamp). Background
  theory and interface-version screenshots for the report: `docs/report_notes/rasmus_g2_background.md`,
  `results/study_kits/figures/interface_versions/`.
