# CLAUDE.md — ECHO (Dyadic SLT v2)

**ECHO** (Earlier Conversation Helps Output): **dyadic ASL → English translation with interaction
memory**. Dataset name: **DyadASL**. Paper working title: *ECHO: Interaction Memory for Dyadic
Sign Language Translation*. (Replaces the old placeholder "DyMem" for the method.)
The full plan is in `docs/PLAN.md`; this file is the short version plus the rules for working here.

## Working rules
1. **Explain in plain language**, with a small example where it helps.
2. **Small changes per turn.** One focused change at a time; no large rewrites.
3. **Test before pushing.** Run `pytest tests/` and make sure it passes before every push.
4. **List the changed files at the end of every turn** (added / modified / deleted).
5. **Never drop a step, tag or analysis without asking the user first.**
6. **No access to ASL experts or Deaf signers.** For any step that needs ASL knowledge, look for a
   way to do it without an expert (automatic proxy, visual comparison a non-signer can do,
   English-side evidence), and say in the paper how it was done.
7. Push to GitHub; the user runs `git pull` on the server. No zip files.
8. **Only do what the user asked for or approved.** Never start work the user has not asked for or
   approved. Once something is approved, do it without asking again. Ask only when there is a real
   decision to make, and explain the options in plain language before asking.
9. **Annotation-first.** The annotations (annotator 2 and the tool) are the source of units, times,
   signers and English text. Transcripts are not used to judge or fill in the annotations
   (approved by the user and switched on 2026-12-02: the merge and the review page no longer
   read transcripts; review section B "missing lines" is gone).
10. **Commands only when the user is ready for them** (user, 2026-12-09). Do not end every reply with
    run commands; they bury the discussion. Give them when the user asks or says they are ready to run.
11. **Commands start with `git pull`**, never with `cd` (user, 2026-12-10).
12. **Plain, short language** (user, 2026-12-10): simple words a non-specialist understands; give context
    only where it is needed; no long explanations. **Give the full picture** (user, 2026-12-11): when raising
    a point, state (1) the fact or finding, (2) why it matters for this project, (3) what to do. Do not leave
    out the key fact the user needs to judge it.
13. **Plan before fixing** (user, 2026-12-10): when a step keeps producing new mistakes, stop patching case
    by case. List the possible failure types, test the method on a fixed sample, decide, then build.
14. **Progress output in every long-running script** (user, 2026-12-10): print progress while it runs
    (done / total, time so far, time left), with flush, so the user can see it is working.
15. **No `tmux` and no `tee` in commands** (user, 2026-12-15): give the plain command only.
16. **Review my own code before giving run commands** (user, 2026-12-15): read every changed function again,
    check it against the configs and earlier runs (e.g. saved run configs), and run the tests in both setups.
17. **Commands in markdown, ALWAYS** (user, 2026-12-15; repeated 2026-12-19, never skip): every command goes in its
    own fenced ```bash code block, never inline or in plain text; numbered steps, each with one line saying what it does
    above its block; step 1 is `git pull` (rule 11). Applies to every reply that contains a command.
18. **Pre-flight checklist before every new stage or dataset** (user, 2026-12-16), results shown to the user before
    any run command: (1) leakage: no dyadic valid/test video and no benchmark test video in any training data of this
    stage or earlier; (2) missing data: targets without features or dropped by length limits, per split; (3) precision:
    every new code path that runs in training is tested under bf16, not only fp32; (4) GPU memory check on the heaviest
    batch; (5) paths: configs read the intended lists, start from the intended checkpoint, no run folder overwritten.
19. **User decisions are final** (user, 2026-12-19). Before answering, check the **Decision log** below. Never re-open,
    re-frame or change a recorded decision (or call it a "consequence"/side effect) without the user asking; record
    every new decision there the same turn it is made. No jargon (e.g. "lean"): say it in plain words.

20. **Do exactly what the user says, nothing more (user, 2026-12-20, after an unapproved compressor change cost runs):**
    build and run exactly what the user specified. No own changes, additions or "improvements" to a method, design or
    plan. Give opinions or suggestions ONLY when the user asks for them.
21. **Everything that is run is recorded in a log file** (user, 2026-12-29): every script that prints results saves its
    output by itself (`eval/runlog.py`: `logged(main)` -> `runs/logs/<date>_<time>_<script>.txt` with the command, the
    code version and everything printed). Every new script must use it.
22. **It is the user's paper: ask first, or at least say what is happening** (user, 2026-12-29). Never decide on the user's
    behalf (which set a result is reported on, what is left out, what is not run). A missing result, a step not planned
    or a choice made while building is told to the user the same turn, before it goes into the paper.

## Decision log (user decisions, newest first; final unless the user changes them)
- 2026-12-31 **Figure 1 example checked (user, 23:18):** `9LlNeZVUZPg__8`: both predictions match the saved test outputs of
  the two final models word for word (no memory: "Hello, my name is Annabelle. I'm from Concord, New Hampshire."; THREAD:
  "Hello, my name is Annabelle and I'm from Maryland. I'm a sophomore at Maryland School for the Deaf (MSD)."). Memory =
  1 entry (the host's turn 1, four segments). Reference NLL of the 35 tokens: THREAD 79.7, THREAD without memory 111.6,
  with another conversation's memory 102.5, no-memory model 110.0.
- 2026-12-31 **Turn count = 496 test turns (user, 19:18):** a back-channel is its own turn, as in the main results table
  (one output per turn). The paper uses this count everywhere: turns 1,500 / 171 / 496 = 2,167 (dataset_stats.py
  'Conversational turns'); the annotated-turn count (480) is not used.
- 2026-12-31 **Dataset tables (user, 13:22): `data/dataset_stats.py`** fills the four tables from the lists the models use
  (configs/data_dyadic.yaml) and only segments with stream files (train 2,239 / valid 317 / test 730; never 740).
  Choices made while building, to be confirmed by the user: turn = one signer's segments in one annotated turn (the
  unit scored on test, so a back-channel inside another's turn is its own turn; the annotated-turn count is printed too);
  turn duration = sum of its segments; question / overlap / back-channel = make_tags tags on the turn (answers_partner of
  its first segment, the other two on any segment); recurrence = content words / names by corrected_kind whose lemma is
  in a preceding turn (dist >= 1), every occurrence counted; hosts from the split meta; interview duration = first to last
  annotated unit. Topics, format and collection period are not in the data.
  Fix (18:51, first output): signers were counted by LABEL (199 'signers', 190 'guests': "Renca Dunn" / "RENCA DUNN",
  "CJ Jones" / "CJ JONES", hosts under full names as guests). Now labels -> person ids with signer_names.csv, as the
  split; several-people labels not counted; hosts / guests / other over the segments' signers; unconfirmed name rows
  listed. Every other number of that output stays as it was.
  **Result (user, 19:06; code 0ce595e):** conversations 86 / 12 / 28 = 126; unique signers (persons) 125 / 18 / 42 =
  179; turns (scored unit) 1,500 / 171 / 496 = 2,167 (annotated turns 1,433 / 159 / 480 = 2,072); multi-segment 259 / 42 /
  99 = 400; segments 2,239 / 317 / 730 = 3,286; hours 12.47 / 1.76 / 3.92 = 18.16; words 100,884 / 13,074 / 32,266 =
  146,224; vocabulary 6,567 / 2,127 / 3,422 = 7,814; hosts 3, guests 171, other 5; interview mean 9.5 / median 8.7 min.
  Table 2 and 3 as in the output. Open: signer_names.csv line 101 is broken ('check' -> Alex, no videos); 13 labels
  still 'check' (incl. "Long" merged with "DCARA staff representative B"); possible same person under two ids
  (Arturo Ruvalcaba, Nogueras / Stephanie Nogueras). Turn count: 496 (user, 19:18).
  Correction (19:12): the 'VIDEO:name' ids (Arturo Ruvalcaba, Stephanie Nogueras, Mindi Failing, ...) were made by
  dataset_stats.py, not by signer_names.csv: labels missing from the table (it predates the review's new spellings) each
  became a new person per video. Now matched to the table by spelling (case / spaces ignored), else one person per
  spelling; the script lists these labels. Signer / guest counts to be rerun.
- 2026-12-31 **Retrieval check run again, centred as the model (user, 12:44).** The 12-21 check
  (`eval/retrieval_check.py`) removed each PERSON's mean over all their units in the split (later turns and other
  conversations included); the trained model removes each ROLE's mean over the target's own earlier turns only. So the
  12-21 '-signer' numbers (window + signer 0.82, own-signer share 52-56%) are not the trained method's; the rows
  without mean removal (window 0.81, whole turn 0.79, recency 0.64, random 0.67) were not affected. Now
  `--centring history` (default) = the model's way; `--centring split` keeps the old way. New: 95% bootstrap over
  conversations per method and differences vs window + signer. Test: the check picks exactly the turns of
  model/memory.py retrieve_picks on random data (fails without the centring). Still different from the model: the check
  uses the stored original SHuBERT features, the model picks with 2a's SHuBERT. Compared: whole turn vs 2 s windows x
  mean removed or not, + recency and random; NOT compared: window sizes, layers, other ways to combine window scores.
- 2026-12-30 **Result: no history + persistent tokens (user, 13:22), test:** BLEU-1..4 49.47 / 32.60 / 22.68 / 16.39, chrF 43.61,
  ROUGE-L 39.16, BLEURT 0.517, NLL/word 2.910; vs THREAD BLEU-4 -0.36 [-0.71, +0.01], BLEURT -0.007 [-0.011, -0.003],
  NLL/word +0.065 [+0.046, +0.085]. NLL/word: no memory 2.920, persistent only 2.910, history only 2.878, both 2.845.
- 2026-12-30 **Persistent-token control (user, 12:51):** only `dyadic_nomem_persistent_qwen` is run (memory check, training,
  test); `dyadic_nohistory_samebatches_qwen` is not run.
- 2026-12-30 **Both reruns done (user, 12:48).** Gain/word for words mentioned only in earlier turns: all 0.292 [0.221, 0.362],
  names 0.980 [0.637, 1.323], content 0.174 [0.140, 0.205]; regression without same-turn repeats 0.220 [0.160, 0.297]. Text
  memory: 22.79% repeated = 0.11 also in the reference + 22.69 not (video + text 7.30 = 0.10 + 7.20; without the 8 run-on
  outputs 24.4%).
- 2026-12-30 **Reporting details (user, 12:38-12:40).** (1) The 22.8% counts every generated 4-word sequence, incl. those the
  reference also has; `output_checks.py` now splits it (THREAD 1.09 = 0.09 in reference + 1.00 not; no memory 0.07 + 0.50;
  references 0.50 against earlier references; text memory: rerun needed). (2) Names mentioned only in earlier turns +9.2 [3.7,
  13.9] (n 446) already used the corrected names; the gain/word for such words needs `2.mentions` again (12:04 run used older
  code). (3) Confirmed 373 / clean history 586 are of the 730; with an NLL 328 / 539 of 676. (4) 130 segments > 30 s are
  generated in parts, THREAD remembers the earlier parts (76 of them among the 676); without them the recovery result holds
  (names +11.5 / +7.5, only earlier turns +9.9 [3.2, 16.0]). To be stated in the paper.
- 2026-12-30 **Results of the reruns (user, 12:32).** Names corrected, gain/word 1st / 2nd / 3rd+: SignDyad 0.064 / 1.075 / 0.969,
  content 0.014 / 0.156 / 0.203; OpenASL names 0.007 / 0.285 / 0.614. Word recovery, names: +0.2 / +9.9 [4.2, 16.0] / +8.3
  [1.6, 14.0]; content +0.0 / +1.8 [-0.6, 4.1] / +3.3 [0.6, 5.9]. Masking with the SAME turns: none 0.069, face 0.099, body
  0.135, hands 0.243 (picked again: 0.097 / 0.131 / 0.219; only hands differs, -0.024 [-0.036, -0.013]). Text memory: 22.8% of
  its 4-word sequences repeat its own earlier translations (THREAD 1.1, reference 0.3), 120 words per 100; BLEU-4 vs THREAD by
  earlier turns 0: 31.05/30.46, 1-3: 13.91/14.93, 4-10: 13.98/16.50, 11+: 11.73/15.58. Titans test: BLEU-4 16.32, chrF 43.00,
  ROUGE-L 38.62, BLEURT 0.519, NLL/word 2.871 (vs THREAD BLEU-4 -0.43 [-0.77, -0.04]).
- 2026-12-30 **Paper: only numbers that are used (user, 12:29).** 8 pages, not a report: no annotated-but-unused counts. The 740
  / 484 are not in the paper; usable segments are train 2,239 / valid 317 / test 730 (3,286). Evaluation text = 496 test
  outputs and NLL for segments up to 60 s, no chain of counts. Same rule for every section.
- 2026-12-30 **Six points of the user before the results section is final (11:55).** (1) Dataset section: test 740 segments /
  484 turns (the 484 include 2 turns with only context segments; a back-channel inside a turn is not its own turn). Scored:
  730 segments (4 hidden signing, 4 no usable crop, 2 empty features left out) = 480 turns, 496 outputs (16 back-channels
  scored apart); NLL on 444 outputs / 676 segments (<= 60 s). The dataset did not change. (2) Text memory: own translations,
  turn by turn, in NLL and generation; `eval/output_checks.py` looks at length, brevity penalty, repetition, copying, scores by
  number of earlier turns; no claim about error propagation before that. (3) **The paper uses the CORRECTED names**: 1,054
  (524 / 182 / 348; first count 525 came from a by-hand filter); removed words become content words, so the 9,064 stay.
  (4) Control to run: `dyadic_nomem_persistent_qwen` (no history + 4 persistent tokens, batches as no memory). Proposed by
  Claude, user decides: `dyadic_nohistory_samebatches_qwen` (same, with THREAD's batches: ~892 updates per epoch instead of
  ~138). (5) `analyses.py mentions` now also splits by place: of 3,499 repeated words 3,042 only in earlier turns, 245 only
  earlier in the same turn, 212 both; repeats inside the current segment (1,115) are not counted as mentions. (6) Hidden
  streams: retrieval was done AGAIN with the hidden streams; `run_steps.py --group 6` keeps the turns of the full video.
- 2026-12-30 **Two-panel figure (user, 11:40: "can we do this?"):** (a) memory gain and (b) gain in word recovery by mention,
  content words and names: `plots/paper_figures.py --only mention_recovery` (needs `2.mentions` run again, CPU). It uses the
  CORRECTED names (`corrected_kind`: "Deaf" and ordinary words are content words); the old name tables are still printed, all
  words and the regression do not change. The paper uses the corrected names (user, 11:55).
  Also `masked_streams` (the user's Figure 4). Proposed, not built: a figure for long-distance retrieval (Table 7).
- 2026-12-30 **Paper wording: the baseline is "no memory", never "segment-level" (user, 11:23).** Few turns have several
  segments, and "segment-level" suggests a discourse-level claim the paper does not make. Persistent tokens stay in the main
  paper (user, 11:23; test: BLEU-4 -0.58 [-1.05, -0.09] without them). New section structure 5.1-5.4 with the user's tables;
  filled in the project doc `RESULTS_tables_for_paper.md`. **Open: names rule.** `mention_kind` counts "Deaf/deaf" (235 of
  1,371 words) and ordinary words from signer labels ("right", "long", "small") as names; gains for names need a rerun of
  `analyses.py mentions` once the user approves the change.
- 2026-12-30 **Result: all ablation models on TEST (user, 11:14; one output per turn, 496 turns; difference from THREAD
  [95% CI over conversations]).** THREAD BLEU-4 16.75, chrF 43.66, ROUGE-L 38.70, BLEURT 0.524, NLL/word 2.845; no memory
  16.30 / 43.28 / 38.10 / 0.510 / 2.920 (THREAD - no memory: BLEURT +0.014 [0.008, 0.021]). BLEU-4 and NLL/word:
  text only 14.13 (-2.62 [-3.68, -1.29]), 2.814 (-0.031 [-0.050, -0.014], better); video + text 16.90, 2.850 (no clear
  difference); four recent 16.66, 2.844 (none); no persistent 16.17 (-0.58 [-1.05, -0.09]), 2.878 (+0.033 [0.025, 0.041]);
  own trained 16.30 (-0.45 [-0.88, -0.04]), 2.888; partner trained 16.11 (-0.63 [-1.25, -0.05]), 2.885; other
  conversation in training 15.89 (-0.85 [-1.13, -0.56]), 2.885; 2 + 0 16.69, 2.865; 2 + 5 15.28, 2.862; 2 + 8 16.25, 2.846;
  5 + 2 16.18, 2.873; 8 + 2 16.87, 2.848; 5 + 0 15.97, 2.860; fixed intervals 16.48, 2.854; compressed 15.00, 2.891; Mamba
  16.84, 2.898; MTS 16.65, 2.872; GRU 16.16, 2.876; no signer 16.69, 2.846; dropout kept 16.39, 2.860; dropout recent 16.72,
  2.851; frozen adapter 16.58, 2.858; + ranking 15.64, 2.902. Full table: runs/ablations_test/table.txt (server).
  **Titans' 0.00 is not a result:** its eval_test came from an earlier NLL-only run without translations and the script took
  it as done; fixed (such a run is now evaluated again). Also new in the table: output length and run-on outputs, because
  several models drop in BLEU-1 but not in ROUGE-L / BLEURT.
- 2026-12-29 **The ablation tables report the TEST set (user, 16:11).** Until now they held valid NLL only: Claude's
  choice, never approved by the user. `eval/run_ablations_test.py` runs every saved ablation model on test (no
  training): evaluate -> one output per turn -> same metrics as the main table, each vs THREAD; main-paper models first;
  table in `runs/ablations_test/`. THREAD stays the model picked on valid; nothing is chosen from the test numbers. The
  text-memory models now translate with the memory of the split's lists, as every other model (`eval/evaluate.py`).
- 2026-12-29 **Where each experiment goes in the paper (user, 14:49; numbers = the list of 30 experiments):** MAIN: 1 THREAD vs
  segment-level baseline, 2 history removed, 3 unrelated history, 7 repeated mentions and names, 8 long-distance words, 9
  retrieved vs recent / random, 10 + 11 self vs partner history (at test, trained), 12 stream masking, 18 four recent turns
  (brief), 20 video vs text memory, 24 persistent embeddings (brief), 30 seeds (+ appendix). APPENDIX: 4 shuffled, 5
  history length, 6 wrong video, 13 question-response, 15 signing dynamics, 16 + 17 number of recent / retrieved turns, 19
  fixed intervals, 21 compressed, 22 recurrent summaries, 23 role embeddings, 25 trained on unrelated history, 26 memory
  dropout + ranking loss, 27 OpenASL, 28 annotation reliability, 29 segment length. OMIT: 14 attention.
- 2026-12-29 **Attention to the first mention, corrected for turn length (user, 14:22: "we can try"; appendix).** A long
  turn holds more frames and so gets more attention even without any preference. `eval/analyses.py attention` now also
  prints chance = the turn's share of the remembered frames (from streams.csv), next to the old 1 / remembered turns.
  CPU only, on the saved attn.jsonl. **Result (user, 14:31):** 0.098 -> 0.006 [-0.011, 0.023]: no preference for the
  first-mention turn beyond its length (same turn +0.108, 1 turn ago +0.089, 2-3 -0.024, 4-7 -0.050, 8+ -0.040: attention
  goes to the most recent turns). Left out of the paper, as agreed beforehand; the 0.098 is not used.
- 2026-12-29 **Seeds on the main model (user, 11:23; run 11).** Seeds 2 and 3 of the main model config
  `dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen` (the 1.959 run), unchanged, both starting from seed 1's 2a
  checkpoint (only seed 1 of 2a exists). New `train.py --init_seed N`: {seed} in init_from uses N (saved as init_seed in
  the run's config.yaml); runs go to `..._s2`, `..._s3`. The seed changes only stage 3: new-part init, batch order,
  dropout; stages 1 and 2a stay seed 1. Whether the no-memory baseline also gets seeds 2-3: asked (not yet decided).
  GPU memory check for seeds 2 and 3: both fit (user, 11:39).
  Seed 3 with patience 3 (user, 14:27; seed 2 keeps 5, already running): new `train.py --patience N` overrides
  train.patience and is saved in the run's config.yaml; the main config itself is unchanged (still 5).
- 2026-12-29 **Result: OpenASL test (groups 4 + 5, all ok; user 11:18).** 962 sentences, 452 videos, `openasl_main_qwen`
  vs `openasl_nomem_qwen` (B-A [95% CI over videos], P(B better)): BLEU-1 52.97/52.69 -0.28 [-1.06,+0.78]; BLEU-4
  26.00/26.16 +0.16 [-0.74,+1.15] 0.66; chrF 49.54/50.39 +0.85 [+0.23,+1.52] 1.00; ROUGE-L 49.12/49.59 +0.47 [-0.39,+1.24]
  0.86; BLEURT 0.65/0.66 +0.01 [-0.00,+0.01] 0.97; NLL/word 2.36/2.27 -0.09 [-0.10,-0.07]. Same model memory on vs off,
  gain per word: dialogue 0.069 [0.055,0.083] vs monologue 0.054 [0.043,0.068] (intervals overlap; no test of the
  difference). OpenASL CXMI 0.042 per token; another video's memory worse by 0.070 [0.060,0.080] (dyadic 0.101); by
  earlier sentences 0: -0.001, 1-3: 0.051, 4-10: 0.038, 11+: 0.043. Needed words (561 targets, 1,541 of 16,078 tokens):
  older_gap +0.030 [+0.010,+0.053] (dyadic +0.121), swap +0.048 (dyadic +0.156); other words +0.004. Mentions: 1st 0.033,
  2nd 0.149, 3rd+ 0.270 (dyadic 0.019 / 0.260 / 0.343); regression mention index +0.158 [+0.122,+0.196] (dyadic +0.230);
  names 2nd 0.275, 3rd+ 0.594. Shuffled order: gain 0.054 -> 0.044 (-0.010 [-0.016,-0.005]); markers kept with positions
  -0.008 [-0.014,-0.004]. Persistent attention again (296 valid targets, 0 skipped): persistent tokens get 0.422 of the
  target words' attention, almost all of it on position 0 (0.421); without persistent tokens position 0 (the first
  memory position) takes the same share (0.413) and memory rises 0.159 -> 0.562. Titans surprise (660 earlier test turns):
  Spearman with repeated-content share +0.161, with seconds per word +0.129 (no intervals); mostly-repeated turns 1.262
  [1.157,1.341] vs mostly-first 1.157 [1.071,1.220].
- 2026-12-28 **Next (user, 15:50): finish OpenASL, then all dyadic leftovers except seeds 2-3 (run 11: decided after).**
  Built in `eval/run_steps.py`: group 4 = OpenASL test (9.3-9.6: eval of memory run with per-word scores, eval of no-
  memory run, metrics, gains dialogue vs monologue, cxmi, needed words, mentions, both shuffles); group 5 = persistent-
  token attention again (first run skipped 73 of 223 targets, before the 12-26 fix) + Titans surprise (7.4: test NLL
  pass on `abl_summary_titans_qwen_s1`, then `analyses.py surprise`). Fix in `eval/older_words.py`: needed words and
  older turns use only the nearest `max_history` entries the model sees (OpenASL 64; dyadic null, so dyadic results
  unchanged). By hand, not in the driver: 6.5 visual-tag check, 6.7 reading outputs. Not built: 9.8 (OpenASL nearest
  2, ~17 h training); OpenASL nearest-4 on test not included (optional).
- 2026-12-28 **Result: OpenASL memory vs no memory (user, 15:46), best valid NLL, all best at epoch 1, patience 3:**
  `openasl_main_qwen` 1.745 (memory_gap 0.061, older_gap +0.005, older_swap_gap 0.009, far_gap +0.011, far_swap_gap
  0.018); `openasl_nomem_qwen` 1.813; `openasl_nearest4_k0_qwen` 1.752; 2a (start) 1.775. Memory - no memory = -0.068
  (dyadic -0.117); main vs nearest 4 = -0.007 (dyadic -0.006). The no-memory run is worse than its start (1.813 vs
  1.775): further OpenASL training with SHuBERT frozen hurt it from epoch 1; memory run vs 2a = -0.030. Epochs 2-4:
  main 1.763 / 1.823 / 1.895, no memory 1.839 / 1.867 / 1.931. OpenASL gaps use 20 valid batches (dyadic: all valid).
- 2026-12-28 **Result `openasl_nearest4_k0_qwen` (OpenASL, nearest 4 sentences, nothing picked; user 15:40):** best valid
  NLL 1.752 (2a 1.775). Stopped after epoch 4 (patience 3): train nll 1.017, valid 1.886, video_gap 2.169, memory_gap
  0.051 (older/far gaps 0: no older sentences by design); ~254 min per epoch (1,017 min for 4 epochs). Persistent tokens
  moved 0.55 from their start, markers 0.007. Results of `openasl_main_qwen` / `openasl_nomem_qwen` not pasted yet.
- 2026-12-28 **Paper wording for the data (user, 17:09-17:30):** only two words, turn and segment. A turn has one or more
  segments; a segment belongs to one turn, never the other way around. 2,088 turns, 393 of them with several segments,
  3,308 segments to translate (3,326 with the 18 context-only ones). No 'target', 'piece' or 'row' in the paper.
  Segments follow the entries of the published transcripts; entries that cut a sentence are joined.
- 2026-12-28 **One output per turn on the test set (user, 16:43):** the outputs of a turn's segments are joined, as is their
  English, and scored as one (496 turns). No retraining: training examples are segments, memory uses whole turns.
- 2026-12-28 **Paper introduction: first pass done (user, 15:27).** Paragraph 2 keeps the narrative comparison (it lays the
  groundwork). The focus is dialogue (user, 15:18), so RQ2 is now: which content benefits from conversational memory, and
  how does each signer's history contribute? OpenASL is one analysis later in the paper, not part of the RQs.
- 2026-12-28 **Result `main_model_fixedlists_qwen` (user, 15:25):** best valid NLL 1.985 (main model 1.959, no memory 2.076).
  The main model stays the 1.959 run, as decided at 14:56.
- 2026-12-28 **Paper: no claim about shorter or reduced signs (user, 14:59):** left out of the introduction and RQ2. Paper RQs
  approved: RQ1 = does conversational memory improve ASL dialogue translation vs translating each turn alone; RQ2 = which
  content benefits, and does the benefit differ between dialogue and narrative.
- 2026-12-28 **Memory lists closed (user, 14:56):** the paper keeps the previous main model (1.959, old lists) and all existing
  results, 2 nearest turns as short-term memory; the corrected lists are not used. Do not raise or ask about this again.
- 2026-12-28 **Main model trained again with the corrected lists (user, 14:13):** `main_model_fixedlists_qwen` = the 1.959
  run, only the lists differ (`data-bin/dyadasl/lists_fixed/`), same seed, start, recipe and patience 5. If its results
  compare with the 1.959 run, the existing results are kept and the paper does not mention the lists (user). Result of
  the 1.959 run scored on the corrected TEST lists, no retraining, vs no memory: BLEU-1 +0.53 [-0.18, +1.24], BLEU-4 15.86
  -> 16.14 (+0.29 [-0.20, +0.75]), chrF 42.19 (+0.31), ROUGE-L 40.66 (+0.74 [+0.10, +1.23]), BLEURT +0.01 [+0.00, +0.02],
  NLL/word 2.82 (-0.08 [-0.10, -0.07]): better on every metric, as with the old lists.
- 2026-12-28 **Fix: the partner's previous turn was missing from the dyadic memory lists (approved by the user, 13:31).**
  `data/build_lists.py` took an earlier turn only if end < start of the current turn; turns placed end to end by the
  annotation (end == start) were left out. Now end <= start, as `build_corpus_lists.py` (OpenASL) already had. Counted on
  dataset v1.1 without clips.csv: the memory changes for train 421 / 2,246, valid 11 / 317, test 174 / 736 targets,
  always in the 2 nearest turns. No future leak before or after. EVERY dyadic memory run up to 2026-12-28 was trained and
  tested with the old lists; not affected: no-memory baseline, stages 1 and 2a, the OpenASL runs. New tests: a turn that
  ends exactly at the start is in memory; every finished turn is in memory (whole dataset). Keep the old lists: write the
  new ones to `data-bin/dyadasl/lists_fixed/`. Open (user): retrain or not. Left as designed: turns that overlap the
  current turn, and a partner's back-channel inside the turn, stay out.
- 2026-12-26 **OpenASL pre-flight passed (user, 19:21):** leakage: none of the 126 dyadic videos in the YouTube-ASL /
  OpenASL lists; GPU memory check fits for `openasl_main_qwen`, `openasl_nomem_qwen`, `openasl_nearest4_k0_qwen`
  (no gradient checkpointing). Chain: main -> no memory -> nearest 4.
- 2026-12-26 **Fix 2: 1.tokens ran out of GPU memory again (18:58):** the per-layer cut handed on `w[..., :1, :1]`, a
  VIEW of the full weights, which kept every layer's full weights alive (90 GiB). Now a copy (`.clone()`) is handed on
  (`model/translator.py`; same bug fixed in `eval/persistent_tokens.py` LayerTap, whose attention steps skip a target on
  out of GPU memory: check their outputs for 'skipped'). Test: what each layer hands on owns only its 1 x 1 piece
  (fails without the fix). Same numbers as before.
- 2026-12-26 **OpenASL run (step 9), rest decided (user, 18:53):** (3) option A: single OpenASL sentences (2a's lists,
  memory = earlier sentences of the same video); (5) two runs: main = the dyadic main design (2 nearest + 2 picked,
  picks from the 64 nearest earlier sentences) and nearest 4 + nothing picked; experiment list approved (tracker 9.1-9.8).
  Built: `openasl_main_qwen` (as main_model_qwen + data_openasl, recipe_stage2, patience 3, rel_marker false,
  max_history 64, batch_mem_frames 150,000), `openasl_nomem_qwen` (same, memory off), `openasl_nearest4_k0_qwen`.
  Differences from the dyadic main model besides the user's choices: no 60 s length limit (as 2a; OpenASL sentences
  are short) and the gap checks use 20 valid batches (recipe_stage2 default; dyadic used all of valid).
- 2026-12-26 **OpenASL run (step 9), first decisions (user, 18:49):** (1) same memory design as the dyadic main model,
  but no who-signed label in the memory input (monologue: one signer); (2) SHuBERT frozen, as the dyadic main model, so
  both OpenASL runs (memory and its no-memory partner) start from 2a's best; (4) OpenASL recipe (recipe_stage2: 50K
  steps, 5K warmup, lr 1e-4) with patience 3. Still open: (3) training data (single sentences vs + 2-4-sentence
  stretches), (5) picking older sentences in monologue, and the list of OpenASL experiments (recommendations asked).
- 2026-12-26 **Fix: step 1.tokens ran out of GPU memory in the attention pass (18:34):** at target 607 of 676 the
  Qwen attention kept all 28 layers' full weights (positions x positions) at once (86 GiB). Now each layer's weights
  are cut to the target rows and memory/clip columns right after that layer (`model/translator.py` token_logp); same
  numbers (test vs the old way, fp32 and bf16). tokens.jsonl and memory.jsonl were written before the crash, so
  2.mentions / 2.pcxmi ran on complete files; only 1.tokens and 2.attention are rerun. All other 42 steps finished.
- 2026-12-26 **Result: group-2 ablations (13:02), best valid NLL (epoch), patience 3:** summary token over all earlier
  turns: Mamba 2.002 (ep 1; memory_gap 0.196, older_gap +0.007, older_swap_gap 0.033), MTS 2.004 (ep 2; 0.210, +0.011,
  0.042), GRU 2.001 (ep 2; 0.202, +0.007, 0.040), Titans 1.994 (ep 2; 0.210, +0.009, 0.040); no persistent tokens 1.987
  (ep 1; 0.190, +0.003, 0.034); memory dropout 0.2 after picking 1.975 (ep 1; 0.188, +0.002, 0.032). Compare: main
  model 1.959, no memory 2.076. None beats the main model. The user started `eval/run_steps.py --group 1 2 3` (13:02).
- 2026-12-26 **5.7 = option B, 5.5 = option A (user, 12:24); commands held until the user asks:** 5.7 length groups by
  reference words 1-5 / 6-15 / 16-30 / 31+ (`run_steps.py` default `--length_by words --length_cuts 5 15 30`; test
  99 / 203 / 155 / 283 targets). 5.5 `eval/retrieval_eval.py` on the main model, test split: the 4 variants as built
  (nearest only / next 2 most recent / 2 random / 2 picked with the original SHuBERT, all with the recency turns'
  markers) + 5th `own` (all older turns, true markers: the model's own picks as at test), with own_minus_* differences.
  Both added to the step runner (steps 1.length_0-3, 1.retrieval_eval).
- 2026-12-26 **Scripts for 1 test-time checks, 2 RQ2 analyses, 3 'why nearest 2' made ready (user, 11:50):** one driver
  `eval/run_steps.py --group 1 2 3` (each step's output also saved in runs/after_ablations/<step>.txt; finished steps
  skipped on a rerun). 5.3 shuffled order = BOTH (user, 12:0x): `evaluate.py --shuffle_order order` (each kept turn keeps
  its own markers) and `order_markers` (markers stay with the positions = wrong distances); test only, never the true
  order, seed fixed. New: `--hyps_from DIR` (reuse translations to add --tokens/--attention), retrieval-aware attention
  (layout code = rank of the kept turn -> mapped back to the history entry; first-mention analysis only on kept turns,
  plus how often that turn was kept), `eval/unit_labels.py` (confirmed, history_clean = no suspicious unit in history,
  length group), `eval/subset_difference.py` (5.10: memory gain with tag minus without, bootstrap over conversations),
  `eval/train_valid_curves.py` (check A), `eval/nearest_compare.py` (check C: nearest 2/5/8, same valid targets, needed
  words against the 2 nearest). Runs choices set by Claude (to confirm): own/partner-only memory at test translated (BLEU etc.);
  shuffled order and hidden streams NLL only.
- 2026-12-26 **Persistent-token analysis waits (user, 10:44):** not run now, the CPU part included; it goes with the
  rest of the planned experiments (tracker 6.11), which continue once the current group-2 runs are done.
- 2026-12-26 **Persistent-token analysis = (a) + (b) + (c) + (d) (user, 10:36; (b) scrapped if it shows nothing):**
  built `eval/persistent_tokens.py`. `weights` (CPU, checkpoint only): (a) change from the start (memory_init.pt) and
  the per-epoch weight_change of memory_log.jsonl; (b) size vs Qwen word vectors, cosine between the tokens, closest Qwen
  words with a random-vector baseline (words count only if above random's 99%). `attention` (GPU, batch 1): (c) share of
  attention per Qwen layer from the target words to persistent / memory / clip / start / earlier target words, and on
  position 0; run on the main model AND on `abl_no_persistent_qwen`. (d) = the `abl_no_persistent_qwen` run already in
  group 2 (the user's "best model without persistent tokens"): its valid NLL vs 1.959. Titans' three reasons for
  persistent tokens (task knowledge, feed-forward view, attention on the first positions) checked against the paper.
- 2026-12-26 **Order after the group-2 runs (user, 10:30):** first the test-time checks on the main model (tracker step
  5), the RQ2 analyses (step 6.1-6.7) and the "why nearest 2 wins" checks (6.8-6.10); THEN the OpenASL run (step 9), so
  the user writes while it trains. Also wanted (user): one small analysis of the learned persistent tokens (options
  given 10:30, not chosen yet).
- 2026-12-25 **Group-2 memory checks all fit (user, 23:52):** summary mamba / mts / gru / titans, no persistent tokens,
  memory dropout 0.2 (4 batches each, incl. "most earlier frames, all turns"); all six train without gradient
  checkpointing, as one chain in that order, patience 3.
- 2026-12-25 **Result: group-1 ablations (23:50), best valid NLL (epoch), patience 3:** nearest 5 + k 0 1.983 (ep 1;
  memory_gap 0.165; no older turns, so older gaps 0); trained on another conversation's memory 2.004 (ep 1; memory_gap
  0.099, older_gap -0.001, older_swap_gap 0.013; valid uses the real memory); text-only memory 1.998 (ep 2; memory_gap
  0.124, older_gap +0.020, older_swap_gap 0.030, far_gap +0.024; valid memory English = 2a's translations). Compare:
  main model 1.959, nearest 4 + k 0 1.965, nearest 2 + k 0 1.971, video + English memory 1.973, no memory 2.076.
  Next: group-2 memory checks.
- 2026-12-25 **Result: step-4 ablations (19:17), best valid NLL (epoch), patience 3:** own turns only 2.011 (ep 1;
  memory_gap 0.144, older_gap -0.003, older_swap_gap 0.042), partner turns only 2.069 (ep 1; 0.069, -0.017, 0.013),
  no who-signed markers 1.964 (ep 1; 0.190, +0.009, 0.033), time pieces 1.966 (ep 2; 0.173, +0.010, 0.025), nearest 4 +
  k 0 1.965 (ep 1; memory_gap 0.161; no older turns, so older gaps 0). Compare: main model 1.959, nearest 2 + k 0 1.971,
  no memory 2.076. All stopped 3 validations after their best. Group-1 memory checks (nearest5_k0, trained_shuffled,
  text_only) all fit without gradient checkpointing (user, 19:17); group 1 runs next.
- 2026-12-25 **Step-4 runs restarted as a new chain (user, 12:00):** partner only -> no markers -> time pieces -> nearest 4,
  all patience 3 (the memory-check folders held only config.yaml, no log.jsonl). Own turns only (`abl_self_only_qwen`):
  best valid NLL 2.011 at epoch 1 after 3 epochs (main model 1.959, nearest 2 only 1.971, no memory 2.076).
- 2026-12-25 **Patience 3 for EVERY ablation, the five step-4 runs included (user, 11:31 + 11:34):** set in all ablation
  configs (group 1, group 2, backup, and self-only / partner-only / no markers / time pieces / nearest 4). Runs of the
  chain not started yet read 3 when they start (after git pull); the run already going read 5 at its start, so the
  user stops it by hand after 3 validations without improvement (its `best` is the same as with patience 3).
- 2026-12-25 **OpenASL run (step 9) BEFORE Dec 30 (user, 11:30; replaces 'during writing' of 2026-12-24):** after the
  dyadic ablations. Config not built yet (start point and settings to decide).
- 2026-12-25 **Next ablations decided and built (user, 11:01 'implement everything and keep ready'):** text-only
  memory (4.8) = option i (turns picked by video as the main model, given only as label + English words, no frames:
  `memory.entry_frames: false`); option ii (pick by text) only if time permits. Training text 50/50 gold / 2a
  prediction (as the video-text run, Jang et al. 2025); test = own translations. Memory dropout (7.6) AFTER picking
  (`memory.pick_drop` 0.2: picks made with all turns, then each kept turn hidden in training). Built on the main model:
  `abl_nearest5_k0_qwen`, `abl_trained_shuffled_memory_qwen`, `abl_text_only_qwen`, `abl_summary_{mamba,mts,gru,
  titans}_qwen` (fix: in retrieval mode the summary core now reads EVERY earlier turn, each = mean of its adapter
  frames + markers; before, the unpicked turns reached it as zeros), `abl_no_persistent_qwen`, `abl_pick_dropout_qwen`;
  backup `abl_search{8,16,32}_qwen` (max_history). Old abl_*.yaml left unchanged. Check: today's code gives the
  623088e (1.959) code's loss, picks and gradients exactly (max gradient difference 0.0).
- 2026-12-25 **Next ablations, partial decisions (user, 10:57):** text-only memory (4.8) at TEST = the model's own
  translations, turn by turn (as the video-text run). Search range (7.2) = backup, not run now. Gradient checkpointing
  for the next runs decided after their memory checks. Still open: 4.8 how turns are picked (by video vs by text) and
  the training text (literature: Jang et al. 2025 50/50 gold/predicted; Mino et al. COLING 2020 mix beats gold-only);
  memory dropout (7.6) before vs after picking.
- 2026-12-25 **Why nearest 2 wins: three checks added as later ANALYSES (user, 10:42), run after all decided ablations:**
  A train vs valid NLL per epoch for every run (logs only; longer memory overfits faster?); B `eval/retrieval_check.py
  --k 2/3/6` (do the 2 retrieved turns hold needed words more often than turns 3-5 / 3-8?); C (code not built) nearest
  2 / 5 / 8 scored on the SAME valid targets and the SAME needed words (defined against the 2 nearest turns), with
  intervals over conversations (older_words.py defines needed words per run's own nearest count, so it cannot compare
  them). Order: finish and line up all decided ablations first, then these.
- 2026-12-25 **Result: nearest-turn count (10:22), best valid NLL (all best at epoch 1), + 2 retrieved older turns:**
  **nearest 2 1.959** (older_gap +0.010, older_swap_gap 0.036), nearest 5 1.997 (-0.011, 0.024), nearest 8 1.978
  (+0.004, 0.030); all stopped after epoch 6. -> By the agreed rule the main model stays **nearest 2 + k 2 = the 1.959
  run**; the step-4 ablations run on it as built. (older_gap here = dropping the retrieved turns beyond the nearest N,
  so it is not the same set of turns across N.)
- 2026-12-24 **Nearest-turn count picks the main model, same rule as k (user, 23:29):** if nearest 5 or 8 (+ 2
  retrieved) gets a lower best valid NLL than 1.959, it becomes the main model: its test evaluation, tag split and
  needed-word analysis run once, and the step-4 ablations move onto it. Both memory checks fit; both runs started.
- 2026-12-24 **Nearest 5 and 8 run FIRST, before the step-4 ablations (user, 23:26):** new configs
  `abl_nearest5_k2_qwen` / `abl_nearest8_k2_qwen` = the main model with raw_turns 5 / 8 (+ the 2 retrieved older turns),
  from 2a's best, gradient checkpointing on (as the step-4 runs). The old `abl_raw5` / `abl_raw8` (compressor design)
  stay as they are (abl_raw5_s1 is the Dec 20 run). Memory checks first.
- 2026-12-24 **k 8 stopped by the user (23:21); gradient checkpointing ON for the 5 step-4 runs (user, 23:21):**
  `abl_self_only`, `abl_partner_only`, `abl_no_markers`, `abl_nearest4_k0`, `abl_time_pieces` (k 5 had run out of GPU
  memory although its memory check passed). Speed only: same results, ~25-30% slower. The main model ran without it.
- 2026-12-24 **Result: older-turn count k (23:19), best valid NLL (all best at epoch 1):** k 0 1.971 (memory_gap
  0.141), **k 2 1.959** (older_gap +0.010, older_swap_gap 0.036), k 5 1.982 (+0.013, 0.068), k 8 1.986 after 3 epochs
  (+0.008, 0.053; still running, patience 3). No-memory baseline 2.076. -> By the agreed rule (lowest valid NLL) the
  main model stays **k 2 = the 1.959 run**: no new test evaluation needed (step 2 skipped); `main_model_qwen.yaml` and
  `abl_nearest4_k0_qwen` (nearest 4) stay as they are.
- 2026-12-24 **Nearest turns 5 and 8 with the best k; nearest 16 dropped (user, 23:14):** step 7.1 = nearest 5 + best k
  and nearest 8 + best k (retrieval design, from 2a's best), moved onto the main model once the k runs are done. Nearest
  16 is not run (`abl_raw16.yaml` kept, unused). The Dec 20 `abl_raw5` (old compressor design, valid 2.040) is not
  comparable with the retrieval design.
- 2026-12-24 **k 8 run: patience 3 (user, 18:41):** every run overfits, so k 8 stops after 3 validations without
  improvement instead of 5 (saves ~2 epochs). k 0, 2 and 5 ran with 5. Same `best` unless the valid NLL improves again
  4-5 epochs after its lowest point, which no stage-3 run has done.
- 2026-12-24 **4.4 time window decided and built (user, 17:34-17:38):** `abl_time_pieces_qwen` (on the main model, from
  2a's best). All earlier video of a target (its earlier units in time order) is joined into one stream and cut from the
  most recent end into pieces of the median turn length in training (`data.time_pieces: median`, resolved to frames when
  training starts and saved in the run's config.yaml; the oldest piece holds the remainder). (i) the 2 nearest pieces +
  the k retrieved older pieces, picked as the main model picks turns; (ii) so the same number of pieces as turns, each
  the median length: the same amount of video on average, not exactly per target; (iii) median turn length; (iv) NO
  distance marker (`memory.dist_marker: false`) and no who-signed marker (`rel_marker: false`): the model is not told
  that the memory is a conversation. Pieces are cut in the stream inputs BEFORE SHuBERT (as cutting the video).
  Retrieval removes one mean over all earlier video (pieces have no single signer; the main model removes each signer's
  mean). The logged older_gap / far_gap of this run drop older TURNS before cutting, so they are not comparable with
  the main model's; valid NLL is. Check: today's code still gives the 1.959 code's loss, picks and gradients.
- 2026-12-24 **k 5 out of GPU memory at ~step 100 (memory check had passed); gradient checkpointing ON for k 5 too (user,
  16:52, option A).** The chain stopped there, so k 8 has not run. Crashed folder to be kept as `..._k5_..._oom_s1`.
- 2026-12-24 **Check of the 1.959 run's code (user, 16:52: "something missing or mismatch?"):** the run started after
  commit 623088e (12-21 17:57). No config it reads has changed since (base_qwen, data_dyadic, recipe_stage3,
  memory_main, dyadic_retrieval_qwen, the k2 config). Code changes since (ranking loss, video-text, slots, frozen
  adapter, raw_drop, memory_from, rel_marker) are all behind flags that are off for it. Numerical check: the code of
  623088e and today's code on the same tiny model and batch give the same loss (3.01016), the same picks and the same
  gradients on all 28 trained parts (largest difference 0.0). The "~140 steps per epoch" in the 12-21 19:25 entry was
  copied from the recipe comment, not measured; the run with the same settings + raw_drop had 892.
- 2026-12-24 **Step-4 ablations 4.1, 4.2, 4.3, 4.5 built (user, 12:09 "implement"):** `configs/main_model_qwen.yaml` =
  the main model (base = best k config; k 2 until the k runs finish; not trained itself). On it, one change each, from
  2a's best: `abl_self_only_qwen` (`data.memory_from: self`: memory keeps only the target signer's own earlier turns,
  train and test, true distances kept, filtered before max_history), `abl_partner_only_qwen` (`partner`),
  `abl_no_markers_qwen` (`memory.rel_marker: false`: self/partner marker left out of the memory input; retrieval
  still uses who signed), `abl_nearest4_k0_qwen` (raw_turns 4, retrieve_k 0: same number of turns as 2 + 2; if best
  k != 2 it becomes nearest 2 + k). 4.4 (time window) not built: details to decide with the user.
- 2026-12-24 **k runs started (user, 12:00):** all memory checks fit (k 8 with gradient checkpointing); chain k 0 -> k 5
  -> k 8 running.
- 2026-12-24 **k 8: gradient checkpointing ON for Qwen (user, 11:57, option A):** memory check without it: one training
  clip costs 32,613 (alone in its batch) -> out of memory; options B (lower max_seconds) and C (cap older-turn frames)
  not taken because they change the data / method. Only `dyadic_retrieval_raw2_k8_...`; same results, ~25-30% slower.
- 2026-12-24 **Run order = project doc `EXPERIMENTS_tracker.md` (rewritten 11:51, user):** step 1 k runs (k 0, 5, 8)
  -> step 2 main on test if best k != 2 -> step 3 move the 17 ablations + build missing code -> step 4 RQ training runs
  (own-only, partner-only, no markers, time window, nearest 4 + k 0, window5, trained on shuffled memory, text memory)
  -> step 5 test-time checks -> step 6 RQ2 analyses -> step 7 design checks -> step 8 seeds 2-3 (if time) -> step 9
  OpenASL run (during writing) -> step 10 lower priority.
- 2026-12-24 **Own vs partner memory is a key ablation (user, 11:33):** memory on/off for own (self) turns vs partner
  turns, to show the partner's turns matter in dyadic translation. BOTH (user, 11:36): test-time (`evaluate.py
  --memory_from`, built) AND trained self-only / partner-only runs (not built; from 2a's best, as the main model). Every ablation must give evidence for the RQs (why memory,
  why dyadic). All 17 abl_*.yaml are built on the old hybrid design: to be moved onto the main model (best k, from
  2a's best, one change each).
- 2026-12-24 **Older-turn count ablation, best k = main model (user, 11:14-11:21):** k (retrieved older turns) in
  {0, 2, 5, 8}; everything else as the 1.959 run (k 2). Configs `dyadic_retrieval_raw2_k{0,5,8}_from2a_frozenshubert_qwen`
  (k 0 = only the 2 nearest turns: RQ1's short-window baseline). Option B: the k with the lowest valid NLL becomes the
  main model; if it is not k 2, its test evaluation, the tag split and the needed-word analysis are run once for it.
  The remaining ablations then run on that model. Dyadic is finished first; the OpenASL run (RQ2-D) during writing.
- 2026-12-23 **Result: older turns help the words that need them, TEST (21:21; `eval/older_words.py`, 1.959 run).** 553
  targets with older turns, 361 with needed words (1,773 of 20,544 tokens = 8.6%), 28 conversations. Needed words:
  older_gap +0.121 [+0.078, +0.165], swap_gap +0.156 [+0.111, +0.204], memory_gap +0.152 [+0.098, +0.201], nearest
  turns alone +0.031 [+0.003, +0.060]. Other words: older_gap +0.005 [-0.001, +0.013], swap +0.026 [+0.018, +0.036],
  memory_gap +0.042 [+0.032, +0.052], nearest turns alone +0.037 [+0.028, +0.046]. All words: older_gap +0.015
  [+0.006, +0.024], swap +0.038, memory_gap +0.051, nearest +0.036. Other words of the needed-word targets: older_gap
  +0.004 [-0.003, +0.011]. -> Valid result repeats on test (needed-word older_gap +0.116 valid, +0.121 test); on
  needed words ~80% of the memory gain comes from the older turns, on other words ~90% from the nearest turns.
- 2026-12-23 **Do not say "BLEU barely moved" (user, 21:14):** memory raised BLEU (test BLEU-4 15.86 -> 16.15, +0.30;
  valid 18.46 -> 19.10, +0.64) and every other metric. Describe it as an improvement; give the numbers and intervals
  as they are, without wording that makes the gain sound like none.
- 2026-12-23 **Result: older turns help the words that need them (valid, 21:12; `eval/older_words.py`).** 223 targets with
  older turns, 148 with needed words (551 of 7,551 tokens = 7%), 12 conversations. 1.959 run: older_gap on needed words
  +0.116 [+0.064, +0.191] vs other words +0.002 [-0.017, +0.018] (all words +0.010); swap_gap needed +0.164 [+0.087,
  +0.262] vs other +0.032; no-memory gap needed +0.264, other +0.088; nearest turns alone (no memory - older dropped)
  on other words +0.086 [+0.047, +0.147] (the conversation's flow comes through the nearest turns). Slots run: older_gap
  needed -0.019 [-0.075, +0.063] (not used), swap needed +0.060. -> The small average older_gap hides a large,
  significant gain exactly on the words an older turn holds; raw retrieved turns give it, the 8 compressed slots do not.
- 2026-12-23 **Where do older turns help? (user, 21:03 "sure, we can try"):** `eval/older_words.py`: a trained memory run
  scores the valid targets with older turns 4 ways (own memory / older turns dropped / older turns from another
  conversation / no memory) and reports each gap on the needed-word tokens (content words the 2 nearest turns lack but
  an older turn holds) vs the other tokens of the same targets, bootstrap over conversations. Run on the 1.959 run and
  the slots run. Tells "older turns help the specific words that need them, diluted in the average" apart from "not used".
- 2026-12-23 **Result `dyadic_slots_raw2_from2a_frozenshubert_qwen` (step 3, 20:54):** best valid NLL 1.985 (1.959 run:
  1.959) -> fails the agreed rule. Stopped after epoch 6 (patience 5): train nll 0.809, valid 2.348, memory_gap 0.218,
  older_gap -0.009, older_swap_gap 0.043, far_gap -0.010, far_swap_gap 0.051. Best = epoch 1 (422 steps per epoch):
  valid 1.985, memory_gap 0.175, older_gap +0.004, older_swap_gap 0.020, far_gap +0.003 (1.959 run: +0.010 / 0.036 /
  +0.011). Step 2 (`slots_pretrain_openasl_dyadic_from2a_qwen`, 2 epochs, 5,992 steps each, ~32 min/epoch): epoch 1 / 2
  valid_nll (English from the 8 slots) 2.493 / 2.445, frames_nll 1.988, empty_nll 4.100 -> the slots close 78% of the
  gap from no input to the frames; next_nll 3.138 / 3.134 vs next_empty_nll 3.901 (slots help predict the next unit by
  0.77). Still improving at epoch 2 (stopped by the 2-epoch limit). Verdict: step 2 works (slots keep most of the
  content); step 3 is where it fails (the dyadic model uses the older slots less than the 2 retrieved raw turns).
- 2026-12-23 **Slots overnight run started (user, 18:12):** both GPU memory checks fit (step 2 and step 3 with placeholder
  slots); chain started: step 2 `slots_pretrain_openasl_dyadic_from2a_qwen` -> `make_slots.py` -> step 3
  `dyadic_slots_raw2_from2a_frozenshubert_qwen`. "Works" = step-3 valid NLL < 1.959 and older_gap clearly > +0.010.
- 2026-12-23 **ICAE's 2nd task added + clear checks for each step (user, 17:59):** step 2 also trains "continue": from
  a clip's 8 slots, write the NEXT unit's English (next unit of the same video by start time; `next_text` in the
  step-2 lists; last unit of a video: rebuild only); loss = rebuild + 1.0 x continue (`model.slot_next_weight`).
  Step-2 validation logs valid_nll (rebuild, selection), frames_nll (2a from the clip's frames: best possible),
  empty_nll (no input: worst), next_nll and next_empty_nll; step lines show `next`. Step 3: the usual gaps, compared
  with the 1.959 run. Replaces "rebuild objective only" in the next entry.
- 2026-12-23 **Fix: step-2 memory check crashed (18:09):** the merged step-2 streams.csv mixes OpenASL's per-stream layout
  (face / hand1 / hand2 / body .npy) and the dyadic .npz layout; `read_index` turned an EMPTY path column into the folder
  itself, so OpenASL rows tried to open `data-bin/slots/` as their npz. Empty path columns now stay empty
  (`model/data.py`); test with both layouts mixed. The lists need no rebuild.
- 2026-12-23 **Gradient check of both steps (user, 18:03):** tests send each loss alone backward. Step 2 (rebuild alone,
  continue alone, bf16): gradient only into the encoder LoRA + memory tokens; none into the 2a decoder, SHuBERT, layer
  mix, adapter. Step 3: decoder LoRA, layer mix + adapter, persistent tokens, markers (far markers through the slot
  positions); no gradient into SHuBERT or the saved slots. Fix found in the review: in step 2 the frozen parts now stay
  in eval mode during training (their dropout was on before; `Translator.train`).
- 2026-12-23 **ICAE-style memory slots approved and built (user, 17:43: "let's try this one"; results by the morning):**
  data = OpenASL + dyadic train (valid = OpenASL valid + dyadic valid); encoder frozen in step 3; ALL older turns as
  slots + the 2 nearest turns raw (Claude's suggestions of 17:40, approved). Step 2 `slots_pretrain_openasl_dyadic_from2a_qwen`
  (lists: `data/build_slot_lists.py` -> data-bin/slots/): encoder = own copy of Qwen3-1.7B (frozen) + own LoRA r16 +
  8 memory tokens after the clip's video tokens; slots = last hidden states (after the final norm) at those 8 positions;
  the 2a decoder (frozen, with SHuBERT / layer mix / adapter) reads ONLY the 8 slots and writes the clip's English;
  trained: encoder LoRA + memory tokens. Step 3 `dyadic_slots_raw2_from2a_frozenshubert_qwen` = the 1.959 run with
  entry_mode `slots`: 2 nearest turns raw, every older turn = 8 saved slots per unit (`features/make_slots.py`), no
  type marker on slots, zero-init self/partner + distance markers. Details set by Claude while building (to confirm):
  encoder LoRA starts as 2a's LoRA; rebuild objective only (no continuation objective); step-2 recipe = stage-2
  recipe (lr 1e-4, label smoothing 0.2) with 2 epochs, 500 warmup steps, patience 1; slots per unit.
- 2026-12-23 **ICAE-style memory under discussion (user, 17:36-17:40):** Qwen + its own encoder LoRA + k learned memory
  tokens appended after an older turn's frames -> k memory slots per turn; step 2 pretrains the slots (decoder sees only
  the slots, writes that turn's English); step 3 uses the slots as memory for dyadic translation. Decided: **k = 8**;
  no YouTube-ASL in step 2 (too slow). Open: step-2 data (OpenASL proposed), encoder frozen or trained in step 3,
  older turns (all as slots or retrieval). Not built.
- 2026-12-23 **Result: test split by tag, memory (1.959) vs no memory (17:29)** (B-A [95% CI]; with tag / without):
  reuses_candidate (365 / 365): BLEU-4 +0.49 [-0.05, +1.01] / -0.25 [-1.19, +0.55]; chrF +0.47 / -0.16; ROUGE-L +1.30
  [+0.52, +2.02] / +0.47 [-0.58, +1.22]; BLEURT +0.02 / +0.01; NLL/word -0.08 / -0.07. answers_partner (230 / 500):
  ROUGE-L +1.73 [+0.81, +2.63] / +0.49 [-0.21, +1.14]; BLEU-4 -0.03 / +0.48; NLL/word -0.06 / -0.08. backchannel 18 and
  overlaps_partner 68 targets (too few). fingerspelling_guess and pointing_guess: no larger gain with the tag
  (pointing_guess == 0: NLL/word -0.14 vs -0.06 with it). The three visual tags are the code's guesses (not checked by eye).
  The with-vs-without difference itself is not tested yet.
- 2026-12-23 **Test split by context-dependent targets (user, 17:12, "we can try"):** memory vs no memory on the test
  targets with each RQ2 tag (answers_partner, backchannel, overlaps_partner, ...) and without it, same metrics and
  conversation bootstrap. `eval/metrics.py --tags tags.csv --where "<tag> == 1"`. An analysis (RQ2-C), not an ablation.
- 2026-12-23 **MAIN RESULT, dyadic TEST (one-time), memory (1.959 run) vs no memory, 14:13** (730 targets, 28 conversations;
  A = no memory, B = memory, B-A [95% CI], P(B better)): BLEU-1 47.13 / 47.48 / +0.35 [-0.29, +1.01] 0.85; BLEU-2 31.16 /
  31.49 / +0.33 [-0.30, +0.91] 0.86; BLEU-3 21.79 / 22.13 / +0.34 [-0.19, +0.86] 0.89; BLEU-4 15.86 / 16.15 / +0.30
  [-0.20, +0.77] 0.87; chrF 41.88 / 42.19 / +0.31 [-0.27, +0.91] 0.86; ROUGE-L 39.92 / 40.80 / +0.88 [+0.21, +1.41]
  0.99; BLEURT 0.53 / 0.54 / +0.01 [+0.01, +0.02] 1.00; NLL 2.26 / 2.20 / -0.06 [-0.07, -0.04] 1.00; NLL/word 2.91 /
  2.83 / -0.08 [-0.09, -0.06] 1.00. Memory better on every metric; CI above zero for ROUGE-L, BLEURT, NLL, NLL/word;
  BLEU and chrF same direction, CI includes 0. Same pattern as valid, smaller gains.
- 2026-12-23 **Dyadic VALID metrics, memory (1.959 run) vs no memory (`dyadic_nomem_from2a_frozenshubert_qwen`), 13:13**
  (A = no memory, B = memory, B-A [95% CI over conversations], P(B better)): BLEU-1 50.64 / 50.83 / +0.19 [-1.00, +1.26]
  0.61; BLEU-2 34.31 / 34.56 / +0.25 [-0.83, +1.27] 0.69; BLEU-3 24.64 / 25.17 / +0.52 [-0.41, +1.51] 0.85; BLEU-4
  18.46 / 19.10 / +0.64 [-0.19, +1.54] 0.92; chrF 44.93 / 45.20 / +0.27 [-0.71, +1.27] 0.73; ROUGE-L 42.24 / 43.80 /
  +1.56 [+0.55, +2.83] 1.00; BLEURT 0.54 / 0.56 / +0.02 [+0.01, +0.03] 1.00; NLL 2.08 / 1.96 / -0.12 [-0.22, -0.06] 1.00;
  NLL/word 2.64 / 2.49 / -0.15 [-0.28, -0.07] 1.00. Memory better on every metric; clearly (CI excludes 0) on ROUGE-L,
  BLEURT, NLL, NLL/word; BLEU and chrF same direction, CI includes 0 (13 valid conversations). Test not run yet.
- 2026-12-23 **Fix: evaluation ran out of GPU memory in beam search (12:40):** `evaluate.py --split valid` on the 1.959 run
  failed in translation (40 GiB attention matrix: padded batch with a long memory + clip prefix x 5 beams). Qwen
  `generate` now translates each clip alone (real positions only, no padding or mask) when the longest prefix is over
  4,096 positions; same beam search and settings (beams 5), test shows identical translations. NLL passes unchanged.
- 2026-12-23 **Result `dyadic_nomem_from2a_frozenshubert_qwen` (dyadic no-memory baseline, 12:34; 138 steps per epoch):** best
  epoch 2: train nll 2.048, valid_nll 2.076, video_gap 1.738 (epoch 1: 2.093). Epochs 3-7: valid 2.080, 2.125, 2.201,
  2.265, 2.343; stopped after epoch 7 (patience 5). Memory run (1.959) vs no memory (2.076): 0.117 lower valid NLL per
  token with memory. Next (user): evaluation metrics of both runs.
- 2026-12-23 **Dyadic no-memory baseline now, matched to the 1.959 run (user, 12:19):** main memory run =
  `dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen` (valid 1.959). Baseline `dyadic_nomem_from2a_frozenshubert_qwen` =
  the same settings with memory off: from 2a, SHuBERT frozen, layer mix + adapter + LoRA train, lr 1e-4, same data, and
  patience 5 as that run (replaces the patience 3 of 2026-12-22 21:32 for this config only). Then evaluate both.
- 2026-12-23 **No "twin" or other jargon (user, 12:15):** say it explicitly, e.g. "the OpenASL model trained without
  memory" (the old "2b twin" = `stage2b_openasl_twin_qwen`, OpenASL single + multi-sentence, memory off).
- 2026-12-23 **Result `..._frozenadapter_rank_qwen` (ranking loss, 12:15; 892 steps per epoch, ~45 min per epoch):** epoch 1:
  valid 1.993, older_gap +0.059, older_swap_gap 0.033, far_gap +0.067, memory_gap 0.190, rank 0.067. Epoch 2 (best): train
  nll 1.735, valid_nll 1.982, video_gap 1.562, memory_gap 0.220, older_gap +0.050, older_swap_gap 0.038, far_gap +0.057,
  far_swap_gap 0.050, train_rank_loss 0.024. Epochs 3-5: valid 2.079, 2.129, 2.271; older_gap +0.031, +0.004, -0.024;
  rank 0.013, 0.008, 0.006; stopped after epoch 5 (patience 3). Vs the frozen-adapter run (best epoch 1): valid 1.982 vs
  1.967; older_gap +0.050 vs +0.006 (about 8x), far_gap +0.057 vs +0.007; older_swap_gap 0.038 vs 0.032 (about the same).
- 2026-12-22 **Ranking-loss run: gradient checkpointing ON for Qwen (user, 23:56, option A):** memory check without it peaked
  at 94% on the longest clip (cost 25,008, alone in its batch; both passes held for the backward); lowering max_tokens
  cannot split a 1-clip batch; option B (lower max_seconds) rejected because it changes the training data. Only
  `..._frozenadapter_rank_qwen`; same results, ~25-30% slower.
- 2026-12-22 **Result `..._frozenadapter_qwen` (23:50; 892 steps per epoch):** epoch 1 (best): train nll 2.127, valid_nll 1.967,
  video_gap 1.527, memory_gap 0.192, older_gap +0.006, older_swap_gap 0.032, far_gap +0.007, far_swap_gap 0.047. Epochs
  2-4: valid 1.984, 2.086, 2.176; older_gap +0.005, -0.013, -0.036; stopped after epoch 4 (patience 3). Vs the 1.959 run:
  slightly worse valid NLL, weaker older-turn use; overfitting about the same.
- 2026-12-22 **Ranking loss built on the frozen-adapter run (user, 23:49: "ranking loss with best"; best = lowest valid NLL
  of the two: frozenadapter 1.967 vs videotext 1.973):** `model.rank_weight` 1.0 / `rank_margin` 0.05 (settings of the
  16:32 entry), config `dyadic_retrieval_raw2_k2_from2a_frozenshubert_frozenadapter_rank_qwen`. Training only: second
  pass with the wrong picks (retrieved older turns -> as many random non-retrieved older turns of the same conversation,
  fewer if fewer exist; nearest kept), same SHuBERT layers and current clip; logged as `rank` (step lines) and
  `train_rank_loss` (epoch lines). Valid / test unchanged.
- 2026-12-22 **Result `dyadic_retrieval_raw2_k2_from2a_frozenshubert_videotext_qwen` (run 15:23-16:50, found 23:45; 982 steps
  per epoch; 2a's pred.csv as memory English; stopped after epoch 3, patience was still 5):** epoch 1 (best): train nll
  2.060, valid_nll 1.973, video_gap 1.513, memory_gap 0.194, older_gap +0.018, older_swap_gap 0.044, far_gap +0.021,
  far_swap_gap 0.052. Epoch 2: valid 2.005, older_gap +0.015, far_gap +0.019. Epoch 3: valid 2.075, memory_gap 0.219,
  older_gap -0.000, far_gap +0.004. Vs the 1.959 run (video only, epoch 1): valid 1.973 vs 1.959, older_gap +0.018 vs
  +0.010, far_gap +0.021 vs +0.011 (older turns help ~2x more, overall NLL slightly worse). The folder's config.yaml was
  rewritten at 23:43 by the memory check (now shows patience 3 and the new pred.csv path, not the run's own settings).
- 2026-12-22 **2a's predicted English is at `runs/stage2a_openasl_qwen_s1/pred.csv` (user moved it, 23:41):** the video-text
  config reads it from there (was `data-bin/dyadasl/pred/stage2a_openasl_qwen_s1/pred.csv`).
- 2026-12-22 **Patience 3 for the new stage-3 runs (user, 21:32):** `..._frozenadapter_qwen`, `..._videotext_qwen` and
  `dyadic_nomem_from2a_frozenshubert_qwen` stop after 3 validations without improvement (recipe_stage3 keeps 5 for the
  older configs). The 1.959 and rawdrop0.5 runs were both best at epoch 1, so 3 would have picked the same `best`.
- 2026-12-22 **Matched no-memory baseline (user, 16:58):** RQ1 baseline = the best memory run with memory OFF (same start,
  freezing, recipe, data). Run order: the memory runs first (frozenadapter, videotext, then the ranking loss on the
  better one), then this baseline matched to the final best memory run. Config `dyadic_nomem_from2a_frozenshubert_qwen`
  (now matched to the 1.959 run: from 2a, SHuBERT frozen; add `freeze_adapter: true` if the best run has it).
  `dyadic_nomem_qwen` (from the twin) kept unchanged.
- 2026-12-22 **Ranking loss for older turns (user, 16:32-16:35; related-work point 19a, Jean & Cho 2019):** settings agreed:
  per training target with older turns, score the reference with the real memory and with a wrong memory where ONLY the
  2 retrieved older turns are replaced by 2 random other older turns of the SAME conversation (not the retrieved ones;
  nearest 2 stay real); score = mean log-prob per reference token; extra loss = 1.0 * max(0, 0.05 - (real - wrong));
  targets without older turns get no extra loss; with video-text memory the swapped turns' English is swapped too.
  Costs a second Qwen pass per step (~40-45 min per epoch). Added to whichever of `..._frozenadapter_qwen` and
  `..._videotext_qwen` does better (results first). Not built yet.
- 2026-12-22 **Run order (user, 16:23):** `..._frozenadapter_qwen` first, then `..._videotext_qwen`.
- 2026-12-22 **Layer mix + adapter frozen too (user, 16:21):** `freeze_shubert` froze only SHuBERT; the layer mix and the
  adapter (shared by clip and memory frames) kept training in the 1.959 and rawdrop0.5 runs. New flag `model.freeze_adapter`
  (both still saved) and config `dyadic_retrieval_raw2_k2_from2a_frozenshubert_frozenadapter_qwen` = the 1.959 run + this
  flag (trained: Qwen LoRA, persistent tokens, markers). Question: does it reduce overfitting and is the memory used?
- 2026-12-22 **Result `dyadic_retrieval_raw2_k2_from2a_frozenshubert_rawdrop0.5_qwen` (15:53; 892 steps per epoch):**
  best epoch 1: train nll 2.119, valid_nll 1.982, video_gap 1.545, memory_gap 0.192, older_gap +0.004, older_swap_gap
  0.034, far_gap +0.005, far_swap_gap 0.055. Valid NLL rose every epoch after (2.004, 2.118, 2.208, 2.323, 2.448);
  older_gap highest at epoch 2 (+0.008), negative from epoch 4 (-0.028 at epoch 6). Stopped after epoch 6 (patience 5).
  Vs the run without dropout (epoch 1): valid 1.982 vs 1.959, older_gap +0.004 vs +0.010, far_gap +0.005 vs +0.011:
  dropping the nearest turns did not make the older turns help more.
- 2026-12-22 **Video-text memory built (user, 12:40 "Yes, go ahead" on the proposed format):** config
  `dyadic_retrieval_raw2_k2_from2a_frozenshubert_videotext_qwen` (= the 2a frozen retrieval run, lr 1e-4, + `memory.entry_text`).
  Input: [4 persistent] then per kept turn, farthest first: `Partner, 14 turns ago:` [frames] ` Signed: "<English>"`
  (dist 0 = `earlier in this turn`, dist 1 = `1 turn ago`), then `Now:` [current clip] `English:`. Labels and English are
  real Qwen words (frozen embeddings, English cut at 128 tokens); the learned self/partner and distance markers are
  NOT used (the labels replace them, as in the approved format). Memory English: train = gold or 2a's prediction per
  turn, 50/50, drawn at every step (`data.mem_texts_gold_share`, only the training dataset can get gold); valid and the
  gap sets = 2a's prediction; test (`evaluate.py`, automatic for this memory) = the model's own translations, turn by
  turn in waves (also used for the NLL passes; saved as `own_memory_text.csv`). The batch budget adds the words
  (128 + 16 per kept turn + 8).
- 2026-12-22 **Memory as video-text pairs (user, 12:09):** after the literature review (related-work point 18: video LLMs
  with memory feed history as interleaved video + text; the training target needs the memory), the user wants each
  earlier turn given as its video AND its English text. Details not decided yet (which text in training / at test,
  which turns, format). SCOPE (AAAI 2025, dialogue SLT, text context, CSL) is the closest prior work: tracker updated.
  Details (user, 12:16): (1) training text = mix of gold and predicted English (as Jang et al. 2025, 50/50); test =
  predicted only; (3) the same memory turns as now (2 nearest + 2 retrieved), each as video + its English, nothing
  more (video-text is what sets ECHO apart from text-context work); (4) with text labels (who signed, how long ago,
  the current clip marked). (2) (user, 12:35, option A): the predicted English for TRAINING turns comes from 2a
  (`runs/stage2a_openasl_qwen_s1/best`, never trained on dyadic, so its errors on training turns are honest; one
  translation pass, no extra training): `evaluate.py --all_units --data_config configs/data_dyadic.yaml` ->
  `data-bin/dyadasl/pred/stage2a_openasl_qwen_s1/pred.csv`. Test-time source (user, 12:39): the model's OWN outputs,
  turn by turn (each conversation translated in time order; every earlier unit's text = the model's own translation
  of it), as in real use (RQ1: predicted history only).
- 2026-12-21 **lr 3e-5 run stopped, nearest-turn dropout run next (user, 22:39):** in `..._lr3e-5_qwen` valid NLL kept
  rising slowly (numbers to be pasted); the user stops it and starts `..._rawdrop0.5_qwen` (lr 1e-4). The 1e-5 run is
  not started for now.
- 2026-12-21 **Nearest-turn dropout (user, 21:36-21:38; the user's "active = 0" idea):** `memory.raw_drop` (retrieve
  mode): in training each target loses BOTH nearest turns with probability p, keeping only its 2 retrieved older turns
  (picks made first with all turns); valid/test never drop. Config `dyadic_retrieval_raw2_k2_from2a_frozenshubert_
  rawdrop0.5_qwen`: base = the 2a frozen retrieval run (lr 1e-4, user: "the best"), p 0.5 (suggested by Claude when the
  user asked). Why (literature, discussed 21:33-21:36): context-aware MT models often ignore context; hiding part of
  the input forces its use (Fernandes et al. 2021); also the first backup recorded 2026-12-20.
- 2026-12-21 **Tuning = learning rate only (user, 20:50):** the other settings (adapter / LoRA dropout, LoRA rank,
  memory-turn dropout) are not tuned. Configs `dyadic_retrieval_raw2_k2_from2a_frozenshubert_lr3e-5_qwen` and
  `..._lr1e-5_qwen`: lr and lr_decoder 3e-5 / 1e-5 instead of 1e-4, all else as the 2a frozen run. Run after the
  current run stops; chosen on valid NLL.
- 2026-12-21 **Result `dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen` (19:25):** before training valid_nll 2.617,
  video_gap 1.163, memory_gap 0.216, older_gap -0.169, older_swap_gap 0.017, far_gap -0.185, far_swap_gap 0.080.
  Epoch 1 (best): train nll 2.096, valid_nll 1.959, video_gap 1.543, memory_gap 0.195, older_gap +0.010,
  older_swap_gap 0.036, far_gap +0.011, far_swap_gap 0.046. Epoch 2: valid_nll rose (overfitting; lr still in its
  300-step warmup, ~140 steps per epoch). Lowest dyadic valid NLL so far (raw-2 old compressor 1.999, abl_raw5 2.040)
  and the first run where older turns help (older_gap > 0; twin-start retrieval run -0.001).
  Stopped after epoch 6 (patience 5): train nll 0.671, valid_nll 2.424, older_gap -0.059, far_gap -0.063 (overfit);
  best stays epoch 1 (valid 1.959).
- 2026-12-21 **Frozen run starts from 2a (user, 17:46):** `configs/dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen.yaml` (run folder `runs/dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen_s1`; name: 2 raw nearest + 2 retrieved, from 2a, SHuBERT frozen; user 17:56) = the
  retrieval run with `freeze_shubert: true` and `init_from: runs/stage2a_openasl_qwen_s{seed}/best`; everything else
  as `dyadic_retrieval_qwen`. Starts after epoch 4 of the current run; GPU memory check first (rule 18).
- 2026-12-21 **Next: frozen-SHuBERT retrieval run after epoch 4 of `dyadic_retrieval_qwen` (user, 17:36):** gaps at the
  latest validation: memory_gap 0.209, older_gap -0.001, older_swap_gap 0.042, far_gap 0.000, far_swap_gap 0.057 (the
  model reads the retrieved turns, they do not help yet). Fix made first: with `freeze_shubert` the (fine-tuned) SHuBERT
  is now still saved in the checkpoints (before, a frozen SHuBERT was left out, so evaluation would have rebuilt it from
  the official file). Start point of the frozen run (twin or 2a): to be chosen by the user. No no-memory run exists yet.
- 2026-12-21 **Overfitting plan for stage 3 (user, 17:18; tentative):** wait for the current `dyadic_retrieval_qwen`
  result first. Then possibly, in order: (1) start from 2a instead of the twin; (2) SHuBERT frozen in stage 3, on the
  better start (2a or twin); (3) hyperparameter tuning (on valid). Nothing built or run for these yet.
- 2026-12-21 **"Why turns / why dialogue" ablations, all four kept (user, 17:03):** each changes one thing from
  `dyadic_retrieval_qwen` (same twin start): (1) no self/partner markers (not built); (2) time window instead of turns:
  last N seconds of earlier video cut at fixed lengths, same amount of video (not built); (3) self-only vs
  partner-only memory at test (`evaluate.py --memory_from`, built); (4) memory gain on `answers_partner` /
  `backchannel` units (RQ2-C tags, built). Runs after the current retrieval run. Tracker items 19f-19i.
- 2026-12-21 **Run `dyadic_retrieval_qwen` (user, 15:51):** approved; pre-flight (rule 18) first: data check + GPU
  memory check on the server, training command after their results. Dialogue data facts (v1.1, all splits): 2,207
  signer switches between neighbouring units, 565 units right after a partner question, 614 questions, 127 likely
  back-channels (median 2 words; 118 are targets), 475 units overlap the partner. Nods and other feedback that got no
  caption are not units, so not in the memory.
- 2026-12-21 **Retrieval picked DURING training (user, 15:37-15:39; replaces the pre-made lists):** `entry_mode: retrieve`
  (`model/memory.py`), config `configs/dyadic_retrieval_qwen.yaml`. At every step all earlier turns and the clip go
  through the current SHuBERT (no gradient, eval mode; mean of its 12 layers, as the offline check: kept by the user 15:48 because it is the tested method); per target the 2
  nearest turns are kept and the 2 older turns with the best 2 s window cosine to the clip are added (each signer's mean
  removed, worked out from the target's own earlier turns only: confirmed by the user 15:45); all 4 as raw frames, time order, true distance and
  self/partner markers; 4 persistent tokens; no compressor; from the 2b twin. SHuBERT still fine-tunes from the current
  clip, so the picks can change over training ("frozen" only within a step). Batch budget counts the 2 nearest + the 2
  largest older turns (the most a batch can need). Older-turn gaps logged as for the hybrid. The list builder
  (`data/build_retrieval_lists.py`) was never pushed and is dropped.
- 2026-12-21 **2b twin OpenASL test result (15:28)** (`stage2b_openasl_twin_qwen_s1/best`, 962 scored, 95% CI):
  BLEU-1 50.23 [48.26, 52.23], BLEU-2 37.35, BLEU-3 29.62, BLEU-4 24.18 [22.18, 26.11], chrF 49.63 [48.05, 51.38],
  ROUGE-L 47.41 [45.22, 49.57], BLEURT 0.64 [0.63, 0.66], NLL 1.84 [1.77, 1.91], NLL/word 2.41 [2.31, 2.50].
- 2026-12-21 **2b twin named explicitly; retrieval run starts from the twin (user, 15:18-15:22):** config
  `stage2b_openasl_nomem_qwen.yaml` -> `stage2b_openasl_twin_qwen.yaml` (run folder renamed to match on the server);
  `dyadic_nomem_qwen` starts from it. ECHO-retrieval (B) starts from the twin too, with 4 persistent tokens (user). 2a vs
  twin: no comparison run; the twin gets its own evaluation (BLEU etc., OpenASL test, as 2a). On the 2b valid set 2a
  scored NLL 1.793 before 2b training, the twin 1.841 at its best. runs/ clean-up: archive finished runs to runs_archive/.
- 2026-12-21 **Option A result (15:13), abl_raw5 best, dyadic valid, needed-word tokens only:** any (131 targets, 496
  tokens) NLL nearest 2.713, random 2.660, recency 2.643, retrieved 2.619; recency - nearest -0.070 [-0.105, -0.037];
  retrieved - recency -0.025 [-0.080, +0.019]; retrieved - random -0.042 [-0.112, +0.003]. Rare (118 targets, 317
  tokens): nearest 2.935, random 2.892, recency 2.863, retrieved 2.817; retrieved - recency -0.046 [-0.133, +0.035];
  retrieved - random -0.075 [-0.168, +0.004]. Older turns help the needed words ~6x more than the whole-target average;
  retrieved best everywhere, not significant (12 conversations; model never trained with retrieved turns).
- 2026-12-21 **Retrieval: dyadic first; option A built (user, 15:00):** retrieval has no new module to pretrain, so the
  retrieval work starts on dyadic (the OpenASL run with the same design comes later, for RQ2-D). Option A in
  `eval/retrieval_eval.py`: NLL on only the tokens of each target's needed words (content words the 2 nearest turns lack
  but an older turn holds; rare version too), same words for every variant; also usable for RQ2-A. Next: B = dyadic
  training run with retrieval (not built yet).
- 2026-12-21 **Retrieval design concept agreed (user, 14:50-14:54):** ordered active memory (nearest turns, raw, in order:
  local turn-taking flow) + a few far turns RETRIEVED by relevance, placed in time order with their true distance and
  self/partner markers (long-distance links: re-mentions, common ground), as MemGPT (recent messages in context, older
  conversation searched) and Generative Agents (recency + relevance). Next step (A score needed-word tokens, B train with
  retrieval) not yet chosen.
- 2026-12-21 **Retrieval checks 2 + 3 results (14:45):** rare words (in <= 3 units of the conversation), 145 targets:
  retrieve-window-signer 0.76 vs random 0.56, recency 0.58 (retrieval finds specific content). Translation, abl_raw5 best,
  dyadic valid, 189 targets / 12 conversations, NLL: nearest-2 only 2.191, +recency-2 2.179, +random-2 2.184,
  +retrieved-2 2.177; recency - nearest -0.011 [-0.020, -0.003]; retrieved - recency -0.003 [-0.013, +0.006];
  retrieved - random -0.007 [-0.018, +0.001] (same direction on the possible and rare subsets; not significant).
  The model was never trained with retrieved turns.
- 2026-12-21 **Retrieval check 1 result + next two checks (user, 14:37: "do it"):** valid, top-2 older turns: 162 of 237
  targets with older turns could gain; hit rate retrieve-window-signer 0.82, retrieve-window 0.81, retrieve-turn 0.79 vs
  random 0.67 and recency 0.64; picks own signer 63% (plain) / 52-56% (signer mean removed) vs 40% of older turns.
  Built: rare-word hits in `eval/retrieval_check.py` (word in <= 3 units of the conversation) and
  `eval/retrieval_eval.py` (a trained run, e.g. abl_raw5, scores the same targets with nearest / recency / retrieved /
  random older turns; same entry count and distance markers; bootstrap over conversations).
- 2026-12-21 **Retrieval memory explored (user, 14:25-14:29):** idea: active memory = 2 nearest turns raw; long-term bank =
  every older turn kept whole, the top-k most similar to the current clip RETRIEVED and given raw (no compressor to train;
  Memorizing Transformers / MemGPT-style). First an offline check, no training: `eval/retrieval_check.py` (frozen SHuBERT
  features, cosine on turn means or 2 s windows, with/without per-signer mean removed; judged by the English only:
  picked turn holds a content word of the target that the raw turns do not; vs recency and random). BIMBA option B not
  built while this is checked.
- 2026-12-21 **BIMBA as in the official code = option B (user, 14:21):** adapter first (as BIMBA's mm_projector), Mamba at
  Qwen's width (2048), output layer of the Mamba block zero-initialised (compressor starts as average pooling, as BIMBA's
  train.py), query outputs straight into Qwen (no layer after). Replaces the 2026-12-20 17:46 order (Mamba at 768, adapter
  after). Also (user): the loss must depend on the compressed tokens (as in BIMBA, where they are the video the model
  answers from); method to be chosen. Not built yet; Step A waits for both.
- 2026-12-21 **OpenASL BIMBA memory in two steps (user, 14:10):** the running joint BIMBA run is stopped. Step A =
  `stage2b_openasl_hybrid_bimba_memonly_qwen` (from 2a; only memory.* trains: BIMBA compressor, persistent tokens,
  markers; lr 1e-3, 500 warmup; rest frozen; LLaVA stage-1 style). Step B = everything trains, from step A's best (the
  OpenASL ECHO model and the start for dyadic). Open: when to stop step A; dyadic in one or two steps.
- 2026-12-21 **Compressor trained on its own, first on OpenASL, then on dyadic (user, 14:00):** the compressor is
  trained separately (memory-only phase) on OpenASL first and then on dyadic, because the OpenASL memory ablations need
  it too. Next step: compare raw-2 and raw-5 on dyadic (`dyadic_mem_qwen_oldcompressor_s1` vs `abl_raw5_s1` logs). Plain
  Mamba with all output frames put aside for now. Settings of the memory-only phase: to be decided.
- 2026-12-21 **BIMBA OpenASL run not continued; plain-Mamba design under discussion (user, 13:43):**
  `stage2b_openasl_hybrid_bimba_qwen` (running) is not kept. New idea (user): raw_turns 0; ALL earlier turns' frames
  -> plain Mamba -> ALL output frames -> adapter -> Qwen (no query slots, no compression), on OpenASL. Open: how to keep
  the Qwen input length manageable (discussed 13:43).
- 2026-12-21 **Batcher fixed for Qwen (user, 11:45):** a clip's cost = memory tokens + video frames + target tokens +
  start + persistent (+ state) tokens (one sequence), instead of max(memory + video, target); T5 keeps max. Applies to
  every run started from now (`model/build.py` make_loader, `model/data.py` LengthBatches one_sequence); runs already
  running keep the batches they built at start. Gradient checkpointing stays on for the BIMBA 2b run.
- 2026-12-21 **The paper is the user's (user, 11:40):** the user decides what goes in the paper; do not add "the paper
  states ..." notes or paper wording to options or plans unless asked. Batcher check (11:40): 298 of 27,563 OpenASL hybrid
  BIMBA batches are really over 16,000 Qwen positions (largest 17,570, counted 15,743): the batcher counts
  max(memory + video, target) instead of the sum (T5 rule left in for Qwen since 2026-12-16).
- 2026-12-21 **stage2b_openasl_hybrid_bimba_qwen: gradient checkpointing ON for Qwen (user plan of 11:20, applied 11:22):**
  at 60,000 the memory check still peaked at 86% on the batch with the most Qwen tokens (8 clips, 16,000); the
  most-memory-frames batch fell to 43%. batch_mem_frames stays 60,000. Test: same loss and gradients with and without
  checkpointing, fp32 and bf16 (`tests/test_translator.py`). Only this run uses it; other Qwen runs unchanged.
- 2026-12-21 **stage2b_openasl_hybrid_bimba_qwen: batch_mem_frames 60,000 (user, 11:20; replaces 80,000):** 80,000 passed
  the memory check but the run ran out of GPU memory at step 850 (inside Qwen; the check tests only 3 batches). If 60,000
  fails too: gradient checkpointing for Qwen (same results, ~25-30% slower per step). The crashed run's folder is kept as
  `runs/stage2b_openasl_hybrid_bimba_qwen_oom80k_s1`.
- 2026-12-20 **stage2b_openasl_hybrid_bimba_qwen: batch_mem_frames 80,000 (user, 21:33; replaces 120,000):** memory check
  at 120,000 peaked at 90% (batch with 120,000 memory frames, 13 targets, Qwen cost 13,520) and 87% (91,298 memory frames,
  Qwen cost 16,000); memory frames are the cause (BIMBA reads them at 768), so max_tokens stays 16,000. Re-check before the run.
- 2026-12-20 **Checkpoints stay `best` (lowest valid NLL) and `last` (user, 19:57):** no per-epoch saving, no memory-aware
  selection rule; the memory ablations use each run's `best`, picked by the same rule for every run.
- 2026-12-20 **Pretrain the BIMBA compressor on OpenASL first (user, 19:39-19:42):** new run
  `stage2b_openasl_hybrid_bimba_qwen` ("bimba" in the name, user): as the first 2b hybrid (from 2a, raw 2, up to 64
  earlier sentences, 4 persistent tokens) with the BIMBA compressor; stop after epoch 1; GPU memory check first. Then all
  dyadic ECHO runs (`dyadic_mem_qwen` and the `abl_raw*` built on it) start from it. Reasons: reviewers will ask why the
  memory was not pretrained; monologue and dialogue use the identical memory again. If the older-turn gaps still stay at 0
  in stage 3: options 1 (memory-only phase, rest frozen) + 3 (higher compressor learning rate), user 19:39. The current
  `abl_raw5` run (compressor trained on dyadic only) finishes first and is kept as that comparison.
  `stage2b_openasl_hybrid_qwen.yaml` now states the old compressor it ran with (adapter input, 256).
- 2026-12-20 **BIMBA queries = average pooling only (user, 18:29):** each query starts as the average of its piece of the
  turn, with no learned vector added (the 2026-12-19 version added one; kept only for runs trained with it). BIMBA: average
  pooling start beats learned start (Table 1); queries interleaved at regular intervals.
- 2026-12-20 **abl_raw5: batch_mem_frames 60,000 (user, 18:36; replaces 120,000):** the 86% batch had only 75,259 memory
  frames (6 targets, 15,510 Qwen tokens), so 120,000 did not split it; option A (60,000) chosen over lower max_tokens or
  gradient checkpointing.
- 2026-12-20 **abl_raw5: batch_mem_frames 120,000 (user, 18:23):** memory check peaked at 86% (most-memory-frames batch,
  6 targets) with 150,000; as the OpenASL hybrid fix. The other checks: 67-68%. 27 skipped tensors at init = the old compressor.
- 2026-12-20 **First run with the BIMBA compressor = raw turns 5 (user, 17:53):** `abl_raw5` (5 nearest turns raw + older
  turns through the BIMBA compressor, 4 persistent tokens, from the 2b hybrid checkpoint).
- 2026-12-20 **Stage 3 starts now with the BIMBA compressor (user, 17:52):** `dyadic_mem_qwen` from the 2b hybrid
  checkpoint; the new compressor starts untrained in stage 3 (option A). The earlier dyadic run (old compressor) is kept
  as `runs/dyadic_mem_qwen_oldcompressor_s1`.
- 2026-12-20 **Compressor exactly as BIMBA (user, 17:46):** the 2026-12-19 compressor added steps the user never approved
  (Mamba after the adapter on 2048-wide frames narrowed to 256, plus a new 256 -> 2048 output layer). Fixed:
  `compressor_input: encoder`, `compressor_dim: 768` in `configs/memory_echo.yaml`: the older turns' SHuBERT layer-mix
  frames (768) + interleaved query tokens -> bidirectional Mamba at 768 (LayerNorm, scan, residual; no projections) ->
  outputs at the query positions (8 per turn) -> the SAME adapter as the raw frames -> Qwen. The old version stays in the
  code only so runs trained with it (OpenASL 2b hybrid; dyadic_mem_qwen of 2026-12-20) load and evaluate. Lesson: build
  exactly what the user specified; any change to a method needs the user's approval first (rule 8).
- 2026-12-20 **Next stage-3 runs after ECHO main (user, 16:25):** hybrid with 5 raw turns (`abl_raw5`) and hybrid with
  8 raw turns (new `abl_raw8`, both + compressed older turns, from the 2b hybrid), to see whether more raw turns help;
  then the user picks what works among raw turns {2, 5, 8}. raw-16 deferred (user, 16:27: decide later, avoid very long
  memory input); `abl_raw16` kept, not run. Open (user): what "fall back" means (raw-only windows or the best hybrid),
  and when the no-memory baseline (`dyadic_nomem_qwen`, RQ1) runs.
- 2026-12-20 **OpenASL 2b hybrid stopped, stage 3 starts (user, 16:04):** hybrid best = epoch 1 (valid NLL 1.821;
  rawmem2 1.830, twin 1.841; memory_gap 0.090 at epoch 1, 0.07 -> 0.11 over the run; gap-set NLL rising after epoch 1 =
  overfitting as in every 2b run). No older_gap in this run (started before that code); measure it on `best` in evaluation.
- 2026-12-20 **Main motivation is NOT dialogue vs monologue (user, 11:22):** the paper's motivation = translating
  conversations needs the conversation's history, from both partners (shortened repeat references, pointing to spots set
  up earlier, short answers that need the partner's question); SLT translates each clip alone and loses this; DyadASL +
  ECHO address it (RQ1, RQ2). Dialogue vs monologue (OpenASL) is ONE analysis (RQ2-D), not the goal; it gets one line in
  the main text (2026-12-19 decision). The 11:04 entry's evidence supports this motivation; read it in this light.
- 2026-12-20 **Dyadic rationale = context, not the app (user, 11:04):** the paper leads with the research case: dialogue is
  where context matters most (references built by both partners, short answers that only make sense with the partner's
  turn), so it is the clearest test of whether SLT can use earlier turns; monologue (narrative) is more self-contained and
  is the comparison. Support: non-sentential utterances ~11% of BNC dialogue utterances, dependent on dialogue context
  (Fernandez & Ginzburg 2002); conversation = involved, situation-dependent reference vs explicit, elaborated reference
  (Biber 1988); conversation translation as a task (Fisher/CALLHOME, Post et al. 2013; WMT chat, Farajian et al. 2020).
  Use case (captions for non-signers) only briefly; limits stated (no Deaf-hearing conversations; access, not replacing
  interpreters). ASL support (found 2026-12-20, tracker): repeated signs reduce across mentions in dialogue, absent in
  monologue (Imai et al., LREC 2026, mocap STEM dialogue; the only direct dialogue-vs-monologue ASL study found);
  fingerspelled words and core signs shorten across repeated mentions (Martinez del Rio 2023; Wager 2012); pointing to
  spatial loci and null arguments are resolved from earlier discourse (Ranum et al. 2026; Lillo-Martin 1986;
  Koulidobrova 2017). The last three show ASL depends on earlier discourse in general, not dialogue specifically.
- 2026-12-20 **Measuring whether older (compressed) memory is used (user, 10:30-10:39; literature: related-work point 16):**
  build `older_gap` (NLL with only the raw recent turns minus full memory) and `older_swap_gap` (older turns from another
  conversation), reported for all targets with older turns AND a LoCoMo-style targeted subset (targets repeating a content
  word found only in older turns); Sankar-style disturbances at test (drop / shuffle order / swap the older turns).
  Backups if the compressor does not contribute: raw-turn dropout in training (first), compress less, then data weighting.
- 2026-12-20 **Hybrid stops after epoch 1 (user, 10:25; replaces "runs to its end" from 2026-12-19 22:56):** the
  OpenASL 2b hybrid runs until epoch 1 is validated and `best` is saved (all 4 epochs would take ~37 h more; every 2b
  run so far was best at epoch 1; memory_gap 0.088 at step 14,000), then stage 3 starts.
- 2026-12-19 **Starting checkpoints and raw-turn ablation (user, 23:05-23:08):** each memory design starts from its own
  OpenASL run: hybrid (`dyadic_mem_qwen`) from the 2b hybrid; raw-2 (`abl_window2`) and raw-5 (`abl_window5`) from the
  2b rawmem2 run (raw-5 reuses raw-2's, no OpenASL raw-5 run). raw-2 / raw-5 have NO persistent tokens (as rawmem2;
  the user wants persistent tokens in ECHO, which keeps them). New: hybrid with raw turns {2, 5, 16} = `dyadic_mem_qwen`,
  `abl_raw5`, `abl_raw16` (replace `abl_raw4`, deleted). raw-16 makes the decoder input long (up to ~36k memory frames):
  Plan (user, 23:10): run the GPU memory check first; raw-16 runs only if it fits, otherwise scale down to raw-8
  (`abl_raw8`, built only then); the paper states the reason (GPU memory).
- 2026-12-19 **Memory designs compared on dyadic, not OpenASL (user, 23:00):** raw-5 is NOT run on OpenASL. Stage 3 runs
  raw-2, raw-5 and the hybrid (ECHO) on dyadic as the check of the memory design (OpenASL is monologue). The OpenASL
  hybrid keeps running to its end; then stage 3 starts. Configs (user, 23:01): raw-2 = `abl_window2`, raw-5 = new
  `abl_window5` (replaces `abl_window4`, deleted), hybrid = `dyadic_mem_qwen`; starting checkpoints: see the 23:05 entry.
- 2026-12-19 **Stage 3 starts after the hybrid finishes (user, 22:56):** the hybrid runs to its end, then the GPU moves to
  stage 3 (dyadic main, baseline and all ablations). The two never run at the same time.
- 2026-12-19 **Skip the 2 test clips without stream files (user, 22:35):** ZA3od5mtLvo__6 and ZA3od5mtLvo__36 (SHuBERT
  crops came out empty; cause not investigated). Test is scored on 730 of 732 targets; the 2 units are also missing from
  later test targets' memory (the loader skips them). Mentioned in the paper only if it changes the results a lot
  (user, 22:36). Data prep for stage 3 DONE; data pre-flight READY
  (`data/check_dyadic_ready.py`, 2026-12-19): no leakage; usable train 2,094 / valid 296 (145 / 21 over 60 s, memory
  only); max memory frames per target ~36k; 11 clips have fewer frames than their cut times (features match the clips).
- 2026-12-19 **Dyadic data prep for stage 3 starts now (user, 22:05);** the stage-3 run decisions wait until the 2b
  runs are done. Prep = index the dyadic stream files, build the v1.1 lists, tags, kinematics, then the data pre-flight
  check `data/check_dyadic_ready.py` (leakage, missing stream files, >60 s targets, memory frames, config paths).
- 2026-12-19 **Dyadic is the main result (user, 21:30):** all ablations run on dyadic (stage 3), not OpenASL; the OpenASL
  memory experiments (rawmem2, raw-5, hybrid, twin) go to the appendix. Next: hybrid and raw-5 finish -> evaluate -> stage 3.
  The main text keeps one line each (user, 21:33): the OpenASL base result (on par with the state of the art) and the
  monologue-vs-dialogue memory gain (RQ2-D); details in the appendix.
- 2026-12-19 **(user, 21:36):** (a) the user stops raw-5 and the hybrid when they judge it (no cap from us); (b) dyadic
  data prep starts only when the user says so; (d) memory and no-memory runs keep different batch sizes; the paper states
  it and gives the reason (memory frames make each input longer and must fit in GPU memory; same data per epoch).
  (c) (user, 21:40) stage 3 follows the latest design: `dyadic_mem_qwen` = ECHO (`memory_echo.yaml`, from the 2b hybrid
  run) and every abl_*.yaml changes one thing from it. Removed (old pooled design only): bank_only, state_only_*,
  mamba_official; gold-text pair (dropped earlier). New: abl_raw4, abl_core_mamba. Still to build: text memory for ECHO
  (abl_text_pred, abl_video_predtext) and the compressor ablation (Mamba vs merged frames vs none).
- 2026-12-20 **Text-memory ablation will be run (user, 10:41):** memory = the model's own earlier translations (never gold),
  text only and video + text, against ECHO's video memory. Answers "why not use the earlier translations as memory?"
  (errors spread; English loses the spatial/visual link; copying would make RQ2-A trivial; prior SLT/ST work uses text
  context, Gaido et al. 2020 found text beat audio, so it is tested, not assumed). Needs code before stage-3 ablations.
- 2026-12-19 **ECHO memory design = `configs/memory_echo.yaml`, identical for monologue (OpenASL) and dialogue (dyadic):**
  2 nearest turns as raw frames; older turns compressed by Mamba over their frames (8 tokens each); **persistent tokens
  ON (4)**; no summary token. Reason: same design in both for evidence across them.
- 2026-12-19 **raw-2 and raw-5 have no persistent tokens: a deliberate design choice** (they isolate "do raw frames
  work" and "do older sentences help" on OpenASL). They are diagnostics, not paper baselines; the paper's short-window
  baseline is run in stage 3 with the ECHO design minus the older turns.
- 2026-12-19 **Titans** (user's paper) stays in the plan: persistent tokens (on in ECHO), Titans state core and its
  surprise analysis (RQ2-B) as stage-3 with/without comparisons.
- 2026-12-19 **Reconstruction loss dropped.** **Gold-text memory as input** is not part of RQ1 (dropped as a diagnostic).
- 2026-12-19 **Run order (changed by the user, 18:51):** twin done (best valid NLL 1.841 at epoch 1, ~97 min/epoch) ->
  **hybrid -> raw-5**; the twin's evaluation comes after both. The 1-epoch cap stays the user's call (runs start with the
  normal rule, patience 3). The number of raw recent turns is compared later on dyadic.
- 2026-12-19 **Compressor = official mamba_ssm** (installed from the prebuilt wheel; works on the Blackwell GPU).
- 2026-12-19 **Stage 3:** overfitting on the small dyadic set is accepted (first benchmark + same-recipe comparison);
  normal early stopping (patience 5), no epoch cap.
- 2026-12-19 **Evaluation:** decisions on valid; test once, at the end. Metrics: BLEU-1..4, chrF, ROUGE-L, BLEURT, NLL/word,
  paired bootstrap over videos; memory: own vs no vs another conversation's memory.
- 2026-12-18 **Paper framing:** monologue (one person's narrative) has its own context but is not dialogue; if OpenASL
  memory gains less than dyadic, that supports the story. Base system "on par with the state of the art" (not "beats").
- 2026-12-18 **No pooling** of earlier turns into one vector (it failed every time); the user's Mamba-over-frames idea.
- 2026-12-17 **Seeds:** seed 1 for the whole chain first; seeds 2-3 only if time. **Clean pipeline is final.**

## Paper motivation and citations
Motivation (2026-12-09): conversation partners build **common ground**; repeated references get shorter
and partner-specific (Clark & Wilkes-Gibbs 1986; studied in ASL by Sehyr et al. 2018), so a translator
needs memory of earlier turns, including the partner's. Related work outline and the **citation
tracker** (every citation with what it supports and whether it is checked) are in the project doc
`PAPER_motivation_related_work.md`. Add every new citation there.

## Research questions
- **RQ1 (method):** Does interaction memory improve dyadic SLT over no memory and short windows,
  using *predicted* (never gold) history at test time?
- **RQ2 (linguistics):** Which content improves, and how does that relate to articulation?
  Compare monologue (OpenASL, self-history only) with dialogue (self vs partner history).

## Plan in brief (section numbers match `docs/PLAN.md`)
- **§0a Annotation checks**: done (see Data status).
- **§0 Dyadic split:** split by whole conversation (70/10/20 by targets, ≥ 10 test conversations),
  stratified by conversation length, long turns and source; plus a signer-unseen test subset if
  possible. Freeze it as `splits/dyadic_split_v1.csv` **before any training** and never change it.
- **§1 Data:** per-video annotation files; count check (annotated stretches vs transcript lines);
  back-channel labels; fixed padding added in code; six per-turn tags for RQ2; automatic person
  boxes; OpenASL pseudo-dialogue; SHuBERT features per stream + MediaPipe keypoints.
  **Causality rule:** a turn may enter memory only if it ended before the current turn starts; plus
  (2026-12-11) the earlier units of the current turn by the same signer that ended before the current unit starts.
- **§1b Long turns:** sentence segmentation by monotonic DP alignment (training data only), checked
  against an OpenASL answer key, with a go/no-go rule. At test, segmentation never uses reference
  text; scoring is at whole-turn level.
- **§2 Model and §3 Training stages:** see the section **Pipeline (agreed with the user 2026-12-14)** below; it
  replaces the earlier versions (frozen SHuBERT + re-extraction, 16 pieces per unit, stage 1b). Memory = bank (one
  entry per earlier turn: visual vector + self/partner + turn distance, all turns kept, cap tested on valid) +
  compressed state (Mamba main; MTS / GRU / Titans as ablations) + persistent tokens [memory replaced 2026-12-19 by the
  ECHO memory, `configs/memory_echo.yaml`; see the Decision log]. Decoders T5-base, ByT5-base,
  Qwen3-1.7B-Base + LoRA. Reasons and citations: project docs `DECISIONS_architecture_2026-12-09.md` and
  `PAPER_motivation_related_work.md`.
- **§4 Evaluation:** chrF, BLEU, a neural metric, per-word NLL; conversation-level paired
  bootstrap, 3 seeds, 95% CIs; model selection on valid only; shuffled-video check at test.
- **§5 RQ2 analyses:** mention-number analysis (visual-only memory), articulation link, tags,
  monologue vs dyadic, stream ablation.
- **§6 Pitfalls:** see the table in the plan; most are enforced by tests in `tests/`.

## Dataset v1: FROZEN (2026-12-09)
`dataset/dyadasl_v1.csv` (+ `.report.txt`, `.meta.json`; guard test `tests/test_frozen_dataset.py`):
131 videos, 3,440 units, 3,326 translation targets (train 2,267 / valid 319 / test 740). Made by
`merge_annotations.py` + `apply_review.py` from `decisions/` (video decisions, signer map, name pairs,
text edits) and all review answers in `decisions/review_answers/`. Memory-only videos (no targets):
OaSmZgZIbeI, 3aGXbKMHrTU, ao0f8kKzaHk, -wHM55tu2wE. Never change v1; later fixes go into a new file
(v1.1: tool second opinion for the 47 annotator-2-only train videos, automatic rules, no review).

## Dataset v1.1 and crops (2026-12-10): the data we train on
- `dataset/dyadasl_v1.1.csv` (`data/build_v1_1.py`): v1 + the tool's second opinion for 43 annotator-2-only
  train videos, automatic rules (disputed -> annotator 2; tool-only kept; suspicious -> memory only; names
  follow annotator 2). MzoVgNGuDrs left out (`decisions/v1_1_drop_videos.csv`). Valid/test units as in v1.
  Still without a tool file: D9dLrRJzRhw, IuLwR6dbj7E, yi95GoEt0bM (and -wHM55tu2wE, memory-only).
  Annotation errors found later go to `decisions/v1.1_annotation_issues.csv`.
- Crops: YOLO tracks -> `features/choose_signer.py` (one box per camera shot; cut = all person numbers
  change in a new place, or the number of people changes for >= 1 s; edge trim at a cut <= 2.5 s from a unit
  edge next to another signer's turn) -> crop check answers in `decisions/crop_check/` -> `features/cut_clips.py`
  -> `clips/` + `clips/clips.csv` (re-cuts only what changed). Method tested on a fixed 40-unit answer key
  (`decisions/crop_sample/`, `features/crop_sample.py --score`).
- Lists: `data/build_lists.py --dataset dataset/dyadasl_v1.1.csv --clips clips/clips.csv` -> train 2,239 /
  valid 317 / test 732 targets. Left out completely (no target, not in memory): no clip, unsure crops, and
  units in `decisions/left_out_units.csv` (signing hidden in a left-out shot).
- **Folder layout (user, 2026-12-10): all input data in `data-bin/dyadasl/`** (not in git; script defaults
  point here): `clips/` (final crops `VIDEO/VIDEO__LINES.mp4` + `clips.csv`), `lists/` (training lists),
  `crops/` (`tracks/`, `crops_plan.csv`), `annotations/` (merges, tool files, agreement, signer names).
  In git (small, versioned, read by the code): `dataset/`, `splits/`, `decisions/`.
  Outside code and weights (not ours, not data; ignored by git): `third_party/` (`SHuBERT/` official code,
  `shubert_weights/` SHuBERT + DINO checkpoints + MediaPipe .task files). Never put tools or models in data-bin.
- Next: SHuBERT on `data-bin/dyadasl/clips/` (user, all layers; running). Model code: done (see Code layout).

## Data status (2026-11-25)
- **Annotation sources:** annotator 2 (a student, not fully trusted) and annotator 1 (an automatic
  tool, 1 s off on average, never marks overlaps). Neither is the answer key by default.
- **Merge rules** (`data/merge_annotations.py`): shared videos use annotator 2, but the tool fills
  lines annotator 2 skipped and replaces annotator-2 turns that fail a check when the tool's passes.
  Single-source videos use that source. A blank annotator-2 signer is filled from the name at the
  start of the annotation text, else from the tool's signer for that line. Every unit gets
  `source`, `confidence` (confirmed / plausible / suspicious) and, for plausible,
  `plausible_kind` (single_source / disputed). No transcript is read (annotation-first).
  Tool times (rounded or ~1 s off): refined later by snapping to hand movement at the cropping
  step (option c, approved 2026-12-02). Caption pieces are joined into sentences; `turn_id` groups
  units into speaking turns (a back-channel keeps the turn it interrupts).
- **Names:** `data/signer_names.py` -> `signer_names.csv` (person ids; user still checks the
  "DAILY MOTH" labels, generic roles and multi-person labels; not blocking).
- **Old v1 timestamps:** "old baseline", only for comparison and ablation ABL-DATA1.
- **§0 split: DONE and FROZEN** -> `splits/dyadic_split_v1.csv` (+ `.meta.json`): 129 conversations,
  train 88 / valid 13 / test 28 (68.8 / 10.2 / 20.9% of targets). Hosts Alex, Renca, Callie are
  in all sets; no guest in two sets; all test conversations are unseen-guest. Never re-split;
  after name edits use `make_split.py --report_only`.
- **Open:** whether test targets are confirmed-only (dataset-building filter, split unchanged);
  "long unit" threshold (placeholder 40 words).
- **Next:** person boxes + features (SHuBERT per stream, MediaPipe), people index for name checks.

## Code layout (full pipeline built 2026-12-12; run order in `configs/README.md`)
- `data/` dyadic lists (`build_lists.py`: lists + `*_units.csv`), OpenASL / YouTube-ASL lists (`build_corpus_lists.py`),
  split, dataset building and review scripts
- `features/` crops, SHuBERT extraction (`shubert_extract.py`), `index_features.py` (features.csv / streams.csv),
  `reextract_shubert.py` (after stage 1), `compress_memory.py` (K pieces per unit, MA-LMM merging)
- `model/` `encoder.py` (layer mix, adapter, SHuBERT streams), `memory.py` (bank + state + persistent tokens, text
  content, memory dropout), `state_cores.py` (mamba, mts, gru, titans), `translator.py` (T5 / Qwen3+LoRA, prefix,
  score / translate / attention), `data.py` (loader), `build.py`, `config.py`
- `train.py` + `configs/` (one YAML per experiment, `base:` inheritance)
- `eval/` `evaluate.py` (translations, NLL real / no / swapped memory, swapped video, tokens, attention, surprise,
  bank curve, pause-cut windows; `--hide_streams` RQ2-E, `--memory_from self|partner` 19b), `metrics.py` (BLEU-1..4,
  chrF, ROUGE-L, BLEURT-20, NLL, bootstrap), `analyses.py` (CXMI, P-CXMI, attention, surprise; RQ2 built 2026-12-17:
  `gains` RQ2-D/E, `mentions` RQ2-A, `tags` RQ2-C, `kinematics` RQ2-B), `windows.py`, `check_video_use.py`
- RQ2 inputs: `data/make_tags.py` (six per-turn tags + check sheet for the 3 visual tags), `features/kinematics.py`
  (wrist path, signing space, time per word from the body stream). RQ2-A repeated mentions: English side only
  (option a, user 2026-12-17); side-by-side visual check of ~50 pairs later (option b).
- `tests/` causality, shapes, padding invariance, end-to-end train -> evaluate -> metrics -> analyses (tiny offline
  models); torch tests skip without torch/transformers/peft
- Training libraries: `requirements_train.txt`, installed into the `feature_extraction` env (no new env).

## Pipeline (agreed with the user 2026-12-14; replaces the 2026-12-11/12 stage plan; run order in configs/README.md)
- SHuBERT runs inside the model from the stream files in every stage and keeps fine-tuning (as in the SHuBERT paper,
  arXiv 2411.16765v3 Sec. 4.2): no re-extraction of features in the main pipeline.
- Stage 1 YouTube-ASL single captions, no memory, paper phase-1 recipe (250K steps, cosine, 10K warmup, lr 5e-4
  decoder / 5e-5 SHuBERT, wd 0.1, label smoothing 0.2). Stage 1b (spans) dropped.
- Stage 2a OpenASL single sentences, no memory (paper phase 2: 50K steps, 5K warmup, lr 1e-4). Stage 2b OpenASL
  single + multi-sentence spans (train and valid), memory ON (self). Stage-2b twin: same, memory off.
- Stage 3 dyadic: main with memory (from 2b), RQ1 baseline without memory (from the 2b twin).
- Memory: earlier units go through the current SHuBERT at every step (no gradient into SHuBERT from memory, no
  dropout); all frames of a turn -> attention -> one entry (16-piece compression dropped, user 2026-12-14).
  [Replaced 2026-12-18/19: no pooling; the ECHO memory, `configs/memory_echo.yaml`, see below and the Decision log.]
- Decoders: T5-base, ByT5-base (the paper's), Qwen3-1.7B-Base + LoRA (1.7B instead of 4B, user 2026-12-15). Compare
  with eval metrics and NLL per word.
- Decoder decision (user, 2026-12-15): **T5-base is the main decoder** for all stages (stage 1 done: valid NLL 2.627,
  video gap ~2). ByT5 stage 1 in bf16 collapsed (decoder ignores the video; encoder values ~1e5 lose clip differences in
  bf16; same collapse reported by MoGloss, arXiv 2611.25333); precision test (bf16 / fp32 / encoder fp32, 5,000 steps)
  failed for all three -> **ByT5 dropped** (user, 2026-12-15). Qwen3-1.7B short test (3,000 steps, max_tokens 16000):
  video gap rises 0.001 -> 0.26 (T5 reference 0.21), NLL 3.01 vs 3.24, but ~9x slower than T5 (51 vs 5.5 min, shared GPU).
- **Decoder for stages 2-3 and all ablations: Qwen3-1.7B-Base + LoRA** (user, 2026-12-16). Stage 1 full valid set (27,562),
  Qwen vs T5: BLEU-4 18.72 vs 14.56, chrF 40.31 vs 36.35, BLEURT 0.54 vs 0.49, NLL/word 2.96 vs 3.98 (all CIs far from 0).
  Qwen runs: max_tokens 16000, no gradient checkpointing, 71% GPU memory (no second job fits). T5 configs kept (if time).
- **YouTube-ASL leak check (2026-12-16):** 18 of the 131 dyadic videos were in our YouTube-ASL train split (15 dyadic
  train, 2 valid, 1 test: EslZp7UiTck); OpenASL valid/test: 0 overlap. Decision (user): retrain stage 1 (Qwen) and 2a on
  `data-bin/ytasl/lists_clean/` (no dyadic and no OpenASL video in train/valid/test). Old runs renamed `*_leaky`
  (used only for the T5-vs-Qwen decoder choice). `train.py` now refuses to write into a folder that already has a run.
- **Clean pipeline is final** (user, 2026-12-17). Clean stage 1 (Qwen, lists_clean, ~25% fewer captions, patience 3):
  best valid NLL 2.415 at epoch 12, video gap 1.71. Clean 2a: best valid NLL 1.775 (leaky 1.712). OpenASL test (962
  scored), clean vs leaky: BLEU-4 25.32 vs 27.78, chrF 49.66 vs 50.96, BLEURT 0.65 vs 0.66 (clean lower: all OpenASL
  videos removed from stage 1, as SHuBERT did). Same protocol as SHuBERT, which reports 23.2 BLEU / 60.6 BLEURT: we beat it.
- **2b memory unused (2026-12-18):** full 2b overfit from epoch 1 (valid NLL 1.848 -> 1.919 -> 2.020; before training
  1.793) and the memory stayed unused (`eval/check_memory_use.py` on best: no bug, entries differ and gradients
  arrive, but memory gap +0.003, attention per bank entry 12x below a video frame). Stopped after epoch 3. Decision
  (user): option A = `stage2b_openasl_memonly_qwen` (only memory.* trained, rest frozen at 2a, lr 1e-3; no twin:
  stage-3 no-memory starts from 2a). If its memory gap stays ~0: go to stage 3 directly (option C).
- **Memory design fix (user, 2026-12-18):** the 2b memory squeezed each earlier sentence into ONE attention-pooled vector
  and ran Mamba over those vectors (not over frames, as the user had intended). New option `memory.n_queries` K: K learned
  queries per earlier turn -> K bank tokens per turn (Perceiver Resampler / Q-Former style); first test
  `stage2b_openasl_memonly_k8_qwen` (K 8). Mamba over frames (user's design) needs `mamba_ssm` (not installed yet).
- **Memory runs 2026-12-18:** A (memory-only, K 1) memory_gap -0.003 at step 3000 (failed); K 8 -0.002 at step 1000.
  Next (user, option b): reconstruction objective `model.recon_weight` (+ `recon_entries`, `data.recon_texts`): an earlier
  sentence's K memory tokens alone must let the decoder write its English (BLIP-2 style; gold English = training target
  only, memory stays video-only at test). Config `stage2b_openasl_memonly_k8_recon_qwen`. Logs train `recon`, valid
  `memory_recon`. Gold-text memory as INPUT is only a labelled oracle diagnostic, never part of RQ1.
- **No pooling (user, 2026-12-18):** working systems never squeeze an earlier segment into one vector (dialogue LLMs:
  text; context-aware ST: concatenation, zhang2021beyond; long-video LLMs: frame tokens merged by similarity, MA-LMM notes
  temporal average pooling is worse). New `memory.entry_mode: merge` (`merge_tokens` M; null = all frames): an earlier
  turn's adapter frames in order, video type marker + zero-initialised learned self/partner and distance markers.
  Configs (everything trains, from 2a): `stage2b_openasl_rawmem2_qwen` (raw frames of the 2 nearest sentences, no state,
  no persistent tokens; decisive test, stop by step 3,000 if memory_gap ~0) and `stage2b_openasl_merge16_qwen` (16 merged
  tokens per sentence, all history, Mamba state).
- **Raw frames work (2026-12-19):** `stage2b_openasl_rawmem2_qwen` (2 nearest sentences raw): memory_gap 0.07-0.11 all
  through training; OpenASL valid CXMI 0.062 [0.050, 0.073] (62% of sentences better; ~0 without earlier sentences); vs 2a
  BLEU-4 -1.6, NLL/word +0.07 (2b training overfits: best epoch 1, valid 1.830 vs 2a 1.793). Twin done: best valid NLL
  1.841 at epoch 1 (2b re-trains on sentences 2a already learned; related-work point 15).
- **ECHO hybrid memory (user's design, 2026-12-19; deep review = related-work point 13):** `entry_mode: hybrid`: the
  `raw_turns` nearest turns as raw frames; every OLDER turn compressed to `compress_tokens` tokens by `FrameCompressor`
  (bidirectional Mamba over the older turns' frames, oldest first, query tokens interleaved per turn, outputs at query
  positions; BIMBA-style). Compressor = official Mamba (`compressor_impl: official`): mamba_ssm 2.3.2.post1 installed
  from the Astral prebuilt wheel index (no nvcc on the server), checked on the Blackwell GPU with
  `eval/check_mamba_install.py` (38 ms fwd+bwd for 8 x 12,000 x 256 vs 97 ms for our plain-PyTorch Mamba-2,
  `model/ssd.py`, kept as fallback `compressor_impl: ssd`). Configs: `stage2b_openasl_rawmem5_qwen` (raw 5
  nearest; does older context help on OpenASL?) and `stage2b_openasl_hybrid_qwen` (raw 2 + compressed older, up to 64).
  Order (user, changed 2026-12-19 18:51): twin -> hybrid -> raw-5; recent-raw count ablated later on dyadic.
  Hybrid memory check (2026-12-19): the batch with the most memory frames peaked at 87% -> `batch_mem_frames` 120,000 in
  the hybrid config (only the heaviest batches are split; every sentence keeps its full memory).
- **Reconstruction objective dropped (user, 2026-12-19):** never run (built for K-query pooling, superseded by raw frames);
  not used in ECHO or its ablations. Code stays (`recon_weight` 0 by default).
- **One memory design for monologue and dialogue (user, 2026-12-19):** `configs/memory_echo.yaml` is the single source of
  the ECHO memory (hybrid: 2 raw recent turns + Mamba-compressed older turns, 8 tokens each; **4 persistent tokens ON**,
  user; no summary token). Used by `stage2b_openasl_hybrid_qwen` and, when stage 3 is prepared, by the dyadic ECHO
  configs; the stage-3 ablations then change one thing at a time from it. rawmem2 / rawmem5 have no persistent tokens
  by design (OpenASL diagnostics; see Decision log).
- Later ablation (user): features from the stage-1 SHuBERT (features mode, reextract + compress code kept).

## Implementation notes (2026-12-12, still valid unless replaced above)
- Compressed-state cores: **Mamba** (main default; real Mamba block: causal conv + selective scan; optional official
  `mamba_ssm`), MTS (copied from DyMem v1, repo `lipishan/dyadic-slt-memory`), GRU, Titans neural memory. Final core
  chosen on valid. At initialisation Mamba/GRU barely react to the oldest of 30 turns (as DyMem v1 found); MTS 5%.
- Text memory (ablations): each entry's English is embedded with the decoder's embeddings and attention-pooled.
  Predicted English = the dyadic no-memory model's translation of every unit (`evaluate.py --all_units`); note: on
  TRAIN units these predictions come from a model trained on them (closer to gold than at test).
- Long test units: cut where both wrists rest (SHuBERT body features) into pieces <= 30 s; forced cuts counted.
- Model selection: valid NLL. Gates logged each validation: video gap, memory gap.
