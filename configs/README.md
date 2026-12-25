# ECHO experiments: configs and run order (pipeline agreed 2026-12-14)

One YAML file per experiment (`base:` = inherits; only the differences are written). Run any of them with
`python train.py configs/<name>.yaml --seed N` → `runs/<name>_s<N>/` (`best/` = lowest valid NLL, `log.jsonl`).
Every later stage starts from the stage before with the **same seed** (`init_from: ...s{seed}/best`), except
stage 2b: seeds (user, 2026-12-15) are repeated only **from 2b onward** for the main comparison (memory vs no memory),
so every 2b run (memory and twin, any seed) starts from the one 2a run `stage2a_openasl_<dec>_s1/best`.
Seeds 2 and 3: `stage2b_openasl_{mem,nomem}_<dec> --seed N`, then `dyadic_{mem,nomem}_<dec> --seed N`. Stages 1 and 2a
and all ablations run with seed 1 only.

## The pipeline
SHuBERT runs **inside the model** from the stream files (face, hands, body) in every stage and keeps fine-tuning,
as in the SHuBERT paper. Memory: earlier turns go through the current SHuBERT at every step (no gradient into
SHuBERT from memory) and all their frames are read (no 16-piece compression).

| Stage | Data | Memory | Starts from | Recipe |
|---|---|---|---|---|
| 1 | YouTube-ASL, single captions | off | official SHuBERT | paper phase 1: 250K steps, cosine, 10K warmup, lr 5e-4 decoder / 5e-5 SHuBERT, wd 0.1, label smoothing 0.2 |
| 2a | OpenASL, single sentences | off | 1 | paper phase 2: 50K steps, 5K warmup, lr 1e-4 (SHuBERT 5e-5) |
| 2b | OpenASL, single sentences + multi-sentence spans (train and valid) | **on** (self) | 2a | as 2a |
| 2b twin | same as 2b | off | 2a | as 2a |
| 3 main | dyadic | **on** (self + partner) | 2b | as 2, by epochs (30, 300 warmup steps) |
| 3 baseline (RQ1) | dyadic | off | 2b twin | as 3 main |

The twin exists only so that the two dyadic models differ in memory alone.

**ICAE-style memory slots (user 2026-12-23), run order:**
1. `python data/build_slot_lists.py` -> `data-bin/slots/` (OpenASL + dyadic train / valid, no memory; leakage check)
2. `python train.py configs/slots_pretrain_openasl_dyadic_from2a_qwen.yaml` (step 2: from 2a, only the slot encoder
   trains; valid_nll = English from the 8 slots alone)
3. `python features/make_slots.py --run runs/slots_pretrain_openasl_dyadic_from2a_qwen_s1` -> saved slots of every
   dyadic unit (`make_slots.py --fake FILE` writes random slots for the step-3 GPU memory check only, which needs
   `ECHO_ALLOW_FAKE_SLOTS=1`; training refuses that file)
4. `python train.py configs/dyadic_slots_raw2_from2a_frozenshubert_qwen.yaml` (step 3: the 1.959 run's settings,
   2 nearest turns raw + every older turn as its saved slots)

**Older-turn count (user 2026-12-24):** `dyadic_retrieval_raw2_k{0,5,8}_from2a_frozenshubert_qwen` = the 1.959 run
(k 2) with 0 / 5 / 8 retrieved older turns; the best k on valid NLL becomes the main model. GPU memory check
(`--check_memory`) first for each; k 0 = only the 2 nearest turns (short-window baseline).

**Step-4 ablations (user 2026-12-24; experiment tracker):** all build on `main_model_qwen.yaml` (= the best k; now k 2)
and change one thing, from 2a's best: `abl_self_only_qwen` (memory = own turns only), `abl_partner_only_qwen` (partner's
turns only), `abl_no_markers_qwen` (who signed hidden), `abl_nearest4_k0_qwen` (4 latest turns, no retrieval). After
the k runs: set the base of `main_model_qwen.yaml` to the best k config. GPU memory check first for each.
`abl_time_pieces_qwen` (4.4): memory cut every median-turn-length frames instead of at turns, no who-signed or
distance marker.

**Batching (user 2026-12-15):** fairseq-style. Each clip costs max(video frames, target tokens); clips are sorted by
cost, and neighbouring clips fill a batch while clips x largest cost <= `max_tokens` (padding included) and at most
`batch_size` (16) clips: the SHuBERT paper's 16 clips per update. No clip is skipped for length in stages 1-2 (the
dyadic training keeps the user's 60 s). Set `max_tokens` per decoder with `python train.py CONFIG --check_memory`:
one full training step on the heaviest batches, peak GPU memory must stay below 85%. Evaluation has its own
`--max_tokens` / `--batch_size` (translation uses the budget / beam size).

## Files
| kind | files |
|---|---|
| shared | `base_{t5,byt5,qwen}.yaml`, `recipe_stage{1,2,3}.yaml`, `data_ytasl.yaml`, `data_openasl.yaml`, `data_openasl_spans.yaml`, `data_dyadic.yaml`, `memory_main.yaml` |
| stage 1 | `stage1_ytasl_{t5,byt5,qwen}`; if time: `stage1_ytasl_t5_frozen_shubert` |
| stage 2 | `stage2a_openasl_{dec}`, `stage2b_openasl_mem_{dec}`, `stage2b_openasl_nomem_{dec}` (Qwen: `stage2b_openasl_twin_qwen`) |
| stage 3 | `dyadic_mem_{dec}` (main), `dyadic_nomem_{dec}` (RQ1 baseline) |
| memory ablations (dyadic, Qwen3; rebased on ECHO 2026-12-19, each changes one thing from `dyadic_mem_qwen` = `memory_echo.yaml`) | `abl_window{2,5}` (raw-2 / raw-5: nearest turns raw, no older turns, no persistent tokens, from the OpenASL rawmem2 run; with `dyadic_mem_qwen` = hybrid they are the dyadic memory-design comparison, user 2026-12-19), `abl_raw{5,16}` (hybrid with 5 / 16 raw recent turns; 2 = main), `abl_bankcap_{8,16,32}` (earlier turns kept), `abl_core_{mamba,mts,gru,titans}` (+ one summary token), `abl_no_persistent`, `abl_entry_dropout` |
| retrieval memory (dyadic, user 2026-12-21) | `dyadic_retrieval_qwen` (2 nearest turns raw + 2 older turns retrieved at every step with the current SHuBERT, raw, in time order; 4 persistent tokens; from the 2b twin); `dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen` (same, from 2a, SHuBERT frozen); learning-rate tuning: `..._lr3e-5_qwen`, `..._lr1e-5_qwen`; nearest-turn dropout: `..._rawdrop0.5_qwen`; layer mix + adapter frozen too: `..._frozenadapter_qwen`; matched no-memory baseline: `dyadic_nomem_from2a_frozenshubert_qwen`; ranking loss on the frozen-adapter run: `..._frozenadapter_rank_qwen`; video-text memory (user 2026-12-22): `..._videotext_qwen` (each memory turn = label + frames + its English; train English gold/2a 50/50, valid 2a; test: `evaluate.py` translates turn by turn with the model's own outputs; needs 2a's `pred.csv`) |
| text-memory ablations | `abl_text_pred`, `abl_video_predtext` (predicted English of the no-memory model): **not runnable yet**, text memory for ECHO needs code. Gold-text memory dropped (Decision log 2026-12-19) |
| if time | `abl_trained_shuffled_memory`; later: features from the stage-1 SHuBERT (features mode, `features/reextract_shubert.py` + `features/compress_memory.py`) |

`{dec}` = `t5`, `byt5` (the paper's decoder) or `qwen` (Qwen3-1.7B-Base + LoRA). **Decision (user, 2026-12-16): Qwen3
is the decoder for stages 2-3 and all ablations** (`abl_*` build on `dyadic_mem_qwen`); ByT5 dropped (collapsed in bf16). Compare decoders with BLEU / chrF /
ROUGE-L / BLEURT and **NLL per word** (NLL per token depends on the tokenizer).

## Data each stage needs
- Stage 1: `data-bin/ytasl/ytasl/streams.csv` (`features/index_features.py --kind npz`) and `data-bin/ytasl/lists_clean/`
  (`data/build_corpus_lists.py --name ytasl --jsonl train=... valid=... test=... --history none --exclude_videos
  decisions/dyadic_videos.txt data-bin/openasl/openasl_videos.txt`): no dyadic and no OpenASL video (user, 2026-12-16).
- Stage 2: OpenASL stream files indexed into `data-bin/openasl/openasl/streams.csv`; lists with
  `data/build_corpus_lists.py --name openasl --table <openasl-v1.0.tsv> --history self --spans --exclude_videos decisions/dyadic_videos.txt --out_dir data-bin/openasl/lists`.
- Stage 3: the dyadic stream files from the SHuBERT extraction indexed into `data-bin/dyadasl/shubert/streams.csv`
  (`features/index_features.py --dir data-bin/dyadasl/shubert --kind streams`) and the lists (`data/build_lists.py`).
  Then `data/make_tags.py`, `features/kinematics.py` and the data pre-flight check `data/check_dyadic_ready.py`.

## Evaluation
`python eval/evaluate.py --run runs/<run> --split test --tokens --attention --bank_curve 1 2 4 8 16 32 all`;
`python eval/metrics.py --a runs/dyadic_nomem_qwen_s*/eval_test --b runs/dyadic_mem_qwen_s*/eval_test --bleurt`;
`python eval/analyses.py {cxmi,pcxmi,attention,surprise} --eval runs/dyadic_mem_qwen_s*/eval_test`.
Text-memory ablations first need `python eval/evaluate.py --run runs/dyadic_nomem_qwen_s1 --all_units`.
Model selection on valid only (`--split valid`); test is scored once per final system.

## Next ablations (built 2026-12-25; user 10:42-11:01), each one change from `main_model_qwen.yaml`, from 2a's best
Group 1 (RQ evidence): `abl_nearest5_k0_qwen` (4.6), `abl_trained_shuffled_memory_qwen` (4.7), `abl_text_only_qwen`
(4.8: picked by video, given as words; training text 50/50 gold / 2a, test = own translations).
Group 2 (design checks): `abl_summary_{mamba,mts,gru,titans}_qwen` (7.3/7.4: one summary token over ALL earlier
turns), `abl_no_persistent_qwen` (7.5), `abl_pick_dropout_qwen` (7.6: 0.2, after picking).
Backup (not run now): `abl_search{8,16,32}_qwen` (7.2). Gradient checkpointing: decided after the memory checks.
