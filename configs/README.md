# ECHO experiments: configs and run order

One YAML file per experiment (`base:` = inherits; only the differences are written). Run any of them with
`python train.py configs/<name>.yaml --seed N` → `runs/<name>_s<N>/` (`best/` = lowest valid NLL, `log.jsonl`).
Every later stage starts from the stage before with the **same seed** (`init_from: ...s{seed}/best`).

## Files
| kind | files |
|---|---|
| shared bases | `base_t5.yaml`, `base_qwen.yaml`, `data_ytasl_single.yaml`, `data_ytasl_mixed.yaml`, `data_openasl.yaml`, `data_dyadic.yaml`, `memory_main.yaml` |
| stage 1 (YouTube-ASL, SHuBERT fine-tuned) | `stage1a_ytasl_single_{t5,qwen}`, `stage1b_ytasl_mixed_{t5,qwen}`; if time: `stage1a_ytasl_single_t5_frozen_shubert` |
| stage 2 (OpenASL, self-memory) | `openasl_nomem_{t5,qwen}`, `openasl_mem_{t5,qwen}` |
| stage 3 (dyadic, self + partner memory) | `dyadic_nomem_{t5,qwen}` (RQ1 baseline), `dyadic_mem_{t5,qwen}` (main) |
| memory ablations (dyadic, T5, from `openasl_mem_t5`) | `abl_bank_only`, `abl_state_only_{mamba,mts,gru,titans}`, `abl_core_{mts,gru,titans}`, `abl_mamba_official`, `abl_no_persistent`, `abl_bankcap_{8,16,32}`, `abl_window{2,4}` (RQ1 short windows), `abl_k{8,32}`, `abl_entry_dropout` |
| text-memory ablations | `abl_video_predtext`, `abl_text_pred` (predicted English of the no-memory model), `abl_text_gold`, `abl_video_goldtext` (**oracles**, label them so) |
| if time | `abl_trained_shuffled_memory` |

Main memory (`memory_main.yaml`): bank of all earlier turns + **Mamba** compressed state + 4 persistent tokens, video only.
The compressed-state core of the final system is chosen on **valid** from `dyadic_mem_t5` (Mamba) and `abl_core_{mts,gru,titans}`.

## Run order (on the server, `feature_extraction` env, repo root)
0. `pip install -r requirements_train.txt` (once; into feature_extraction).
1. **Dyadic lists** (adds same-turn memory + the units table): `python data/build_lists.py`
2. **Stage 1 data**: YouTube-ASL lists (`data/build_corpus_lists.py --name ytasl ... --history none --spans --split_col ""`,
   column names of your caption table as arguments) and `python features/index_features.py --dir <ytasl shubert dir> --kind streams`.
   Link or copy so that `data-bin/ytasl/lists/` and `data-bin/ytasl/shubert/streams.csv` exist (paths in `data_ytasl_single.yaml`).
3. **Stage 1**: `train.py configs/stage1a_ytasl_single_t5.yaml`, then `stage1b_ytasl_mixed_t5.yaml`. Gate: `video_gap` in the log must be clearly > 0.
4. **Re-extract with the fine-tuned SHuBERT** (dyadic and OpenASL):
   `python features/index_features.py --dir data-bin/dyadasl/shubert --kind streams`, then
   `python features/reextract_shubert.py --ckpt runs/stage1b_ytasl_mixed_t5_s1/best --streams data-bin/dyadasl/shubert/streams.csv --out data-bin/dyadasl/shubert_ft`,
   then `python features/compress_memory.py --features data-bin/dyadasl/shubert_ft/features.csv --out data-bin/dyadasl/memory_ft_k16`
   (and `--k 8`/`--k 32` into `memory_ft_k8`/`memory_ft_k32` for those ablations). Same for OpenASL into `data-bin/openasl/`.
5. **OpenASL lists**: `python data/build_corpus_lists.py --name openasl --table <openasl-v1.0.tsv> --history self --exclude_videos decisions/dyadic_videos.txt --out_dir data-bin/openasl/lists`
6. **Stage 2**: `openasl_nomem_t5`, `openasl_mem_t5` (3 seeds). Evaluate on OpenASL test.
7. **Stage 3**: `dyadic_nomem_t5`, `dyadic_mem_t5` (3 seeds).
8. **Evaluation**: `python eval/evaluate.py --run runs/<run> --split test --tokens --attention --bank_curve 1 2 4 8 16 32 all`;
   `python eval/metrics.py --a runs/dyadic_nomem_t5_s*/eval_test --b runs/dyadic_mem_t5_s*/eval_test --bleurt`;
   `python eval/analyses.py {cxmi,pcxmi,attention,surprise} --eval runs/dyadic_mem_t5_s*/eval_test`.
9. **Ablations** (seed 1; main comparison 3 seeds). Text ablations first need
   `python eval/evaluate.py --run runs/dyadic_nomem_t5_s1 --all_units` (writes `all_units/pred.csv`).
10. **Qwen**: the same stages with the `_qwen` configs (main system).

Model selection on valid only (`--split valid`); test is scored once per final system.
