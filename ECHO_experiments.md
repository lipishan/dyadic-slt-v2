# DyadASL interaction and video–text experiments

Use the same stage 2a initialization, frozen SHuBERT, training split, seeds and decoding settings in all four runs. The first row is the existing configuration. All paths below are relative to the repository root.

| Configuration in configs/ | Query | Historical decoder inputs |
|---|---|---|
| dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen.yaml | Target | Video |
| echo_interaction.yaml | Target + recent roles | Video |
| echo_pairs.yaml | Target | Labelled video and English |
| echo_interaction_pairs.yaml | Target + recent roles | Labelled video and English |

## Retrieval

Keep two recent entries and up to two older entries, in chronological order. Distance zero denotes an earlier part of the same turn. The interaction query uses the nearest available self and partner entries within the two recent slots. Missing roles are omitted. Each query scores the older candidates by best window cosine after subtracting history-only per-role means. Standardize each query's scores across candidates and average with weights 2, 1 and 1 for target, self and partner. Ties prefer more recent entries. With no recent query, use the original target ranking. With two or fewer older candidates, selection is automatic. No English enters ranking.

## Text source and format

Use eval/evaluate.py with --all_units on the frozen no-memory run runs/dyadic_nomem_qwen_s1. The paired configs expect its all_units/pred.csv with id and hyp columns, covering all available historical units including non-targets. Missing IDs raise an error. For publication, replace training rows with out-of-fold predictions from models excluding the corresponding conversations. Keep validation and test predictions from the train-only model. Check split membership and prediction provenance externally. The loader cannot establish how predictions were generated.

During training each selected entry independently draws gold English with probability 0.5. Set model.memory.gold_probability to 0 for predicted-only training. Validation and test use predictions exclusively. History is precomputed, with no recursive rollout across turns. Each selected entry contributes a role and turn-distance label, frames, then English in decoder tokens. Limits are 24 tokens for the entry label, 96 for English including its label, and 16 for the current clip label. Only target English contributes to translation loss. Check the heaviest batches with train.py's --check_memory before a full run.

## Evaluation

1. Select checkpoints by minimum validation NLL per reference token. Record peak GPU memory and throughput. Compare on the same targets across seeds. Training gap diagnostics can cover different targets when batch lengths change, so use full matched evaluation for claims.
2. Run eval/evaluate.py for each checkpoint, then eval/metrics.py with --a and --b for paired differences and 95% conversation bootstrap intervals. Primary generated-text metric is corpus chrF. Report BLEU-4, ROUGE-L, optional BLEURT-20 and NLL/token. Compare each change alone, then both together. Labels also change in paired runs.
3. Run eval/retrieval_check.py on validation for content-word and rare-word Hit@2, possible counts and signer share. These are English overlap proxies. Use eval/retrieval_eval.py for matched NLL against recent-only, recency and random on targets with more than two older candidates. It controls distance labels across variants. Cached features must match the encoder and preprocessing for equivalent picks. Check the actual model's memory.jsonl bank_rank (zero is nearest selected).
4. Repeat eval/evaluate.py for a paired checkpoint with --history_input video and --history_input text separately. Default outputs go to separate directories. These interventions remove English or historical frames at the decoder while retaining role labels and visual retrieval. Compare each NLL minus full NLL. Positive values indicate benefit on that sample. These are inference interventions, not independently trained unimodal systems.
5. Report older_gap (recent-only minus full NLL), far_gap (same on older lexical repeats), and swapped-history gaps separately. A large swap penalty alone cannot demonstrate benefit over removal. Keep the test set untouched until choices are frozen.
