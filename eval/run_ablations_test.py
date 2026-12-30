"""Every ablation model on the TEST set (user, 2026-12-29 16:11): the paper's ablation tables report test, not valid.

    python eval/run_ablations_test.py --list          # the models, their folders, what is done
    python eval/run_ablations_test.py                 # all: the main-paper ones first, then the appendix ones
    python eval/run_ablations_test.py --only text_only recent4

For each model, one after another:
  1. eval/evaluate.py on test (GPU)          -> RUN/eval_test/
  2. eval/join_turns.py: one output per turn -> RUN/eval_test_turns/
  3. eval/metrics.py --bleurt against THREAD (CPU), the same scores as the main table
The table of all finished models is printed after every model and saved in runs/ablations_test/table.txt and table.csv.
Finished steps are skipped when it is started again; a failed model is reported and the next one still runs. No training,
and nothing is chosen from these numbers: THREAD stays the model picked on valid.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import Counter

PY = sys.executable
P = "dyadic_retrieval_raw2_"
F = "_from2a_frozenshubert"
THREAD = P + "k2" + F + "_qwen_s1"
NOMEM = "dyadic_nomem_from2a_frozenshubert_qwen_s1"
# name, group, what it is, possible run folders (the first one with a trained model is used)
MODELS = [
    ("text_only", "main", "memory: predicted translations only", ["abl_text_only_qwen_s1"]),
    ("video_text", "main", "memory: video + predicted translations",
     [P + "k2" + F + "_videotext_qwen_old_s1", P + "k2" + F + "_videotext_qwen_s1"]),
    ("recent4", "main", "four recent turns, no retrieval", ["abl_nearest4_k0_qwen_s1"]),
    ("no_persistent", "main", "without persistent memory", ["abl_no_persistent_qwen_s1"]),
    ("own_trained", "main", "trained with the signer's own history only", ["abl_self_only_qwen_s1"]),
    ("partner_trained", "main", "trained with the partner's history only", ["abl_partner_only_qwen_s1"]),
    ("persistent_only", "main", "no history + persistent tokens", ["dyadic_nomem_persistent_qwen_s1"]),
    ("same_batches", "main", "no history + persistent tokens, THREAD's batches",
     ["dyadic_nohistory_samebatches_qwen_s1"]),
    ("retrieve0", "appendix", "2 recent turns, 0 retrieved", [P + "k0" + F + "_qwen_s1"]),
    ("retrieve5", "appendix", "2 recent turns, 5 retrieved", [P + "k5" + F + "_qwen_s1"]),
    ("retrieve8", "appendix", "2 recent turns, 8 retrieved", [P + "k8" + F + "_qwen_s1"]),
    ("recent5", "appendix", "5 recent turns, 2 retrieved", ["abl_nearest5_k2_qwen_s1"]),
    ("recent8", "appendix", "8 recent turns, 2 retrieved", ["abl_nearest8_k2_qwen_s1"]),
    ("recent5_only", "appendix", "5 recent turns, no retrieval", ["abl_nearest5_k0_qwen_s1"]),
    ("fixed_intervals", "appendix", "history cut at fixed intervals", ["abl_time_pieces_qwen_s1"]),
    ("compressed", "appendix", "older turns compressed", ["dyadic_slots_raw2_from2a_frozenshubert_qwen_s1"]),
    ("summary_mamba", "appendix", "recurrent summary: Mamba", ["abl_summary_mamba_qwen_s1"]),
    ("summary_mts", "appendix", "recurrent summary: multi-timescale state", ["abl_summary_mts_qwen_s1"]),
    ("summary_gru", "appendix", "recurrent summary: GRU", ["abl_summary_gru_qwen_s1"]),
    ("summary_titans", "appendix", "recurrent summary: Titans", ["abl_summary_titans_qwen_s1"]),
    ("no_signer", "appendix", "without signer embeddings", ["abl_no_markers_qwen_s1"]),
    ("unrelated_trained", "appendix", "trained on another conversation's history", ["abl_trained_shuffled_memory_qwen_s1"]),
    ("dropout_turns", "appendix", "memory dropout: kept turns", ["abl_pick_dropout_qwen_s1"]),
    ("dropout_recent", "appendix", "memory dropout: both recent turns", [P + "k2" + F + "_rawdrop0.5_qwen_s1"]),
    ("frozen_adapter", "appendix", "frozen adapter (the ranking loss was added to this one)",
     [P + "k2" + F + "_frozenadapter_qwen_s1"]),
    ("ranking", "appendix", "frozen adapter + ranking loss", [P + "k2" + F + "_frozenadapter_rank_qwen_s1"]),
]
COLS = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "chrF", "ROUGE-L", "BLEURT", "NLL/word"]


def find(runs, folders):
    """the first folder that holds a trained model (best/ + its training log), or None"""
    for f in folders:
        d = os.path.join(runs, f)
        if os.path.isdir(os.path.join(d, "best")) and os.path.exists(os.path.join(d, "log.jsonl")):
            return d
    return None


def best_valid(run):
    v = [json.loads(l).get("valid_nll") for l in open(os.path.join(run, "log.jsonl")) if l.strip()]
    v = [x for x in v if x is not None]
    return min(v) if v else float("nan")


def call(cmd, cpu=False):
    env = dict(os.environ, PYTHONUNBUFFERED="1", **({"CUDA_VISIBLE_DEVICES": ""} if cpu else {}))
    print("$ " + " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in p.stdout:                              # to the screen and to this script's log file
        print(line, end="", flush=True)
    return p.wait()


def evaluated(run):
    """test run finished AND it holds translations (an earlier run with --no_translate has empty ones: Titans, 2026-12-30)"""
    u, s = (os.path.join(run, "eval_test", f) for f in ("units.csv", "summary.json"))
    if not (os.path.exists(u) and os.path.exists(s)):
        return False
    return any(r["hyp"].strip() for r in csv.DictReader(open(u, encoding="utf-8")))


def forget_scores(run):
    """BLEURT scores saved for older translations of this run"""
    for d in ("eval_test", "eval_test_turns"):
        f = os.path.join(run, d, "bleurt_hyp.csv")
        if os.path.exists(f):
            os.remove(f)


def lengths(run):
    """turns: words written per 100 reference words, and turns with a run-on output (a 4-word sequence 4 or more times)"""
    f = os.path.join(run, "eval_test_turns", "units.csv")
    if not os.path.exists(f):
        return None
    hyp = ref = loops = 0
    for r in csv.DictReader(open(f, encoding="utf-8")):
        w = r["hyp"].lower().split()
        grams = Counter(tuple(w[i:i + 4]) for i in range(len(w) - 3))
        hyp, ref, loops = hyp + len(w), ref + len(r["ref"].split()), loops + (max(grams.values(), default=0) >= 4)
    return 100 * hyp / max(ref, 1), loops


def process(name, run, a, reference):
    """evaluate, join, score one model against THREAD -> None, or the step that failed"""
    if not evaluated(run):
        if call([PY, "eval/evaluate.py", "--run", run, "--split", "test"]):
            return "evaluate"
        forget_scores(run)
    if call([PY, "eval/join_turns.py", os.path.join(run, "eval_test")], cpu=True):
        return "join turns"
    out = os.path.join(a.out, f"{name}.json")
    cmd = [PY, "eval/metrics.py", "--a", os.path.join(reference, "eval_test_turns"), "--b",
           os.path.join(run, "eval_test_turns"), "--json", out + ".part"] + ([] if a.no_bleurt else ["--bleurt"])
    if call(cmd, cpu=True):
        return "metrics"
    os.replace(out + ".part", out)
    return None


def table(a):
    """all scored models: score and difference from THREAD [95% interval] -> printed, table.txt, table.csv"""
    def load(n):
        p = os.path.join(a.out, f"{n}.json")
        return json.load(open(p))["metrics"] if os.path.exists(p) else None
    base = load("segment_level")
    if base is None:
        return
    folder = {n: find(a.runs, fs) for n, _, _, fs in MODELS}
    folder.update(THREAD=os.path.join(a.runs, THREAD), segment_level=os.path.join(a.runs, NOMEM))
    rows = [("THREAD", "THREAD", {m: dict(score=x["a"]) for m, x in base.items()}),
            ("segment_level", "no memory", {m: dict(x, score=x["b"]) for m, x in base.items()})]
    for n, _, what, _ in MODELS:
        r = load(n)
        if r is not None:
            rows.append((n, what, {m: dict(x, score=x["b"]) for m, x in r.items()}))
    cols = [c for c in COLS if c in base]
    f = lambda c, v, s="": format(v, s + (".3f" if c in ("BLEURT", "NLL/word") else ".2f"))
    lines = ["Test set, one output per turn. Scores:", f"{'':52s}" + "".join(f"{c:>10s}" for c in cols)]
    lines += [f"{w[:51]:52s}" + "".join(f"{f(c, r[c]['score']):>10s}" for c in cols) for _, w, r in rows]
    lines += ["", "Length of the outputs: words written per 100 reference words | turns with a run-on output (the same 4 "
              "words 4 or more times)"]
    for n, w, _ in rows:
        x = lengths(folder[n]) if folder[n] else None
        lines.append(f"{w[:51]:52s}" + (f"{x[0]:8.1f} | {x[1]:4d}" if x else "       -"))
    lines += ["", "Difference from THREAD [95% interval over conversations] (NLL/word: plus = worse than THREAD):"]
    for _, w, r in rows[1:]:
        lines.append(w)
        lines += [f"    {c:9s} {f(c, r[c]['diff'], '+')} [{f(c, r[c]['lo'], '+')}, {f(c, r[c]['hi'], '+')}]" for c in cols]
    text = "\n".join(lines)
    print("\n" + text, flush=True)
    with open(os.path.join(a.out, "table.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    with open(os.path.join(a.out, "table.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "description", "metric", "score", "diff_from_thread", "lo", "hi"])
        for n, what, r in rows:
            for c in cols:
                w.writerow([n, what, c, r[c]["score"], r[c].get("diff", ""), r[c].get("lo", ""), r[c].get("hi", "")])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", nargs="+", default=[], help="names of --list")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/ablations_test")
    ap.add_argument("--no_bleurt", action="store_true")
    a = ap.parse_args(argv)
    names = [m[0] for m in MODELS]
    if set(a.only) - set(names):
        raise SystemExit(f"unknown: {sorted(set(a.only) - set(names))} (see --list)")
    chosen = [(n, g, w, find(a.runs, fs), fs) for n, g, w, fs in MODELS if not a.only or n in a.only]
    print(f"{'name':18s} {'table':9s} {'valid NLL':>9s}  {'test':8s} folder")
    for n, g, w, run, fs in chosen:
        state = "NO MODEL" if run is None else ("done" if evaluated(run) else "to do")
        print(f"{n:18s} {g:9s} {best_valid(run) if run else float('nan'):9.3f}  {state:8s} {run or fs[0]}   ({w})")
    if a.list:
        return 0
    thread, nomem = os.path.join(a.runs, THREAD), os.path.join(a.runs, NOMEM)
    for d in (thread, nomem):
        if not evaluated(d):
            raise SystemExit(f"{d}/eval_test is missing")
    os.makedirs(a.out, exist_ok=True)
    if call([PY, "eval/join_turns.py", os.path.join(thread, "eval_test")], cpu=True):
        raise SystemExit("joining THREAD's turns failed")
    todo = [("segment_level", "-", "no memory", nomem, [])] + chosen
    report, t0 = [], time.time()
    for k, (n, _, w, run, fs) in enumerate(todo, 1):
        print(f"\n=== [{k}/{len(todo)}] {n}: {w}", flush=True)
        t = time.time()
        failed = f"no trained model in {fs}" if run is None else process(n, run, a, thread)
        report.append((n, "ok" if not failed else f"FAILED ({failed})", (time.time() - t) / 60))
        print(f"=== {n}: {report[-1][1]}, {report[-1][2]:.1f} min | {k}/{len(todo)} done, "
              f"{(time.time() - t0) / 60:.1f} min so far", flush=True)
        table(a)
    print("\nsummary")
    for n, s, mins in report:
        print(f"  {n:18s} {mins:7.1f} min  {s}")
    print(f"table: {a.out}/table.txt and table.csv")
    return 1 if any(s != "ok" for _, s, _ in report) else 0


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
