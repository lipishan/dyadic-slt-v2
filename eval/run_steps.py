"""Run the planned checks after the ablations in order (user 2026-12-26: 1 test-time checks, 2 RQ2 analyses,
3 'why nearest 2 wins'), one step after another. Every step prints to the screen as usual and its full output is
also saved in runs/after_ablations/<step>.txt. A finished step is skipped next time (resume after a crash or a stop);
--redo STEP runs it again. A failed step is reported and the next one still runs. A summary comes at the end.

    python eval/run_steps.py --list                       # the plan: every step, what it does, done or not
    python eval/run_steps.py --group 1                    # test-time checks (tracker step 5)
    python eval/run_steps.py --group 2                    # RQ2 analyses (step 6.1-6.6, persistent tokens 6.11)
    python eval/run_steps.py --group 3                    # why nearest 2 wins (checks A, B, C: 6.8-6.10)
    python eval/run_steps.py --group 1 2 3                # all, in order
    python eval/run_steps.py --group 4                    # OpenASL test evaluation (tracker 9.3-9.6, 2026-12-28)
    python eval/run_steps.py --group 5                    # dyadic leftovers: persistent attention again, Titans surprise
    python eval/run_steps.py --group 7                    # all segment-level results on the main table's turns
    python eval/run_steps.py --only 1.self 1.partner      # some steps only

Length groups (5.7, user 2026-12-26 option B): 1-5 / 6-15 / 16-30 / 31+ reference words (--length_cuts 5 15 30).
Retrieval variants (5.5, user 2026-12-26 option A): the 4 as-built variants + the main model's own picks.
Runs used (change with --main / --nomem / ...): see --list.
"""
import argparse
import glob
import os
import subprocess
import sys
import time

PY = sys.executable
TAGS = ["answers_partner", "backchannel", "overlaps_partner", "reuses_candidate", "fingerspelling_guess",
        "pointing_guess"]


def steps(a):
    M, N, NP = a.main, a.nomem, a.no_persistent
    E, T = f"{M}/eval_test", f"{M}/eval_test_tokens"
    tags, kin, labels = a.tags, a.kin, a.labels
    ev = [PY, "eval/evaluate.py", "--run", M, "--split", "test"]
    met = [PY, "eval/metrics.py", "--bleurt"]
    sub = [PY, "eval/subset_difference.py", "--a", f"{N}/eval_test", "--b", E, "--bleurt"]
    an = [PY, "eval/analyses.py"]
    s = []

    def add(group, sid, what, cmd, done=None, env=None):
        s.append(dict(group=group, id=sid, what=what, cmd=cmd, done=done, env=env))

    # ---------------------------------------------------------------- 1: test-time checks on the main model (step 5)
    add(1, "1.tokens", "main model on test again with per-word log-probs and attention (translations reused, not "
        "redone); needed by the RQ2 analyses", ev + ["--hyps_from", E, "--tokens", "--attention", "--out", T],
        done=f"{T}/summary.json")
    add(1, "1.self", "5.1 memory = the target signer's OWN earlier turns only (at test; translated)",
        ev + ["--memory_from", "self"], done=f"{E}_mem-self/summary.json")
    add(1, "1.partner", "5.1 memory = the PARTNER's earlier turns only (at test; translated)",
        ev + ["--memory_from", "partner"], done=f"{E}_mem-partner/summary.json")
    add(1, "1.self_vs_nomem", "5.1 scores: no memory vs own-turns-only memory", met + ["--a", f"{N}/eval_test",
        "--b", f"{E}_mem-self"])
    add(1, "1.partner_vs_nomem", "5.1 scores: no memory vs partner-turns-only memory", met + ["--a", f"{N}/eval_test",
        "--b", f"{E}_mem-partner"])
    add(1, "1.gains_who", "5.1 memory gain per word: all vs own-only vs partner-only (paired differences)",
        an + ["gains", "--eval", f"all={E}", f"self={E}_mem-self", f"partner={E}_mem-partner"])
    add(1, "1.shuffle_order", "5.3 kept memory turns in a random order, each with its own markers (NLL only)",
        ev + ["--no_translate", "--shuffle_order", "order"], done=f"{E}_shuffle-order/summary.json")
    add(1, "1.shuffle_markers", "5.3 kept memory turns in a random order, markers stay with the positions "
        "(wrong distances; NLL only)", ev + ["--no_translate", "--shuffle_order", "order_markers"],
        done=f"{E}_shuffle-order-markers/summary.json")
    add(1, "1.gains_shuffle", "5.3 memory gain: true order vs the two shuffles (paired differences)",
        an + ["gains", "--eval", f"true_order={E}", f"shuffled={E}_shuffle-order",
              f"shuffled_markers={E}_shuffle-order-markers"])
    add(1, "1.cxmi", "5.4 + 5.6 video gap (swapped video) and memory gain by number of earlier turns",
        an + ["cxmi", "--eval", E])
    add(1, "1.retrieval_eval", "5.5 same targets, only the 2 older turns change: none / next 2 most recent / 2 random / "
        "2 picked with the original SHuBERT (same markers) / the model's own picks (true markers)",
        [PY, "eval/retrieval_eval.py", "--run", M, "--split", "test", "--out",
         os.path.join(a.results, "retrieval_eval_test.json")], done=os.path.join(a.results, "retrieval_eval_test.json"))
    lab = [PY, "eval/unit_labels.py", "--split", "test", "--out", labels]
    if a.length_by:
        lab += ["--by", a.length_by, "--cuts"] + [str(c) for c in a.length_cuts]
    add(1, "1.labels", "5.7-5.9 per-target labels: confirmed, history clean, length group", lab, done=labels)
    for sid, where, what in (("1.confirmed", "confirmed == 1", "5.8 confirmed test targets only"),
                             ("1.history_clean", "history_clean == 1", "5.9 targets whose history has no suspicious unit"),
                             ("1.history_doubt", "history_clean == 0", "5.9 targets with a suspicious unit in history")):
        add(1, sid, f"{what}: no memory vs memory", met + ["--a", f"{N}/eval_test", "--b", E, "--tags", labels,
                                                            "--where", where])
    add(1, "1.confirmed_diff", "5.8 is the memory gain different on confirmed vs other targets?",
        sub + ["--tags", labels, "--tag", "confirmed"])
    add(1, "1.history_diff", "5.9 is the memory gain different with a clean vs doubtful history?",
        sub + ["--tags", labels, "--tag", "history_clean"])
    if a.length_by:
        for g in range(len(a.length_cuts) + 1):
            add(1, f"1.length_{g}", f"5.7 length group {g}: no memory vs memory",
                met + ["--a", f"{N}/eval_test", "--b", E, "--tags", labels, "--where", f"len_group == {g}"])
    for t in TAGS:
        add(1, f"1.tagdiff_{t}", f"5.10 is the memory gain larger on targets tagged {t} than on the rest?",
            sub + ["--tags", tags, "--tag", t])

    # ---------------------------------------------------------------- 2: RQ2 analyses on the main model (step 6)
    add(2, "2.mentions", "6.1 RQ2-A gain by mention number (1st / 2nd / 3rd+), regression, term recall",
        an + ["mentions", "--eval", T, "--baseline", f"{N}/eval_test"])
    add(2, "2.pcxmi", "6.2 gain per word group (names, pointing words, first vs repeated, self/partner, distance)",
        an + ["pcxmi", "--eval", T])
    add(2, "2.attention", "6.3 attention to the turn of the first mention (only when that turn is in memory)",
        an + ["attention", "--eval", T])
    add(2, "2.kinematics", "6.4 RQ2-B memory gain vs signing movement", an + ["kinematics", "--eval", E, "--kin", kin])
    add(2, "2.tags", "6.5 RQ2-C memory gain with vs without each tag (NLL)", an + ["tags", "--eval", E, "--tags", tags])
    for st in ("face", "hands", "body"):
        add(2, f"2.hide_{st}", f"6.6 RQ2-E current clip's {st} stream hidden (NLL only)",
            ev + ["--no_translate", "--hide_streams", st], done=f"{E}_hide-{st}/summary.json")
    add(2, "2.gains_hide", "6.6 memory gain with each stream hidden vs all streams",
        an + ["gains", "--eval", f"all_streams={E}", f"no_face={E}_hide-face", f"no_hands={E}_hide-hands",
              f"no_body={E}_hide-body"])
    add(2, "2.persistent_weights", "6.11 (a, b) persistent tokens: how far they moved, size, closest words (CPU)",
        [PY, "eval/persistent_tokens.py", "weights", "--run", M], done=f"{M}/persistent_weights_best.json",
        env={"CUDA_VISIBLE_DEVICES": ""})
    add(2, "2.persistent_attention", "6.11 (c) attention share per layer, main model (valid)",
        [PY, "eval/persistent_tokens.py", "attention", "--run", M], done=f"{M}/persistent_attention_best_valid.json")
    add(2, "2.persistent_attention_none", "6.11 (c) the same for the run without persistent tokens",
        [PY, "eval/persistent_tokens.py", "attention", "--run", NP], done=f"{NP}/persistent_attention_best_valid.json")

    # ---------------------------------------------------------------- 3: why nearest 2 wins (6.8-6.10)
    curve_runs = sorted(set(glob.glob("runs/dyadic_retrieval_raw2_k*_from2a_frozenshubert_qwen_s1") +
                            glob.glob("runs/abl_*_qwen_s1") + [N]))
    add(3, "3.curves", "check A: training vs valid NLL per epoch for every stage-3 run (logs only)",
        [PY, "eval/train_valid_curves.py"] + curve_runs + ["--out", os.path.join(a.results, "train_valid_curves.csv")])
    for k in (2, 3, 6):
        add(3, f"3.retrieval_check_k{k}", f"check B: older-turn picks with k {k} (retrieved vs the next {k} most "
            f"recent turns), valid, no model",
            [PY, "eval/retrieval_check.py", "--split", "valid", "--k", str(k), "--out",
             os.path.join(a.results, f"retrieval_check_valid_k{k}.json")],
            done=os.path.join(a.results, f"retrieval_check_valid_k{k}.json"))
    add(3, "3.nearest_compare", "check C: nearest 2 / 5 / 8 on the same valid targets and the same needed words",
        [PY, "eval/nearest_compare.py", "--runs", M, a.nearest5, a.nearest8], done=f"{M}/nearest_compare_valid.json")

    # ---------------------------------------------------------------- 4: OpenASL test evaluation (tracker 9.3-9.6)
    OM, ON = a.openasl_main, a.openasl_nomem
    OE = f"{OM}/eval_test"
    oev = [PY, "eval/evaluate.py", "--run", OM, "--split", "test"]
    add(4, "4.eval_main", "9.3 OpenASL memory run on test: translations, NLL own / no / another video's memory, swapped "
        "video, per-word log-probs", oev + ["--tokens"], done=f"{OE}/summary.json")
    add(4, "4.eval_nomem", "9.3 OpenASL no-memory run on test: translations, NLL",
        [PY, "eval/evaluate.py", "--run", ON, "--split", "test"], done=f"{ON}/eval_test/summary.json")
    add(4, "4.metrics", "9.3 OpenASL scores: no memory vs memory (intervals over videos)",
        met + ["--a", f"{ON}/eval_test", "--b", OE])
    add(4, "4.gains", "9.3 memory gain per word: dialogue (dyadic main model) and monologue (OpenASL), each with its "
        "own interval", an + ["gains", "--eval", f"dialogue={E}", f"monologue={OE}"])
    add(4, "4.cxmi", "9.3 OpenASL video gap and memory gain by number of earlier sentences", an + ["cxmi", "--eval", OE])
    add(4, "4.older_words", "9.4 OpenASL needed words: do the picked older sentences help the words only they hold?",
        [PY, "eval/older_words.py", "--run", OM, "--split", "test"], done=f"{OM}/older_words_test.json")
    add(4, "4.mentions", "9.5 OpenASL gain by mention number (1st / 2nd / 3rd+), regression, term recall",
        an + ["mentions", "--eval", OE, "--baseline", f"{ON}/eval_test"])
    add(4, "4.shuffle_order", "9.6 OpenASL kept memory sentences in a random order, own markers (NLL only)",
        oev + ["--no_translate", "--shuffle_order", "order"], done=f"{OE}_shuffle-order/summary.json")
    add(4, "4.shuffle_markers", "9.6 OpenASL random order, markers stay with the positions (NLL only)",
        oev + ["--no_translate", "--shuffle_order", "order_markers"], done=f"{OE}_shuffle-order-markers/summary.json")
    add(4, "4.gains_shuffle", "9.6 OpenASL memory gain: true order vs the two shuffles (paired differences)",
        an + ["gains", "--eval", f"true_order={OE}", f"shuffled={OE}_shuffle-order",
              f"shuffled_markers={OE}_shuffle-order-markers"])

    # ---------------------------------------------------------------- 5: dyadic leftovers (user 2026-12-28)
    add(5, "5.persistent_attention", "6.11 (c) again after the GPU-memory fix of 2026-12-26 (the first run skipped "
        "73 of 223 valid targets), main model",
        [PY, "eval/persistent_tokens.py", "attention", "--run", M], done=f"{M}/persistent_attention_best_valid.json")
    add(5, "5.persistent_attention_none", "6.11 (c) again, the run without persistent tokens",
        [PY, "eval/persistent_tokens.py", "attention", "--run", NP], done=f"{NP}/persistent_attention_best_valid.json")
    TI = a.titans
    add(5, "5.titans_eval", "7.4 Titans summary run on test: NLL passes with the surprise per earlier turn (no "
        "translation)", [PY, "eval/evaluate.py", "--run", TI, "--split", "test", "--no_translate"],
        done=f"{TI}/eval_test/summary.json")
    add(5, "5.surprise", "7.4 Titans surprise per earlier turn: link to repeated content and seconds per word",
        an + ["surprise", "--eval", f"{TI}/eval_test"])

    # ------------------------------------ 6: hidden streams with the SAME remembered turns (user 2026-12-30, point 6)
    for st in ("face", "body", "hands"):
        add(6, f"6.hide_{st}_same", f"current segment's {st} hidden, remembered turns as picked from the full video (NLL only)",
            ev + ["--no_translate", "--hide_streams", st, "--picks_from", T],
            done=f"{E}_hide-{st}_same-turns/summary.json")
    add(6, "6.gains_hide_same", "memory gain with each stream hidden, same remembered turns", an + ["gains", "--eval",
        f"all_streams={E}", f"no_face={E}_hide-face_same-turns", f"no_body={E}_hide-body_same-turns",
        f"no_hands={E}_hide-hands_same-turns"])
    for st in ("face", "body", "hands"):
        add(6, f"6.repicked_{st}", f"{st} hidden: turns picked again vs the same turns (paired difference)", an + ["gains",
            "--eval", f"same_turns={E}_hide-{st}_same-turns", f"picked_again={E}_hide-{st}"])
    add(6, "6.picks", "how often hiding a stream changes the retrieved turns", an + ["picks", "--eval", T, f"{E}_hide-face",
        f"{E}_hide-body", f"{E}_hide-hands"])

    # ------- 7: every segment-level result of the paper on the SAME turns as the main table (user 2026-12-30 13:43)
    W = ["--whole_turns", E]
    R = lambda name: os.path.join(a.results, name)
    add(7, "7.gains_history", "memory gain by history given at test: all, another conversation, shuffled, own, partner",
        an + ["gains", "--eval", f"both_signers={E}", f"unrelated={E}@swapmem", f"shuffled={E}_shuffle-order",
              f"shuffled_markers={E}_shuffle-order-markers", f"current_signer={E}_mem-self", f"partner={E}_mem-partner"] + W)
    add(7, "7.mentions", "gain and word recovery by mention number and place, regression",
        an + ["mentions", "--eval", T, "--baseline", f"{N}/eval_test"] + W)
    add(7, "7.older_words", "words found only in older turns: gain of the retrieved turns (GPU)",
        [PY, "eval/older_words.py", "--run", M, "--split", "test", "--out", R("older_words_test_whole_turns.json")] + W,
        done=R("older_words_test_whole_turns.json"))
    add(7, "7.retrieval_eval", "retrieved vs next most recent vs random older turns (GPU)",
        [PY, "eval/retrieval_eval.py", "--run", M, "--split", "test", "--out",
         R("retrieval_eval_test_whole_turns.json")] + W, done=R("retrieval_eval_test_whole_turns.json"))
    add(7, "7.gains_hide", "memory gain with the face, body or hands hidden, same remembered turns", an + ["gains", "--eval",
        f"all_streams={E}", f"no_face={E}_hide-face_same-turns", f"no_body={E}_hide-body_same-turns",
        f"no_hands={E}_hide-hands_same-turns"] + W)
    add(7, "7.cxmi", "memory gain by number of earlier turns, wrong video", an + ["cxmi", "--eval", E] + W)
    add(7, "7.pcxmi", "memory gain per word group", an + ["pcxmi", "--eval", T] + W)
    add(7, "7.kinematics", "memory gain vs signing movement", an + ["kinematics", "--eval", E, "--kin", kin] + W)
    add(7, "7.tags", "memory gain with vs without each tag", an + ["tags", "--eval", E, "--tags", tags] + W)
    lw = R("labels_test_whole_turns.csv")
    add(7, "7.labels", "annotation labels + which segments belong to the main table's turns",
        [PY, "eval/whole_turns.py", "--eval", E, "--labels", labels, "--out", lw])
    for sid, c in (("7.confirmed", "confirmed"), ("7.history_clean", "history_clean")):
        add(7, sid, f"annotation reliability, {c}: no memory vs memory (use the NLL rows)", [PY, "eval/metrics.py", "--a",
            f"{N}/eval_test", "--b", E, "--tags", lw, "--where", f"whole_turn == 1 and {c} == 1"])
    return s


def is_done(st, results):
    ok = os.path.join(results, f"{st['id']}.ok")
    return os.path.exists(ok) and (st["done"] is None or os.path.exists(st["done"]))


def run(st, results):
    log = os.path.join(results, f"{st['id']}.txt")
    env = dict(os.environ, PYTHONUNBUFFERED="1", **(st["env"] or {}))
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        f.write("$ " + " ".join(st["cmd"]) + "\n")
        p = subprocess.Popen(st["cmd"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                             bufsize=1)
        for line in p.stdout:                       # to the screen and to the step's file
            sys.stdout.write(line)
            sys.stdout.flush()
            f.write(line)
        p.wait()
    if p.returncode == 0:
        open(os.path.join(results, f"{st['id']}.ok"), "w").write(f"{time.time() - t0:.0f} s\n")
    return p.returncode, (time.time() - t0) / 60


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", type=int, nargs="+", default=[], choices=[1, 2, 3, 4, 5, 6, 7])
    ap.add_argument("--only", nargs="+", default=[])
    ap.add_argument("--redo", nargs="+", default=[], help="run these steps again even if done")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--results", default="runs/after_ablations")
    ap.add_argument("--main", default="runs/dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen_s1")
    ap.add_argument("--nomem", default="runs/dyadic_nomem_from2a_frozenshubert_qwen_s1")
    ap.add_argument("--no_persistent", default="runs/abl_no_persistent_qwen_s1")
    ap.add_argument("--nearest5", default="runs/abl_nearest5_k2_qwen_s1")
    ap.add_argument("--nearest8", default="runs/abl_nearest8_k2_qwen_s1")
    ap.add_argument("--openasl_main", default="runs/openasl_main_qwen_s1")
    ap.add_argument("--openasl_nomem", default="runs/openasl_nomem_qwen_s1")
    ap.add_argument("--titans", default="runs/abl_summary_titans_qwen_s1")
    ap.add_argument("--tags", default="data-bin/dyadasl/tags/tags.csv")
    ap.add_argument("--kin", default="data-bin/dyadasl/kinematics.csv")
    ap.add_argument("--labels", default="data-bin/dyadasl/lists/labels_test.csv")
    ap.add_argument("--length_by", choices=["words", "seconds"], default="words")
    ap.add_argument("--length_cuts", type=float, nargs="*", default=[5, 15, 30])
    a = ap.parse_args(argv)
    if a.length_by and not a.length_cuts:
        raise SystemExit("--length_by needs --length_cuts")
    os.makedirs(a.results, exist_ok=True)
    plan = steps(a)
    if a.list:
        for st in plan:
            print(f"[{'done' if is_done(st, a.results) else '    '}] {st['id']:30s} {st['what']}")
        return
    if not a.group and not a.only:
        raise SystemExit("choose --group 1 2 3 4 5 6 7 and/or --only STEP (see --list)")
    chosen = [st for st in plan if st["group"] in a.group or st["id"] in a.only]
    unknown = set(a.only + a.redo) - {st["id"] for st in plan}
    if unknown:
        raise SystemExit(f"unknown step(s): {sorted(unknown)} (see --list)")
    missing = [p for p in (a.main, a.nomem) if not os.path.isdir(p)]
    if missing:
        raise SystemExit(f"run folder(s) not found: {missing}")
    report, t0 = [], time.time()
    for k, st in enumerate(chosen, 1):
        head = f"[{k}/{len(chosen)}] {st['id']}: {st['what']}"
        if is_done(st, a.results) and st["id"] not in a.redo:
            print(f"\n=== {head}\n    done before, skipped (--redo {st['id']} to run again)", flush=True)
            report.append((st["id"], "skipped (done)", 0.0))
            continue
        print(f"\n=== {head}\n$ {' '.join(st['cmd'])}", flush=True)
        code, mins = run(st, a.results)
        report.append((st["id"], "ok" if code == 0 else f"FAILED (exit {code})", mins))
        el = (time.time() - t0) / 60
        print(f"=== {st['id']}: {'ok' if code == 0 else 'FAILED'} in {mins:.1f} min | {k}/{len(chosen)} steps, "
              f"{el:.1f} min so far", flush=True)
    print("\nsummary")
    for sid, status, mins in report:
        print(f"  {sid:30s} {status:20s} {mins:6.1f} min")
    print(f"outputs: {a.results}/<step>.txt")
    if any(r[1].startswith("FAILED") for r in report):
        sys.exit(1)


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
