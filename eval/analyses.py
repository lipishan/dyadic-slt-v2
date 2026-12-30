"""Memory analyses (decisions 2026-12-12), from eval/evaluate.py outputs. English-side evidence only (no ASL expert).

  cxmi       how much the memory is used (fernandes2021measuring):
               CXMI = NLL(no memory) - NLL(real memory)          per reference token
               content gain = NLL(swapped memory) - NLL(real)    (> 0: the gain comes from THIS conversation's memory)
             overall and by number of earlier turns; CIs by conversation bootstrap.
  pcxmi      which words gain (fernandes2023when): per-word log-prob gain from memory, by group
               names, pronouns/pointing words, other words; content words FIRST mentioned vs REPEATED (already said in
               an earlier unit of the conversation that ended before this one), repeated split by who said it first
               (self / partner) and by turn distance  -> RQ2-A
  attention  for repeated words: share of the bank attention on the turn with the FIRST mention, vs chance
             (1 / number of bank entries), by self/partner and distance (yin2021attention)
  gains      memory gain (NLL/word without minus with memory) per system, with conversation-bootstrap CIs, and
             paired differences between systems scored on the same targets: RQ2-D (OpenASL monologue vs dyadic; dyadic
             all vs self-only vs partner-only memory, evaluate.py --memory_from) and RQ2-E (hidden streams,
             evaluate.py --hide_streams):
               python eval/analyses.py gains --eval openasl=runs/stage2b_openasl_mem_qwen_s1/eval_test \
                   dyadic=runs/dyadic_mem_qwen_s1/eval_test self=runs/dyadic_mem_qwen_s1/eval_test_mem-self \
                   partner=runs/dyadic_mem_qwen_s1/eval_test_mem-partner
  mentions   RQ2-A, main RQ2 analysis: memory gain per word by mention number (1st / 2nd / 3rd+ in the
             conversation), content words and names, and the regression gain ~ mention index + turn index + log
             frequency (conversation bootstrap); --baseline adds term recall with vs without memory:
               python eval/analyses.py mentions --eval runs/dyadic_mem_qwen_s1/eval_test \
                   --baseline runs/dyadic_nomem_qwen_s1/eval_test                 (needs evaluate.py --tokens)
  tags       RQ2-C: memory gain with vs without each of the six per-turn tags (data/make_tags.py); --sheet uses your
             visual checks for pointing, fingerspelling and reuses-partner's-sign:
               python eval/analyses.py tags --eval runs/dyadic_mem_qwen_s1/eval_test --tags data-bin/dyadasl/tags/tags.csv \
                   [--sheet data-bin/dyadasl/tags/check_sheet_test.csv]
  kinematics RQ2-B: memory gain vs signing kinematics per target (features/kinematics.py: seconds / path per word,
             signing space): Spearman correlation and gain by thirds of each measure:
               python eval/analyses.py kinematics --eval runs/dyadic_mem_qwen_s1/eval_test --kin data-bin/dyadasl/kinematics.csv
  surprise   per earlier turn: surprise (titans core) or novelty (1 - max cosine to older entries); does it drop for
             turns full of repeated mentions, and does it follow signing time per English word (articulation proxy,
             RQ2-B)?

  python eval/analyses.py cxmi --eval runs/dyadic_mem_t5_s*/eval_test
  python eval/analyses.py pcxmi --eval runs/dyadic_mem_t5_s1/eval_test        (needs evaluate.py --tokens)
  python eval/analyses.py attention --eval runs/dyadic_mem_t5_s1/eval_test    (needs --tokens --attention)
  python eval/analyses.py surprise --eval runs/dyadic_mem_t5_s1/eval_test
Several eval dirs = seeds (pooled). The units table and the list are found from RUN/config.yaml (--units/--list).
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
import yaml

PRONOUNS = set("i me my mine myself you your yours yourself he him his himself she her hers herself it its itself we "
               "us our ours ourselves they them their theirs themselves this that these those here there".split())
STOP = set("a an the and or but if then so of to in on at by for with from as is are was were be been being am do "
           "does did have has had not no yes very just also too all any some can could will would should may might "
           "must shall what which who whom whose when where why how than about into over after before up down out "
           "off again more most much many such only own same other s t don now there here".split()) | PRONOUNS
WORD = re.compile(r"[A-Za-z0-9']+")


def words(text):
    """-> list of (word, start, end, sentence_initial)"""
    out, initial = [], True
    for m in re.finditer(r"[A-Za-z0-9']+|[.!?]", text):
        if m.group() in ".!?":
            initial = True
            continue
        out.append((m.group(), m.start(), m.end(), initial))
        initial = False
    return out


def run_of(eval_dir):
    return os.path.dirname(os.path.abspath(eval_dir))


def context(eval_dir, units_path=None, list_path=None):
    """-> units {id: row}, list items {id: item} for this eval dir."""
    cfg = yaml.safe_load(open(os.path.join(run_of(eval_dir), "config.yaml")))
    split = os.path.basename(os.path.abspath(eval_dir)).replace("eval_", "").split("_")[0]   # eval_test_mem-self
    units_path = units_path or cfg["data"].get("units")
    list_path = list_path or cfg["data"].get(split)
    units = {r["id"]: r for r in csv.DictReader(open(units_path, encoding="utf-8"))}
    items = {json.loads(l)["id"]: json.loads(l) for l in open(list_path, encoding="utf-8") if l.strip()}
    return units, items


def earlier_mentions(item, units):
    """content word -> (first-mention unit id, entry index in history, rel, dist) over the target's history
    (history is nearest first; the FIRST mention = the oldest unit that has the word)."""
    found = {}
    for j, h in enumerate(item.get("history", [])):
        for u in h["units"]:
            for w, *_ in words(units.get(u, {}).get("text", "")):
                lw = w.lower()
                if lw in STOP or len(lw) < 3:
                    continue
                found[lw] = (u, j, h["rel"], int(h["dist"]))           # overwritten by older entries -> oldest wins
    return found


def dist_bucket(d):
    return "0 (same turn)" if d == 0 else "1" if d == 1 else "2-3" if d <= 3 else "4-7" if d <= 7 else "8+"


def boot(values_by_conv, n=1000, seed=0, ratio=False):
    """values_by_conv: {video: list of values} (or of (num, den) when ratio) -> (mean, lo, hi)"""
    vids = list(values_by_conv)
    if not vids:
        return float("nan"), float("nan"), float("nan")

    def stat(vs):
        allv = [x for v in vs for x in values_by_conv[v]]
        if ratio:
            num, den = sum(x[0] for x in allv), sum(x[1] for x in allv)
            return num / den if den else float("nan")
        return float(np.mean(allv)) if allv else float("nan")
    rng = np.random.default_rng(seed)
    bs = [stat([vids[i] for i in rng.integers(0, len(vids), len(vids))]) for _ in range(n)]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return stat(vids), lo, hi


def show(title, rows):
    print(f"\n{title}")
    print(f"  {'group':34s} {'n':>6s} {'mean':>8s}  95% CI")
    for name, n, (m, lo, hi) in rows:
        print(f"  {name:34s} {n:6d} {m:8.4f}  [{lo:.4f}, {hi:.4f}]")


# ---------------------------------------------------------------------------------------------------------- cxmi
def cmd_cxmi(a):
    import pandas as pd
    frames = [pd.read_csv(os.path.join(d, "units.csv")) for d in a.eval]
    frames = [f[f["id"].map(kept)] for f in frames]
    out = {}
    for name, col, what in (("CXMI (no memory - real)", "logp_nomem", "memory"),
                            ("content gain (swapped - real)", "logp_swapmem", "memory"),
                            ("video gap (swapped video - real)", "logp_swapvid", "video")):
        by, by_n = defaultdict(list), defaultdict(lambda: defaultdict(list))
        for f in frames:
            f = f.dropna(subset=["logp", col])
            for r in f.itertuples():
                x = (r.logp - getattr(r, col), r.ntok)
                by[r.video].append(x)
                b = "0" if r.n_entries == 0 else "1-3" if r.n_entries <= 3 else "4-10" if r.n_entries <= 10 else "11+"
                by_n[b][r.video].append(x)
        rows = [("all targets", sum(len(v) for v in by.values()), boot(by, ratio=True))]
        rows += [(f"  earlier turns {b}", sum(len(v) for v in by_n[b].values()), boot(by_n[b], ratio=True))
                 for b in ("0", "1-3", "4-10", "11+") if by_n[b]]
        show(f"{name}, nats per reference token", rows)
        out[name] = rows[0][2]
        wins = [x[0] > 0 for v in by.values() for x in v]
        print(f"  share of targets where the real {what} gives the reference a higher likelihood: {np.mean(wins):.3f}")
    return out


# ---------------------------------------------------------------------------------------------------------- gains
KEEP = None          # --whole_turns: ids of the segments of the main table's turns (main() sets it); None = all segments


def kept(uid):
    return KEEP is None or uid in KEEP


def load_gains(eval_dir):
    """DIR or DIR@swapmem (the memory of another conversation in place of the real one). units.csv -> {id: (video, nll_real, nll_nomem, words)}: summed NLL with and without memory, reference words
    (whitespace words, as metrics.py's NLL/word). Targets without both likelihoods are left out."""
    out = {}
    eval_dir, _, which = eval_dir.partition("@")
    col = f"logp_{which}" if which else "logp"
    for r in csv.DictReader(open(os.path.join(eval_dir, "units.csv"), encoding="utf-8")):
        if r[col] == "" or r.get("logp_nomem", "") == "" or not kept(r["id"]):
            continue
        out[r["id"]] = (r["video"], -float(r[col]), -float(r["logp_nomem"]), max(len(r["ref"].split()), 1))
    return out


def gain_stat(rows, ids):
    """memory gain in nats per reference word = (NLL without memory - NLL with memory) / words"""
    num = sum(rows[i][2] - rows[i][1] for i in ids)
    den = sum(rows[i][3] for i in ids)
    return num / den if den else float("nan")


def boot_gain(rows, other=None, n=1000, seed=0):
    """-> (value, lo, hi). One system: its memory gain. With `other` (same targets): gain(rows) - gain(other),
    paired over the shared targets; both resampled by conversation (video)."""
    ids = sorted(set(rows) & set(other)) if other is not None else sorted(rows)
    by = defaultdict(list)
    for i in ids:
        by[rows[i][0]].append(i)
    vids = sorted(by)

    def stat(vs):
        sel = [i for v in vs for i in by[v]]
        g = gain_stat(rows, sel)
        return g - gain_stat(other, sel) if other is not None else g
    rng = np.random.default_rng(seed)
    bs = [stat([vids[k] for k in rng.integers(0, len(vids), len(vids))]) for _ in range(n)] if vids else [np.nan]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return stat(vids), lo, hi, len(ids)


def cmd_gains(a):
    """RQ2-D (monologue vs dialogue; self vs partner memory) and RQ2-E (stream ablation): memory gain per system.
    --eval LABEL=DIR ...; systems scored on the same targets (e.g. dyadic all / self-only / partner-only, or normal /
    hidden hands) are also compared pairwise (B - A, paired by conversation). Different data (OpenASL vs dyadic):
    each gain with its own CI; no paired difference."""
    systems = []
    for spec in a.eval:
        label, _, d = spec.partition("=")
        if not d:
            label, d = os.path.basename(os.path.normpath(spec)), spec
        systems.append((label, load_gains(d)))
    print(f"\n{'system':28s} {'targets':>7s} {'NLL/word mem':>12s} {'no mem':>8s} {'gain':>8s}  95% CI (by conversation)")
    res = {}
    for label, rows in systems:
        ids = list(rows)
        w = sum(rows[i][3] for i in ids) or 1
        g, lo, hi, n = boot_gain(rows)
        res[label] = (g, lo, hi)
        print(f"{label:28s} {n:7d} {sum(rows[i][1] for i in ids) / w:12.4f} {sum(rows[i][2] for i in ids) / w:8.4f} "
              f"{g:8.4f}  [{lo:.4f}, {hi:.4f}]")
    pairs = []
    for i, (la, ra) in enumerate(systems):
        for lb, rb in systems[i + 1:]:
            shared = set(ra) & set(rb)
            if len(shared) >= 0.5 * min(len(ra), len(rb)) and shared:
                g, lo, hi, n = boot_gain(rb, ra)
                pairs.append((f"{lb} - {la}", n, g, lo, hi))
    if pairs:
        print(f"\npaired differences in memory gain (same targets), nats per word")
        for name, n, g, lo, hi in pairs:
            print(f"  {name:44s} {n:6d} {g:+8.4f}  [{lo:+.4f}, {hi:+.4f}]")
    return res


# ---------------------------------------------------------------------------------------------------------- pcxmi
def word_gains(rec, key):
    """per word of the reference: sum of token gains lp - lp_<key> (tokens mapped by character offsets)."""
    ws = words(rec["text"])
    gains = [0.0] * len(ws)
    hit = [False] * len(ws)
    for (s, e), lp, lq in zip(rec["offsets"], rec["lp"], rec[key]):
        if e <= s:
            continue
        for k, (_, ws_, we_, _) in enumerate(ws):
            if s < we_ and e > ws_:
                gains[k] += lp - lq
                hit[k] = True
                break
    return [(w, g) for w, g, h in zip(ws, gains, hit) if h]


def classify(word, initial, mentions, names):
    lw = word.lower()
    groups = []
    if lw in PRONOUNS:
        groups.append("pronoun / pointing word")
    if lw in names or (word[0].isupper() and not initial and lw not in STOP):
        groups.append("name")
    if lw not in STOP and len(lw) >= 3:
        if lw in mentions:
            _, j, rel, dist = mentions[lw]
            groups += ["content: repeated", f"  repeated, first said by {rel}", f"  repeated, distance {dist_bucket(dist)}"]
        else:
            groups.append("content: first mention")
    if not groups:
        groups.append("other")
    return groups


def cmd_pcxmi(a):
    rows = defaultdict(lambda: defaultdict(list))
    for d in a.eval:
        units, items = context(d, a.units, a.list)
        names = {w.lower() for u in units.values() for w in WORD.findall(u.get("signer", "")) if len(w) >= 3}
        for line in open(os.path.join(d, "tokens.jsonl"), encoding="utf-8"):
            rec = json.loads(line)
            if a.vs not in rec:
                raise SystemExit("tokens.jsonl has no memory comparisons: was the run a memory model?")
            if not kept(rec["id"]):
                continue
            ment = earlier_mentions(items[rec["id"]], units)
            for (w, _, _, initial), g in word_gains(rec, a.vs):
                for grp in classify(w, initial, ment, names):
                    rows[grp][rec["video"]].append(g)
    order = ["name", "pronoun / pointing word", "content: first mention", "content: repeated"]
    order += sorted(k for k in rows if k.startswith("  repeated, first")) + sorted(k for k in rows if "distance" in k)
    order += ["other"]
    show(f"P-CXMI per word (log-prob gain, real vs {a.vs.replace('lp_', '')}), nats",
         [(k, sum(len(v) for v in rows[k].values()), boot(rows[k])) for k in order if k in rows])


# ---------------------------------------------------------------------------------------------------------- mentions
NOT_PLURAL = set("news series species always perhaps yes lens ethics physics politics economics mathematics "
                 "athletics christmas sometimes".split())     # end in -s but are not plurals (news != new)


def lemma(w):
    """rough English lemma without a tagger: lower case, no possessive 's, simple plural endings
    (signs -> sign, stories -> story, boxes -> box). An approximation, stated in the paper. What matters for counting
    mentions is that every form of a word maps to the same key."""
    w = w.lower()
    if w.endswith("'s"):
        w = w[:-2]
    if w in NOT_PLURAL:
        return w
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("ches", "shes", "sses", "xes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def mention_kind(word, initial, names):
    """'name', 'content' (content word) or None (stop word / short word: not a mention)"""
    lw = word.lower()
    if lw in STOP or len(lw) < 3:
        return None
    if lw in names or (word[0].isupper() and not initial):
        return "name"
    return "content"


def corrected_kind(word, initial, names, lower):
    """as mention_kind, but "Deaf" and ordinary words are not names (2026-12-30): a word inside a sentence is a name if
    it has a capital and is not "Deaf"; a word that starts a sentence only if it is a signer's name that the
    conversations never write in lower case (`lower`), so not "Right" from a label such as "person on the right"."""
    kind, lw = mention_kind(word, False, set()), word.lower()
    if kind == "name" and (lw == "deaf" or (initial and (lw not in names or lw in lower))):
        return "content"
    return kind


def earlier_counts(item, units):
    """lemma -> number of EARLIER units of the conversation that contain it (all of the target's history, which
    follows the causality rule: only units that ended before the target starts)"""
    out = defaultdict(int)
    for h in item.get("history", []):
        for u in h["units"]:
            for lm in {lemma(w) for w, *_ in words(units.get(u, {}).get("text", ""))}:
                out[lm] += 1
    return out


def earlier_places(item, units):
    """lemma -> [in an earlier segment of the SAME turn?, set of earlier TURNS that contain it] (2026-12-30)"""
    out = defaultdict(lambda: [False, set()])
    for h in item.get("history", []):
        for u in h["units"]:
            for lm in {lemma(w) for w, *_ in words(units.get(u, {}).get("text", ""))}:
                if h.get("same_turn") or h["dist"] == 0:
                    out[lm][0] = True
                else:
                    out[lm][1].add(h["dist"])
    return out


def place_group(same, turns):
    """where the earlier mentions are: new / only in earlier turns (one, or two and more) / only earlier in this turn / both"""
    if same:
        return "same turn and earlier turns" if turns else "earlier in the same turn only"
    return "not mentioned before" if not turns else ("in 1 earlier turn" if turns == 1 else "in 2+ earlier turns")


PLACES = ("not mentioned before", "in 1 earlier turn", "in 2+ earlier turns", "earlier in the same turn only",
          "same turn and earlier turns")


# rows of the tables by place: "only in earlier turns" = the next two groups together (2026-12-30)
PLACE_ROWS = [("not mentioned before", PLACES[:1]), ("only in earlier turns", PLACES[1:3])] + [(p, (p,)) for p in PLACES[1:]]


def mention_bucket(m):
    return "1st mention" if m == 1 else "2nd mention" if m == 2 else "3rd+ mention"


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def cmd_mentions(a):
    """RQ2-A (main RQ2 analysis): does the memory gain grow with the mention number of a word in the conversation?
    Words = content words and names of the reference (English side, no ASL expert; option (a), user 2026-12-17).
    Per word: gain = log-prob with memory - without (tokens.jsonl, evaluate.py --tokens). Mention number = 1 + number
    of earlier units of the conversation (gold English, analysis only) containing the same lemma. Controls: turn index
    (number of earlier turns) and log word frequency in the run's training references. Regression
    gain ~ mention index (capped at 3, as the 3rd+ bucket) + turn index + log(1 + frequency), CIs by conversation
    bootstrap. With --baseline (eval dir of the no-memory model on the same targets): term recall, i.e. how often the
    word appears in the translation, with and without memory."""
    import random
    names_all, recs = set(), []
    for d in a.eval:
        cfg = yaml.safe_load(open(os.path.join(run_of(d), "config.yaml")))
        content = cfg.get("model", {}).get("memory", {}).get("content", "video")
        if content != "video":
            print(f"WARNING: {d} uses memory content '{content}'; RQ2-A should use video-only memory (a text memory "
                  f"can copy the repeated word)")
        units, items = context(d, a.units, a.list)
        freq = defaultdict(int)
        train = cfg["data"].get("train")
        if train and os.path.exists(train):
            for l in open(train, encoding="utf-8"):
                if l.strip():
                    for w, *_ in words(json.loads(l)["text"]):
                        freq[lemma(w)] += 1
        names = {w.lower() for u in units.values() for w in WORD.findall(u.get("signer", "")) if len(w) >= 3}
        lower = {w for u in units.values() for w, *_ in words(u.get("text", "")) if w == w.lower()}
        hyps = {}
        for r in csv.DictReader(open(os.path.join(d, "units.csv"), encoding="utf-8")):
            hyps[r["id"]] = {lemma(w) for w, *_ in words(r.get("hyp", ""))}
        base = {}
        if a.baseline:
            for r in csv.DictReader(open(os.path.join(a.baseline, "units.csv"), encoding="utf-8")):
                base[r["id"]] = {lemma(w) for w, *_ in words(r.get("hyp", ""))}
        for line in open(os.path.join(d, "tokens.jsonl"), encoding="utf-8"):
            rec = json.loads(line)
            if "lp_nomem" not in rec:
                raise SystemExit("tokens.jsonl has no memory comparison: score a memory model with evaluate.py --tokens")
            if not kept(rec["id"]):
                continue
            item = items[rec["id"]]
            counts, places = earlier_counts(item, units), earlier_places(item, units)
            turn = len(item.get("history", []))
            for (w, _, _, initial), g in word_gains(rec, "lp_nomem"):
                kind = mention_kind(w, initial, names)
                if kind is None:
                    continue
                lm = lemma(w)
                here, in_turns = places.get(lm, (False, ()))
                recs.append(dict(video=rec["video"], kind=kind, place=place_group(here, len(in_turns)),
                                 across=1 + len(in_turns), same=here, kind2=corrected_kind(w, initial, names, lower), m=1 + counts.get(lm, 0), turn=turn,
                                 logf=float(np.log1p(freq.get(lm, 0))), gain=g, hit=lm in hyps.get(rec["id"], set()),
                                 hit_base=(lm in base[rec["id"]]) if rec["id"] in base else None))
    if not recs:
        raise SystemExit("no content words or names found")
    for kind in ("all", "content", "name"):
        sel = [r for r in recs if kind == "all" or r["kind"] == kind]
        by = defaultdict(lambda: defaultdict(list))
        for r in sel:
            by[mention_bucket(r["m"])][r["video"]].append(r["gain"])
        show(f"memory gain per word by mention number ({kind} words), nats (log-prob with - without memory)",
             [(b, sum(len(v) for v in by[b].values()), boot(by[b])) for b in
              ("1st mention", "2nd mention", "3rd+ mention") if by[b]])
    buckets = ("1st mention", "2nd mention", "3rd+ mention")
    groups = [("all words", lambda r: True), ("content words, corrected", lambda r: r["kind2"] == "content"),
              ("names, corrected", lambda r: r["kind2"] == "name")]
    for title, keep in groups[1:]:                                 # "Deaf" and ordinary words not counted as names
        by = defaultdict(lambda: defaultdict(list))
        for r in recs:
            if keep(r):
                by[mention_bucket(r["m"])][r["video"]].append(r["gain"])
        show(f"memory gain per word by mention number ({title}), nats (log-prob with - without memory)",
             [(b, sum(len(v) for v in by[b].values()), boot(by[b])) for b in buckets if by[b]])
    for title, keep in groups:                                      # repeated ACROSS turns vs within the turn (2026-12-30)
        by = defaultdict(lambda: defaultdict(list))
        for r in recs:
            if keep(r):
                for b, group in PLACE_ROWS:
                    if r["place"] in group:
                        by[b][r["video"]].append(r["gain"])
        show(f"memory gain per word by place of the earlier mentions ({title}), nats (log-prob with - without memory)",
             [(b, sum(len(v) for v in by[b].values()), boot(by[b])) for b, _ in PLACE_ROWS if by[b]])
    # regression with conversation bootstrap
    vids = sorted({r["video"] for r in recs})
    byv = defaultdict(list)
    for r in recs:
        byv[r["video"]].append(r)

    def fit(rs):
        X = np.array([[1.0, min(r["m"], 3), r["turn"], r["logf"]] for r in rs])
        return ols(X, np.array([r["gain"] for r in rs]))
    full = fit(recs)
    rng = random.Random(0)
    bs = []
    for _ in range(a.n):
        rs = [r for v in (rng.choice(vids) for _ in vids) for r in byv[v]]
        if len(rs) > 4:
            bs.append(fit(rs))
    bs = np.array(bs)
    print(f"\nregression: gain ~ mention index (1, 2, 3+) + turn index + log(1 + training frequency); "
          f"{len(recs)} words, {len(vids)} conversations")
    for k, name in enumerate(["intercept", "mention index", "turn index", "log frequency"]):
        lo, hi = np.nanpercentile(bs[:, k], [2.5, 97.5]) if len(bs) else (float("nan"), float("nan"))
        print(f"  {name:16s} {full[k]:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    only = [r for r in recs if not r["same"]]                       # same regression, mentions counted in earlier turns
    if len(only) > 4:
        fit2 = lambda rs: ols(np.array([[1.0, min(r["across"], 3), r["turn"], r["logf"]] for r in rs]),
                              np.array([r["gain"] for r in rs]))
        ov, rng = defaultdict(list), random.Random(0)
        for r in only:
            ov[r["video"]].append(r)
        ks, b2 = sorted(ov), []
        for _ in range(a.n):
            rs = [r for v in (rng.choice(ks) for _ in ks) for r in ov[v]]
            if len(rs) > 4:
                b2.append(fit2(rs))
        lo, hi = np.nanpercentile(np.array(b2)[:, 1], [2.5, 97.5]) if b2 else (float("nan"), float("nan"))
        print(f"  the same without words already mentioned in the same turn, mentions = earlier turns + 1 ({len(only)} "
              f"words): mention index {fit2(only)[1]:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    if any(r["hit_base"] is not None for r in recs):
        print("\nterm recall (word appears in the translation), by mention number")
        for b in ("1st mention", "2nd mention", "3rd+ mention"):
            sel = [r for r in recs if mention_bucket(r["m"]) == b and r["hit_base"] is not None]
            if sel:
                print(f"  {b:14s} n {len(sel):5d}  with memory {np.mean([r['hit'] for r in sel]):.3f}  "
                      f"without {np.mean([r['hit_base'] for r in sel]):.3f}")
        for title, keep in groups:
            print(f"\nword recovery by mention number ({title}): % of reference words found in the translation")
            print(f"  {'group':34s} {'n':>6s} {'with - without':>14s}  95% CI")
            for b in buckets:
                sel = [r for r in recs if keep(r) and mention_bucket(r["m"]) == b and r["hit_base"] is not None]
                if sel:
                    by = defaultdict(list)
                    for r in sel:
                        by[r["video"]].append(100.0 * (float(r["hit"]) - float(r["hit_base"])))
                    m, lo, hi = boot(by)
                    print(f"  {b:34s} {len(sel):6d} {m:8.4f}  [{lo:.4f}, {hi:.4f}]  without "
                          f"{100 * np.mean([r['hit_base'] for r in sel]):.1f}  with {100 * np.mean([r['hit'] for r in sel]):.1f}")
        for title, keep in groups:
            print(f"\nword recovery by place of the earlier mentions ({title}): % of reference words in the translation")
            print(f"  {'group':34s} {'n':>6s} {'with - without':>14s}  95% CI")
            for b, group in PLACE_ROWS:
                sel = [r for r in recs if keep(r) and r["place"] in group and r["hit_base"] is not None]
                if sel:
                    by = defaultdict(list)
                    for r in sel:
                        by[r["video"]].append(100.0 * (float(r["hit"]) - float(r["hit_base"])))
                    m, lo, hi = boot(by)
                    print(f"  {b:34s} {len(sel):6d} {m:8.4f}  [{lo:.4f}, {hi:.4f}]  without "
                          f"{100 * np.mean([r['hit_base'] for r in sel]):.1f}  with {100 * np.mean([r['hit'] for r in sel]):.1f}")
    return dict(coef=full.tolist(), n=len(recs))


# --------------------------------------------------------------------------------------------------------- picks
def cmd_picks(a):
    """How often a test-time change (hidden streams) changes the turns that retrieval keeps: every --eval dir after the
    first is compared with the first. Only segments where retrieval has a choice (more than 2 older turns)."""
    def load(d):
        return {r["id"]: r for r in map(json.loads, open(os.path.join(d, "memory.jsonl"), encoding="utf-8")) if "picks" in r}
    ref = load(a.eval[0])
    print(f"{'compared with ' + a.eval[0]}")
    for d in a.eval[1:]:
        other = load(d)
        ids = [i for i in ref if i in other and len(ref[i]["entries"]) > 4]
        old = lambda r: {p for p in r["picks"] if p >= 2}
        same = [2 if old(ref[i]) == old(other[i]) else min(len(old(ref[i]) & old(other[i])), 1) for i in ids]
        print(f"  {os.path.basename(os.path.normpath(d)):28s} {len(ids)} segments with a choice: both retrieved turns the same "
              f"{100 * np.mean([s == 2 for s in same]):.1f}%, one {100 * np.mean([s == 1 for s in same]):.1f}%, none "
              f"{100 * np.mean([s == 0 for s in same]):.1f}%")


# ---------------------------------------------------------------------------------------------------------- tags
TAG_NAMES = ["overlaps_partner", "backchannel", "answers_partner", "fingerspelling_guess", "reuses_candidate",
             "pointing_guess"]
VISUAL_CHECK = {"fingerspelling_guess": "fingerspelling_check", "reuses_candidate": "reuses_check",
                "pointing_guess": "pointing_check"}


def cmd_tags(a):
    """RQ2-C: memory gain per word (NLL without - with memory) for units with vs without each tag
    (data/make_tags.py). With --sheet (the filled check sheet), the three visual tags use the user's yes / no answers
    on the checked test targets instead of the code's guesses. CIs by conversation bootstrap; the difference
    (with tag - without) is resampled by conversation too."""
    if not a.tags:
        raise SystemExit("--tags data-bin/dyadasl/tags/tags.csv is needed")
    tags = {r["id"]: r for r in csv.DictReader(open(a.tags, encoding="utf-8"))}
    checks = {}
    if a.sheet:
        for r in csv.DictReader(open(a.sheet, encoding="utf-8")):
            checks[r["id"]] = r
    rows = {}
    for d in a.eval:
        rows.update(load_gains(d))
    print(f"\n{'tag':24s} {'source':12s} {'with':>5s} {'gain with':>10s} {'without':>8s} {'gain without':>12s} "
          f"{'with - without':>15s}  95% CI")
    res = {}
    for t in TAG_NAMES:
        label = {}
        src = "code"
        if t in VISUAL_CHECK and checks:
            src = "your check"
            for i, c in checks.items():
                v = c.get(VISUAL_CHECK[t], "").strip().lower()
                if v in ("yes", "no"):
                    label[i] = v == "yes"
                elif t == "reuses_candidate" and v == "n/a":
                    label[i] = False                            # no candidate pair: not a reuse
        else:
            label = {i: r[t] == "1" for i, r in tags.items()}
        ids = [i for i in rows if i in label]
        yes = {i: rows[i] for i in ids if label[i]}
        no = {i: rows[i] for i in ids if not label[i]}
        if not yes or not no:
            print(f"{t:24s} {src:12s} {len(yes):5d}  (needs targets with and without the tag)")
            continue
        g_yes, *_ = boot_gain(yes)
        g_no, *_ = boot_gain(no)
        by = defaultdict(lambda: ([], []))
        for i in ids:
            by[rows[i][0]][0 if label[i] else 1].append(i)
        vids = sorted(by)
        rng = np.random.default_rng(0)

        def diff(vs):
            y = [i for v in vs for i in by[v][0]]
            n = [i for v in vs for i in by[v][1]]
            return gain_stat(rows, y) - gain_stat(rows, n) if y and n else np.nan
        bs = [diff([vids[k] for k in rng.integers(0, len(vids), len(vids))]) for _ in range(a.n)]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        res[t] = (g_yes - g_no, lo, hi)
        print(f"{t:24s} {src:12s} {len(yes):5d} {g_yes:10.4f} {len(no):8d} {g_no:12.4f} {g_yes - g_no:+15.4f}  "
              f"[{lo:+.4f}, {hi:+.4f}]")
    return res


# ---------------------------------------------------------------------------------------------------------- kinematics
KIN_MEASURES = ["sec_per_word", "path_per_word", "extent", "seconds", "path"]


def ranks(x):
    """ranks with ties sharing their average rank (as Spearman's correlation needs)"""
    x = np.asarray(x, dtype=float)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return (first + (counts - 1) / 2.0)[inv]


def cmd_kinematics(a):
    """RQ2-B: is the memory gain larger on more reduced signing? Per target: memory gain per word (NLL without - with
    memory) against its kinematics (features/kinematics.py). Per measure: Spearman correlation, and the gain in the
    lowest / middle / highest third of the measure (thirds of the scored targets, fixed before looking at gains).
    Reduced signing = low seconds per word, low path per word, small extent. CIs by conversation bootstrap.
    Targets whose wrists were found in fewer than half of the frames are left out."""
    if not a.kin:
        raise SystemExit("--kin data-bin/dyadasl/kinematics.csv is needed")
    kin = {}
    for r in csv.DictReader(open(a.kin, encoding="utf-8")):
        if float(r["valid_frac"]) >= 0.5:
            kin[r["id"]] = r
    rows = {}
    for d in a.eval:
        rows.update(load_gains(d))
    ids = [i for i in rows if i in kin]
    if len(ids) < 10:
        raise SystemExit(f"only {len(ids)} scored targets with kinematics")
    gain = {i: (rows[i][2] - rows[i][1]) / rows[i][3] for i in ids}
    by = defaultdict(list)
    for i in ids:
        by[rows[i][0]].append(i)
    vids = sorted(by)
    rng = np.random.default_rng(0)
    samples = [[i for k in rng.integers(0, len(vids), len(vids)) for i in by[vids[k]]] for _ in range(a.n)]
    print(f"\n{len(ids)} targets with kinematics, {len(vids)} conversations; gain = nats per word")
    res = {}
    for m in KIN_MEASURES:
        vals = {i: float(kin[i][m]) for i in ids if kin[i][m] not in ("", "nan")}
        use = [i for i in ids if i in vals and np.isfinite(vals[i])]
        if len(use) < 10 or np.ptp([vals[i] for i in use]) == 0:
            print(f"\n{m}: skipped (fewer than 10 targets with a value, or the same value for all)")
            continue

        def rho(sel):
            sel = [i for i in sel if i in vals and np.isfinite(vals[i])]
            if len(sel) < 3:
                return np.nan
            return float(np.corrcoef(ranks(np.array([vals[i] for i in sel])),
                                     ranks(np.array([gain[i] for i in sel])))[0, 1])
        r0 = rho(use)
        lo, hi = np.nanpercentile([rho(s_) for s_ in samples], [2.5, 97.5])
        cut = np.percentile([vals[i] for i in use], [100 / 3, 200 / 3])
        thirds = []
        for k, name in enumerate(("lowest third", "middle third", "highest third")):
            sel = [i for i in use if (k == 0 and vals[i] <= cut[0]) or (k == 1 and cut[0] < vals[i] <= cut[1])
                   or (k == 2 and vals[i] > cut[1])]
            if not sel:
                thirds.append((name, 0, float("nan"), float("nan"), float("nan")))
                continue
            in_sel = set(sel)
            g = gain_stat(rows, sel)
            bs = [gain_stat(rows, [i for i in s_ if i in in_sel]) for s_ in samples[:200]]
            bs = [x for x in bs if np.isfinite(x)]
            thirds.append((name, len(sel), g, *(np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan))))
        res[m] = (r0, lo, hi)
        print(f"\n{m}: Spearman (measure vs gain) {r0:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
        for name, n, g, l2, h2 in thirds:
            print(f"  {name:14s} n {n:4d}  gain {g:.4f}  [{l2:.4f}, {h2:.4f}]")
    return res


# ---------------------------------------------------------------------------------------------------------- attention
def frame_counts(eval_dir, path=None):
    """{unit id: number of frames} from the run's streams.csv (data.features) or --frames; {} if there is none"""
    path = path or yaml.safe_load(open(os.path.join(run_of(eval_dir), "config.yaml")))["data"].get("features")
    if not path or not os.path.exists(path):
        return {}
    return {r["id"]: int(r["frames"]) for r in csv.DictReader(open(path, encoding="utf-8")) if r.get("frames")}


def cmd_attention(a):
    """Retrieval memory (attn.jsonl has 'picks'): only the kept entries are in memory, so chance = 1 / kept entries,
    and a repeated word whose first-mention turn was NOT kept cannot look at it: those words are counted (how often
    the first-mention turn was in memory) and left out of the share.
    Two versions of chance (user, 2026-12-29): 1 / remembered turns (as before), and the turn's share of the remembered
    FRAMES (a long turn holds more frames, so it gets more attention even when attention is spread evenly); the
    second needs the frame counts of the run's streams.csv (--frames)."""
    rows = defaultdict(lambda: defaultdict(list))
    by_frames = defaultdict(lambda: defaultdict(list))
    kept_first = defaultdict(lambda: defaultdict(list))
    for d in a.eval:
        units, items = context(d, a.units, a.list)
        frames = frame_counts(d, a.frames)
        att, picks_of = {}, {}
        for l in open(os.path.join(d, "attn.jsonl")):
            r = json.loads(l)
            att[r["id"]] = r["attn"]
            if "picks" in r:
                picks_of[r["id"]] = set(r["picks"])
        for line in open(os.path.join(d, "tokens.jsonl"), encoding="utf-8"):
            rec = json.loads(line)
            A = att.get(rec["id"])
            if not A:
                continue
            picks = picks_of.get(rec["id"])
            ment = earlier_mentions(items[rec["id"]], units)
            hist = items[rec["id"]].get("history", [])
            # frames of each remembered turn; units without a stream file are not in memory (as the loader)
            nf = {k: sum(frames.get(u, 0) for u in hist[k]["units"])
                  for k in (picks if picks is not None else range(len(hist)))} if frames else {}
            ws = words(rec["text"])
            for ti, (s, e) in enumerate(rec["offsets"]):
                if e <= s or ti >= len(A):
                    continue
                w = next((w for w, ws_, we_, _ in ws if s < we_ and e > ws_), None)
                if w is None or w.lower() not in ment:
                    continue
                _, j, rel, dist = ment[w.lower()]
                bank = A[ti]["bank"]
                total = sum(bank)
                groups = ("all repeated-word tokens", f"first said by {rel}", f"distance {dist_bucket(dist)}")
                if picks is not None:
                    for grp in groups:
                        kept_first[grp][rec["video"]].append(float(j in picks))
                    if j not in picks:
                        continue
                if j >= len(bank) or total <= 0:
                    continue
                n_kept = len(picks) if picks is not None else len(bank)
                share, chance = bank[j] / total, 1.0 / max(n_kept, 1)
                for grp in groups:
                    rows[grp][rec["video"]].append(share - chance)
                    if nf.get(j):
                        by_frames[grp][rec["video"]].append(share - nf[j] / sum(nf.values()))
    if kept_first:
        show("Retrieval memory: share of repeated-word tokens whose first-mention turn was in memory (kept)",
             [(k, sum(len(v) for v in kept_first[k].values()), boot(kept_first[k])) for k in sorted(kept_first)])
    show("Bank attention on the first-mention turn minus chance (1/entries in memory); > 0 = looks back at the first "
         "mention" + (" (only tokens whose first-mention turn was kept)" if kept_first else ""),
         [(k, sum(len(v) for v in rows[k].values()), boot(rows[k])) for k in sorted(rows)])
    if by_frames:
        show("The same, with chance = the turn's share of the remembered FRAMES (corrected for turn length)",
             [(k, sum(len(v) for v in by_frames[k].values()), boot(by_frames[k])) for k in sorted(by_frames)])
    else:
        print("\nno frame counts found (streams.csv; --frames): attention not corrected for turn length")


# ---------------------------------------------------------------------------------------------------------- surprise
def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return float("nan")
    rx, ry = x.argsort().argsort(), y.argsort().argsort()
    return float(np.corrcoef(rx, ry)[0, 1])


def cmd_surprise(a):
    per_turn = defaultdict(list)
    meta = {}
    for d in a.eval:
        units, items = context(d, a.units, a.list)
        for line in open(os.path.join(d, "memory.jsonl"), encoding="utf-8"):
            rec = json.loads(line)
            for e in rec["entries"]:
                if a.measure not in e:
                    continue
                key = tuple(e["units"])
                per_turn[key].append(e[a.measure])
                if key not in meta:
                    us = [units[u] for u in key if u in units]
                    if not us:
                        continue
                    start = min(float(u["start"]) for u in us)
                    text = " ".join(u["text"] for u in us)
                    cw = [w.lower() for w, *_ in words(text) if w.lower() not in STOP and len(w) >= 3]
                    before = set()
                    for u in units.values():
                        if u["video"] == us[0]["video"] and float(u["end"]) <= start:
                            before |= {w.lower() for w, *_ in words(u["text"])}
                    secs = sum(float(u["end"]) - float(u["start"]) for u in us)
                    n_words = len(words(text))
                    meta[key] = dict(video=us[0]["video"], repeated=np.mean([w in before for w in cw]) if cw else np.nan,
                                     sec_per_word=secs / n_words if n_words else np.nan)
    if not per_turn:
        raise SystemExit(f"no '{a.measure}' values in memory.jsonl (surprise needs the titans core; try --measure novelty)")
    keys = [k for k in per_turn if k in meta and not np.isnan(meta[k]["repeated"])]
    s = np.array([np.mean(per_turn[k]) for k in keys])
    rep = np.array([meta[k]["repeated"] for k in keys])
    spw = np.array([meta[k]["sec_per_word"] for k in keys])
    print(f"{len(keys)} earlier turns with a {a.measure} value")
    print(f"Spearman({a.measure}, share of repeated content words) = {spearman(s, rep):+.3f}")
    ok = ~np.isnan(spw)
    print(f"Spearman({a.measure}, signing seconds per English word) = {spearman(s[ok], spw[ok]):+.3f}")
    med = np.median(rep)
    hi = defaultdict(list)
    lo = defaultdict(list)
    for k, x, r in zip(keys, s, rep):
        (hi if r > med else lo)[meta[k]["video"]].append(x)
    show(f"mean {a.measure} by turn type (median split on repeated share {med:.2f})",
         [("mostly repeated mentions", sum(len(v) for v in hi.values()), boot(hi)),
          ("mostly first mentions", sum(len(v) for v in lo.values()), boot(lo))])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["cxmi", "pcxmi", "attention", "surprise", "gains", "mentions", "tags",
                                     "kinematics", "picks"])
    ap.add_argument("--kin", help="kinematics: kinematics.csv from features/kinematics.py")
    ap.add_argument("--tags", help="tags: tags.csv from data/make_tags.py")
    ap.add_argument("--sheet", help="tags: the filled check sheet (your yes / no for the three visual tags)")
    ap.add_argument("--baseline", help="mentions: eval dir of the no-memory model on the same targets (term recall)")
    ap.add_argument("--n", type=int, default=1000, help="bootstrap samples")
    ap.add_argument("--whole_turns", metavar="EVAL_DIR", default=None,
                    help="cxmi, pcxmi, gains, mentions, tags, kinematics: only the segments of "
                    "the turns scored in the main table (eval_test of the main model)")
    ap.add_argument("--dataset", default="dataset/dyadasl_v1.1.csv", help="with --whole_turns: the turns of the data")
    ap.add_argument("--eval", nargs="+", required=True)
    ap.add_argument("--units")
    ap.add_argument("--frames", default=None, help="attention: streams.csv with frame counts (default: the run's)")
    ap.add_argument("--list")
    ap.add_argument("--vs", default="lp_nomem", choices=["lp_nomem", "lp_swapmem"], help="pcxmi: compare against")
    ap.add_argument("--measure", default="surprise", choices=["surprise", "novelty"])
    a = ap.parse_args(argv)
    global KEEP
    KEEP = None
    if a.whole_turns:
        if a.what in ("attention", "surprise", "picks"):
            raise SystemExit(f"--whole_turns is not used by {a.what}")
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        from eval.whole_turns import whole_turn_ids
        KEEP = whole_turn_ids(a.whole_turns, a.dataset)
    return dict(cxmi=cmd_cxmi, pcxmi=cmd_pcxmi, attention=cmd_attention, surprise=cmd_surprise,
                gains=cmd_gains, mentions=cmd_mentions, tags=cmd_tags, kinematics=cmd_kinematics, picks=cmd_picks)[a.what](a)


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
