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
def load_gains(eval_dir):
    """units.csv -> {id: (video, nll_real, nll_nomem, words)}: summed NLL with and without memory, reference words
    (whitespace words, as metrics.py's NLL/word). Targets without both likelihoods are left out."""
    out = {}
    for r in csv.DictReader(open(os.path.join(eval_dir, "units.csv"), encoding="utf-8")):
        if r["logp"] == "" or r.get("logp_nomem", "") == "":
            continue
        out[r["id"]] = (r["video"], -float(r["logp"]), -float(r["logp_nomem"]), max(len(r["ref"].split()), 1))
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
            ment = earlier_mentions(items[rec["id"]], units)
            for (w, _, _, initial), g in word_gains(rec, a.vs):
                for grp in classify(w, initial, ment, names):
                    rows[grp][rec["video"]].append(g)
    order = ["name", "pronoun / pointing word", "content: first mention", "content: repeated"]
    order += sorted(k for k in rows if k.startswith("  repeated, first")) + sorted(k for k in rows if "distance" in k)
    order += ["other"]
    show(f"P-CXMI per word (log-prob gain, real vs {a.vs.replace('lp_', '')}), nats",
         [(k, sum(len(v) for v in rows[k].values()), boot(rows[k])) for k in order if k in rows])


# ---------------------------------------------------------------------------------------------------------- attention
def cmd_attention(a):
    rows = defaultdict(lambda: defaultdict(list))
    for d in a.eval:
        units, items = context(d, a.units, a.list)
        att = {json.loads(l)["id"]: json.loads(l)["attn"] for l in open(os.path.join(d, "attn.jsonl"))}
        for line in open(os.path.join(d, "tokens.jsonl"), encoding="utf-8"):
            rec = json.loads(line)
            A = att.get(rec["id"])
            if not A:
                continue
            ment = earlier_mentions(items[rec["id"]], units)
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
                if j >= len(bank) or total <= 0:
                    continue
                share, chance = bank[j] / total, 1.0 / len(bank)
                for grp in ("all repeated-word tokens", f"first said by {rel}", f"distance {dist_bucket(dist)}"):
                    rows[grp][rec["video"]].append(share - chance)
    show("Bank attention on the first-mention turn minus chance (1/entries); > 0 = looks back at the first mention",
         [(k, sum(len(v) for v in rows[k].values()), boot(rows[k])) for k in sorted(rows)])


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
    ap.add_argument("what", choices=["cxmi", "pcxmi", "attention", "surprise", "gains"])
    ap.add_argument("--eval", nargs="+", required=True)
    ap.add_argument("--units")
    ap.add_argument("--list")
    ap.add_argument("--vs", default="lp_nomem", choices=["lp_nomem", "lp_swapmem"], help="pcxmi: compare against")
    ap.add_argument("--measure", default="surprise", choices=["surprise", "novelty"])
    a = ap.parse_args(argv)
    return dict(cxmi=cmd_cxmi, pcxmi=cmd_pcxmi, attention=cmd_attention, surprise=cmd_surprise,
                gains=cmd_gains)[a.what](a)


if __name__ == "__main__":
    main()
