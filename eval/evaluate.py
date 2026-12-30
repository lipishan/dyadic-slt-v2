"""Evaluate a trained run: translations + everything the memory analyses need.

    python eval/evaluate.py --run runs/dyadic_mem_t5_s1 --split test
    python eval/evaluate.py --run runs/dyadic_nomem_t5_s1 --all_units      # predicted English of every unit

Writes RUN/eval_<split>/ (or --out):
  units.csv        id, video, ref, hyp, seconds, frames, n_entries, pieces, forced_cuts,
                   logp/ntok (real memory), logp_nomem (memory removed), logp_swapmem (another conversation's memory),
                   logp_swapvid (another conversation's video). logp = sum of reference token log-probs (forced decoding).
  tokens.jsonl     per target: tokens, character offsets, per-token log-probs real / nomem / swapmem   (--tokens)
  attn.jsonl       per target token: attention share on video, persistent tokens, state, each bank entry (--attention)
  memory.jsonl     per target: its memory entries (units, rel, dist) with surprise (titans core) and novelty
  bank_curve.csv   NLL/token at each bank size (--bank_curve 1 2 4 8 16 32 all)
  summary.json
Test-time checks: --memory_from self|partner (5.1), --hide_streams (RQ2-E), --shuffle_order order|order_markers (5.3,
retrieval memory: kept turns in a random order); --hyps_from DIR reuses DIR's translations (e.g. to add --tokens).
Translation: units up to --window_seconds (30) in one go; longer units are cut at pauses (eval/windows.py) into
pieces of <= 30 s, translated in order with the earlier pieces added to the same-turn memory entry, and joined.
Likelihoods (CXMI etc.) are computed on every unit, whole, with its full reference text (user, 2026-12-30: all 730 test
segments; before, units over 60 s had no NLL and texts were cut at 256 tokens). --nll_max_seconds sets a limit again.
--all_units (no-memory runs only): translates every unit in data.units (all splits, targets or not) -> pred.csv.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import model.quiet  # noqa: F401,E402  (silences two harmless warnings)
from eval.windows import cut_points, even_cuts, wrist_motion  # noqa: E402
from features.compress_memory import compress  # noqa: E402
from model.build import data_cfg, make_dataset, make_loader, make_model, uses_memory  # noqa: E402
from model.data import collate  # noqa: E402
from model.translator import PERSISTENT, STATE, VIDEO  # noqa: E402


class Progress:
    def __init__(self, total, label):
        self.total, self.label, self.n, self.t0, self.last = total, label, 0, time.time(), 0.0

    def step(self, k=1):
        self.n += k
        now = time.time()
        if now - self.last > 30 or self.n >= self.total:
            self.last = now
            el = now - self.t0
            left = el / max(self.n, 1) * (self.total - self.n)
            print(f"  {self.label}: [{self.n}/{self.total}] {el / 60:.1f} min so far, about {left / 60:.0f} min left",
                  flush=True)


def load_run(run, ckpt="best", device=None):
    cfg = yaml.safe_load(open(os.path.join(run, "config.yaml")))
    model = make_model(cfg)
    loaded, skipped = model.load(os.path.join(run, ckpt))
    if skipped:
        raise SystemExit(f"checkpoint does not fit the config: {skipped[:3]}")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return cfg, model.to(device).eval()


def read_list(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")


def byte_offsets(tok, text, ids):
    """Byte-level tokenizers (ByT5) have no offset mapping: token k (not special) is the next UTF-8 byte of the text,
    so its character span is the character that byte belongs to. Special tokens (eos, pad) get an empty span."""
    char_of_byte = [i for i, ch in enumerate(text) for _ in ch.encode("utf-8")]
    special = set(tok.all_special_ids)
    out, b = [], 0
    for t in ids:
        if t in special or b >= len(char_of_byte):
            out.append([len(text), len(text)])
        else:
            c = char_of_byte[b]
            out.append([c, c + 1])
            b += 1
    return out


SCORE_TOKENS = 4096      # scoring only: reference texts are never cut (longest test text: 661 words); training keeps its own


def score_tokens(model):
    """longest reference text (tokens) when scoring; training and translation keep the run's own settings"""
    return max(SCORE_TOKENS, model.cfg["max_target_tokens"])


def within(r, max_seconds):
    """a target is scored if there is no length limit or it is not longer than the limit"""
    return max_seconds is None or float(r["end"]) - float(r["start"]) <= max_seconds


def token_offsets(dec, text, max_len):
    if not dec.tok.is_fast:                                   # ByT5: bytes
        ids = dec.tok(text, truncation=True, max_length=max_len)["input_ids"]
        return ids, byte_offsets(dec.tok, text, ids)
    if dec.kind == "qwen":
        t = dec.tok(text + dec.tok.eos_token, add_special_tokens=False, truncation=True, max_length=max_len,
                    return_offsets_mapping=True)
    else:
        t = dec.tok(text, truncation=True, max_length=max_len, return_offsets_mapping=True)
    return t["input_ids"], [list(o) for o in t["offset_mapping"]]


def attention_shares(att_row, layout_row, n_entries, picks=None):
    """att_row (S,) for one target token, layout_row (S,) codes -> dict of attention shares. bank[j] = share on
    history entry j (nearest first). In retrieval mode the layout code of a memory position is its RANK among the kept
    entries (memory.retrieve_entries), so code j is mapped back to history entry picks[j]; entries not kept get 0."""
    a = att_row.float()
    out = dict(video=float(a[layout_row == VIDEO].sum()), persistent=float(a[layout_row == PERSISTENT].sum()),
               state=float(a[layout_row == STATE].sum()))
    if picks is None:
        out["bank"] = [float(a[layout_row == j].sum()) for j in range(n_entries)]
    else:
        bank = [0.0] * n_entries
        for j, e in enumerate(picks):
            if e < n_entries:
                bank[e] = float(a[layout_row == j].sum())
        out["bank"] = bank
    return out


def novelty(vecs):
    """entry vectors (E, d), nearest first -> 1 - max cosine to any OLDER entry (oldest gets 1)."""
    v = torch.nn.functional.normalize(vecs.float(), dim=-1)
    out = []
    for j in range(len(v)):
        older = v[j + 1:]
        out.append(1.0 if len(older) == 0 else float(1 - (older @ v[j]).max()))
    return out


@torch.no_grad()
def score_pass(model, cfg, list_items, device, label, want_tokens=False, want_attn=False, want_info=False,
               batch=None, given_picks=None, **ds_kw):
    """-> {id: dict(logp, ntok, [tok_lp], [attn], [info])} for the given dataset variant. given_picks {id: kept history
    entries}: the retrieval memory keeps these turns instead of picking them again. The reference text is scored in full."""
    cap, own_cap = score_tokens(model), model.cfg["max_target_tokens"]
    cfg = {**cfg, "model": {**cfg.get("model", {}), "max_target_tokens": cap}}          # batch sizes count the full text
    model.cfg["max_target_tokens"] = cap
    try:
        return _score_pass(model, cfg, list_items, device, label, cap, want_tokens, want_attn, want_info, batch,
                           given_picks, **ds_kw)
    finally:
        model.cfg["max_target_tokens"] = own_cap


def _score_pass(model, cfg, list_items, device, label, cap, want_tokens, want_attn, want_info, batch, given_picks,
                **ds_kw):
    ds = make_dataset(cfg, None, items=list_items, **ds_kw)
    batch = dict(batch or {})
    if want_attn:
        batch["batch_size"] = 1
    loader = make_loader(cfg, ds, shuffle=False, **batch)
    out, prog = {}, Progress(len(ds), label)
    for b in loader:
        if given_picks is not None:
            model.memory.given_picks = [given_picks[u] for u in b["ids"]]
        with autocast(device):
            r = model.score(b, attentions=want_attn)
        if given_picks is not None:
            model.memory.given_picks = None
        for k, uid in enumerate(b["ids"]):
            rec = dict(logp=float(r["logp"][k]), ntok=int(r["ntok"][k]))
            n_tok = int(r["idmask"][k].sum())
            if n_tok >= cap:
                raise SystemExit(f"{uid}: the reference text reaches {cap} tokens and would be cut; raise SCORE_TOKENS")
            if want_tokens:
                rec["tok_lp"] = r["tok_logp"][k, :n_tok].float().cpu().tolist()
                rec["ids"] = r["ids"][k, :n_tok].cpu().tolist()
            n_e = int(b["mem_mask"][k].sum())
            picks = (r.get("info") or {}).get("retrieved")
            if picks is not None:                             # retrieval: the entries (history positions) it kept
                rec["picks"] = [int(e) for e in picks[k]]
            if want_attn and r["attn"] is not None:
                rec["attn"] = [attention_shares(r["attn"][k, t], r["layout"][k], n_e, rec.get("picks"))
                               for t in range(n_tok)]
            if want_info and r["info"].get("entry_vectors") is not None and n_e:
                rec["novelty"] = novelty(r["info"]["entry_vectors"][k, :n_e])
                if "surprise" in r["info"]:
                    rec["surprise"] = r["info"]["surprise"][k, :n_e].float().cpu().tolist()
            out[uid] = rec
        prog.step(len(b["ids"]))
    return out


def body_motion(body_dir, uid, fps):
    p = os.path.join(body_dir, f"{uid}_pose.npy") if body_dir else None
    return wrist_motion(np.load(p), fps) if p and os.path.exists(p) else None


@torch.no_grad()
def translate_long(model, ds, i, device, window, body_dir, k_pieces, beams):
    """Translate one long unit in pause-cut pieces; earlier pieces join the same-turn memory entry.
    Works for both inputs: SHuBERT layers (target, (12, T, 768)) and SHuBERT's streams (stage 1: face / hands /
    body, (T, d)); with streams the wrists come straight from the body stream."""
    ex = ds[i]
    r = ds.items[i]
    streams = "target" not in ex
    T = ex["face"].shape[0] if streams else ex["target"].shape[1]
    fps = T / max(float(r["end"]) - float(r["start"]), 1e-3)
    m = wrist_motion(ex["body"].numpy(), fps) if streams else body_motion(body_dir, r["id"], fps)
    pieces = cut_points(m[:T] if len(m) >= T else np.pad(m, (0, T - len(m)), mode="edge"), fps, window) \
        if m is not None else even_cuts(T, fps, window)
    hyps, earlier = [], []                                    # earlier: pieces (features) or unit streams
    for a, z, _ in pieces:
        if streams:
            e = dict(ex, memory=[dict(x) for x in ex["memory"]],
                     **{k: ex[k][a:z] for k in ("face", "left_hand", "right_hand", "body")})
        else:
            e = dict(ex, target=ex["target"][:, a:z], memory=[dict(x) for x in ex["memory"]])
        if model.memory is not None and earlier and not getattr(ds, "no_history", False):   # earlier pieces = same-turn memory (dist 0)
            same = next((x for x in e["memory"] if x["same_turn"]), None)
            if same is None:                                  # no earlier unit of this turn: a new same-turn entry
                same = dict(rel=0, dist=0, same_turn=True, text="")
                e["memory"].insert(0, same)
            if streams:
                same["units"] = list(same.get("units", [])) + earlier
            else:
                same["pieces"] = torch.cat(([same["pieces"]] if "pieces" in same else []) + earlier, dim=1)
            if "text" in same or any("text" in x for x in e["memory"]):
                same["text"] = (same.get("text", "") + " " + " ".join(hyps)).strip()
        with autocast(device):
            hyps.append(model.translate(collate([e]), beams=beams)[0])
        if model.memory is not None:
            if streams:
                earlier.append({k: ex[k][a:z].to(torch.float16) for k in ("face", "left_hand", "right_hand", "body")})
            else:
                p, _, _ = compress(ex["target"][:, a:z].numpy(), k_pieces)
                earlier.append(torch.from_numpy(p.astype(np.float32)))
    return " ".join(h for h in hyps if h), len(pieces), sum(f for *_, f in pieces)


@torch.no_grad()
def translate_all(model, cfg, items, device, window, body_dir, k_pieces, beams, label="translate", batch=None,
                  quiet=False, **ds_kw):
    ds = make_dataset(cfg, None, items=items, **ds_kw)
    short = [i for i in range(len(ds)) if float(ds.items[i]["end"]) - float(ds.items[i]["start"]) <= window]
    short_set = set(short)
    long = [i for i in range(len(ds)) if i not in short_set]
    out, prog = {}, Progress(len(ds), label)
    if quiet:
        prog.step = lambda k=1: None
    sub = torch.utils.data.Subset(ds, short)
    sub.frames = lambda j: ds.frames(short[j])
    loader = make_loader(cfg, sub, shuffle=False, **(batch or {}))
    for b in loader:
        with autocast(device):
            hyps = model.translate(b, beams=beams)
        for uid, h in zip(b["ids"], hyps):
            out[uid] = dict(hyp=h, pieces=1, forced=0)
        prog.step(len(hyps))
    for i in long:
        h, n, f = translate_long(model, ds, i, device, window, body_dir, k_pieces, beams)
        out[ds.items[i]["id"]] = dict(hyp=h, pieces=n, forced=f)
        prog.step()
    return out


def conversation_items(cfg, split, index):
    """Every unit (target or memory only) of the conversations of `split` that has a stream file, with its causal
    history built as in data/build_lists.py (same units table, same rule) -> items in time order."""
    from data.build_lists import history_for, turns_of
    d = data_cfg(cfg, saved_run=True)
    rows = [r for r in csv.DictReader(open(d["units"], encoding="utf-8"))]
    vids = {r["video"] for r in rows if r["split"] == split}
    by = {}
    for r in rows:
        if r["video"] in vids:
            by.setdefault(r["video"], []).append(dict(r, lines=r["id"][len(r["video"]) + 2:]))  # unit_id(video, lines) = id
    items = []
    for v, us in sorted(by.items()):
        turns = turns_of(us)
        for u in sorted(us, key=lambda u: float(u["start"])):
            if u["id"] in index:
                items.append(dict(id=u["id"], video=v, signer=u["signer"], turn_id=u["turn_id"],
                                  start=float(u["start"]), end=float(u["end"]), text=u["text"],
                                  history=history_for(u, turns, us)))
    return items


@torch.no_grad()
def translate_in_order(model, cfg, items, index, device, window, body_dir, k_pieces, beams, batch=None):
    """Video-text memory at test (user, 2026-12-22 12:39): each conversation is translated in time order and every
    earlier unit's English in the memory is the model's OWN translation of it (as in real use; never gold or another
    model's). A unit is translated once all units in its memory are translated (they ended before it started, so
    this always finishes); ready units of all conversations go together in one wave. -> {id: dict(hyp, ...)}."""
    cap = data_cfg(cfg, saved_run=True)["max_history"]
    need = {r["id"]: {u for h in (r["history"][:cap] if cap else r["history"]) for u in h["units"] if u in index}
            for r in items}
    done, pending, wave = {}, list(items), 0
    prog = Progress(len(items), "translate turn by turn")
    while pending:
        ready = [r for r in pending if need[r["id"]] <= done.keys()]
        if not ready:
            raise SystemExit("turn-by-turn translation is stuck: a memory unit is never translated")
        own = {u: x["hyp"] for u, x in done.items()}
        done.update(translate_all(model, cfg, ready, device, window, body_dir, k_pieces, beams, batch=batch,
                                  quiet=True, mem_texts=own))
        ids = {r["id"] for r in ready}
        pending = [r for r in pending if r["id"] not in ids]
        wave += 1
        prog.step(len(ready))
    print(f"  turn by turn: {len(items)} units in {wave} waves", flush=True)
    return done


def all_units_items(cfg):
    d = data_cfg(cfg, saved_run=True)
    if not d.get("units"):
        raise SystemExit("data.units (the units table) is not set in this run's config")
    rows = list(csv.DictReader(open(d["units"], encoding="utf-8")))
    return [dict(id=r["id"], video=r["video"], start=float(r["start"]), end=float(r["end"]), text=r["text"],
                 history=[]) for r in rows]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--split", default="test", choices=["train", "valid", "test"])
    ap.add_argument("--list", help="another list file instead of data.<split>")
    ap.add_argument("--out")
    ap.add_argument("--all_units", action="store_true")
    ap.add_argument("--data_config", help="with --all_units: translate the units of THIS data config (e.g. "
                    "configs/data_dyadic.yaml) instead of the run's own data, e.g. 2a (OpenASL) on all dyadic units")
    ap.add_argument("--no_translate", action="store_true")
    ap.add_argument("--tokens", action="store_true", help="per-token log-probs (P-CXMI)")
    ap.add_argument("--attention", action="store_true", help="attention per memory entry (slow: batch size 1)")
    ap.add_argument("--bank_curve", nargs="*", default=None, help="bank sizes, e.g. 1 2 4 8 16 32 all")
    ap.add_argument("--window_seconds", type=float, default=30.0)
    ap.add_argument("--nll_max_seconds", type=float, default=None,
                    help="no NLL for longer units (default: no limit, every unit is scored)")
    ap.add_argument("--body_dir", default="data-bin/dyadasl/shubert/body_feats",
                    help="SHuBERT body features (wrists) for pause cuts; missing -> equal pieces")
    ap.add_argument("--k", type=int, default=16, help="pieces per earlier window piece in memory (as memory_k16)")
    ap.add_argument("--beams", type=int, default=None)
    ap.add_argument("--max_tokens", type=int, default=None,
                    help="batch budget for scoring (default: training max_tokens); translation uses it / beams")
    ap.add_argument("--batch_size", type=int, default=None, help="most clips per batch (default: training value)")
    ap.add_argument("--hide_streams", nargs="+", choices=["face", "hands", "body"], default=[],
                    help="RQ2-E: set these streams of the CURRENT clip to zero (memory untouched); output folder "
                         "gets a _hide-... suffix")
    ap.add_argument("--memory_from", choices=["all", "self", "partner"], default="all",
                    help="RQ2-D / 19b: keep only memory entries signed by the same signer (self) or by the partner; "
                         "output folder gets a _mem-... suffix")
    ap.add_argument("--shuffle_order", choices=["order", "order_markers"], default=None,
                    help="5.3 (retrieval memory only): the kept memory turns in a random order; 'order' = each keeps "
                         "its own markers, 'order_markers' = markers stay with the positions (wrong distances). Output "
                         "folder gets a _shuffle-... suffix")
    ap.add_argument("--picks_from", default=None,
                    help="retrieval memory, with --hide_streams and --no_translate: keep the turns that this earlier eval "
                         "dir (its memory.jsonl) picked from the full video, instead of picking with the hidden streams. "
                         "Output folder gets a _same-turns suffix")
    ap.add_argument("--hyps_from", default=None,
                    help="reuse the translations of this earlier eval dir (its units.csv: same targets, same model "
                         "and memory) instead of translating again, e.g. to add --tokens / --attention")
    a = ap.parse_args(argv)
    cfg, model = load_run(a.run, a.ckpt)
    if a.shuffle_order:
        if model.memory is None or model.memory.entry_mode != "retrieve":
            raise SystemExit("--shuffle_order is built for the retrieval memory (entry_mode retrieve)")
        model.memory.shuffle_order = a.shuffle_order
    given_picks = None
    if a.picks_from:
        if model.memory is None or model.memory.entry_mode != "retrieve" or not a.hide_streams or not a.no_translate:
            raise SystemExit("--picks_from needs a retrieval memory, --hide_streams and --no_translate")
        given_picks = {r["id"]: r["picks"] for r in read_list(os.path.join(a.picks_from, "memory.jsonl")) if "picks" in r}
    if a.data_config:
        if not a.all_units:
            raise SystemExit("--data_config is only for --all_units")
        from model.config import load_config
        cfg["data"] = {**cfg.get("data", {}), **load_config(a.data_config)["data"]}   # lists, units, features; budget kept
        print(f"data from {a.data_config}: units {cfg['data'].get('units')}", flush=True)
    device = model.device
    t0 = time.time()
    d0 = data_cfg(cfg, saved_run=True)
    beams = a.beams or model.cfg["beams"]
    budget = a.max_tokens or d0["max_tokens"]
    score_batch = dict(batch_size=a.batch_size, max_tokens=budget)
    # beam search keeps `beams` candidates per clip: the translation budget is divided by the beam size
    tr_batch = dict(batch_size=a.batch_size, max_tokens=max(1, budget // beams) if budget else None)
    print(f"batches: scoring max_tokens {budget}, translation max_tokens {tr_batch['max_tokens']} "
          f"(beam {beams}), batch_size {a.batch_size or d0['batch_size']}", flush=True)

    if a.all_units:
        if uses_memory(cfg):
            raise SystemExit("--all_units is for no-memory runs (predicted English without memory)")
        out = a.out or os.path.join(a.run, "all_units")
        os.makedirs(out, exist_ok=True)
        items = [r for r in all_units_items(cfg) if r["id"] in make_dataset(cfg, None, items=[]).index]
        print(f"translating all {len(items)} units", flush=True)
        tr = translate_all(model, cfg, items, device, a.window_seconds, a.body_dir, a.k, a.beams, batch=tr_batch)
        with open(os.path.join(out, "pred.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "hyp"])
            for r in items:
                w.writerow([r["id"], tr[r["id"]]["hyp"]])
        print(f"done -> {out}/pred.csv ({(time.time() - t0) / 60:.1f} min)")
        return

    d = data_cfg(cfg, saved_run=True)
    list_path = a.list or d[a.split]
    items = read_list(list_path)
    # targets without a feature file cannot be translated or scored: leave them out of units.csv and the metrics
    # (before 2026-12-16 they were written with an empty translation and counted as wrong; fix 2026-12-16)
    index = make_dataset(cfg, None, items=[]).index
    no_feat = [r["id"] for r in items if not all(p in index for p in r.get("parts", [r["id"]]))]
    if no_feat:
        items = [r for r in items if all(p in index for p in r.get("parts", [r["id"]]))]
        print(f"{len(no_feat)} targets without a feature file left out (e.g. {no_feat[:3]})", flush=True)
    suffix = (f"_hide-{'-'.join(a.hide_streams)}" if a.hide_streams else "") + \
        (f"_mem-{a.memory_from}" if a.memory_from != "all" else "") + \
        (f"_shuffle-{a.shuffle_order.replace('_', '-')}" if a.shuffle_order else "")
    if a.picks_from:
        suffix += "_same-turns"
    if a.hide_streams:                                        # read by the dataset for every pass (RQ2-E)
        if d["mode"] != "streams":
            raise SystemExit("--hide_streams needs a run that reads the stream files (data mode: streams)")
        items = [dict(r, hide_streams=list(a.hide_streams)) for r in items]
    if a.memory_from != "all":                                # filter BEFORE the max_history cap (dataset)
        if not uses_memory(cfg):
            raise SystemExit("--memory_from needs a run with memory")
        items = [dict(r, history=[h for h in r.get("history", []) if h["rel"] == a.memory_from]) for r in items]
        kept = sum(len(r["history"]) for r in items)
        print(f"memory: only {a.memory_from} entries kept ({kept} in all)", flush=True)
    out = a.out or os.path.join(a.run, f"eval_{a.split}{suffix}")
    if a.hyps_from and os.path.abspath(a.hyps_from) == os.path.abspath(out):
        raise SystemExit("--hyps_from is the output folder: give --out a new folder (e.g. RUN/eval_test_tokens)")
    if not os.path.basename(os.path.normpath(out)).startswith(f"eval_{a.split}"):
        print(f"note: eval/analyses.py finds the split from the folder name (eval_{a.split}...); {out} does not "
              f"start with it, so give it --list there", flush=True)
    os.makedirs(out, exist_ok=True)
    mem = uses_memory(cfg)
    nll_items = [r for r in items if within(r, a.nll_max_seconds)]
    print(f"{len(items)} targets (NLL on {len(nll_items)}, {len(items) - len(nll_items)} left out for length); "
          f"memory: {'yes' if mem else 'no'}", flush=True)

    sb = score_batch
    text_mem = mem and model.memory.entry_text
    tx = {}
    if text_mem:      # video-text memory: memory English = the model's own translations, turn by turn (all passes)
        if a.no_translate or a.list or a.memory_from != "all" or a.hide_streams:
            raise SystemExit("video-text memory: own translations are needed (no --no_translate); --list, "
                             "--memory_from and --hide_streams are not built for it yet")
        conv = conversation_items(cfg, a.split, index)
        listed = {r["id"]: r["history"] for r in items}       # targets: the memory of the split's list, as every other
        conv = [dict(r, history=listed.get(r["id"], r["history"])) for r in conv]      # model (2026-12-29)
        print(f"video-text memory: {len(conv)} units of the {a.split} conversations translated turn by turn; "
              f"memory English = the model's own translations", flush=True)
        own = translate_in_order(model, cfg, conv, index, device, a.window_seconds, a.body_dir, a.k, a.beams,
                                 batch=tr_batch)
        tx = dict(mem_texts={u: x["hyp"] for u, x in own.items()})
        with open(os.path.join(out, "own_memory_text.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "hyp"])
            for r in conv:
                w.writerow([r["id"], own[r["id"]]["hyp"]])
    lost = [r["id"] for r in nll_items if given_picks is not None and r.get("history") and r["id"] not in given_picks]
    if lost:
        raise SystemExit(f"{len(lost)} segments with a history have no picks in {a.picks_from}, e.g. {lost[:3]}")
    real = score_pass(model, cfg, nll_items, device, "NLL real", want_tokens=a.tokens, want_info=mem, batch=sb,
                      given_picks=given_picks and {r["id"]: given_picks.get(r["id"], []) for r in nll_items}, **tx)
    swapvid = score_pass(model, cfg, nll_items, device, "NLL swapped video", swap_video=True, batch=sb, **tx)
    nomem = swapmem = {}
    if mem:
        nomem = score_pass(model, cfg, nll_items, device, "NLL no memory", want_tokens=a.tokens, memory=False,
                           batch=sb)
        swapmem = score_pass(model, cfg, nll_items, device, "NLL swapped memory", want_tokens=a.tokens,
                             swap_memory=True, batch=sb, **tx)
    if a.hyps_from:
        if a.no_translate or text_mem:
            raise SystemExit("--hyps_from replaces the translation step: not with --no_translate or video-text memory")
        prev = {r["id"]: r for r in csv.DictReader(open(os.path.join(a.hyps_from, "units.csv"), encoding="utf-8"))}
        miss = [r["id"] for r in items if r["id"] not in prev]
        if miss:
            raise SystemExit(f"{len(miss)} targets have no translation in {a.hyps_from}, e.g. {miss[:3]}")
        tr = {u: dict(hyp=prev[u]["hyp"], pieces=int(prev[u]["pieces"] or 1), forced=int(prev[u]["forced_cuts"] or 0))
              for u in (r["id"] for r in items)}
        print(f"translations reused from {a.hyps_from}/units.csv ({len(tr)} targets)", flush=True)
    elif text_mem:
        tr = {r["id"]: own[r["id"]] for r in items}
    else:
        tr = {} if a.no_translate else translate_all(model, cfg, items, device, a.window_seconds, a.body_dir, a.k,
                                                     a.beams, batch=tr_batch)

    fields = ["id", "video", "ref", "hyp", "seconds", "n_entries", "pieces", "forced_cuts", "ntok", "logp",
              "logp_nomem", "logp_swapmem", "logp_swapvid"]
    with open(os.path.join(out, "units.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in items:
            u = r["id"]
            g = lambda dct, k="logp": dct[u][k] if u in dct else ""
            w.writerow(dict(id=u, video=r["video"], ref=r["text"], hyp=tr.get(u, {}).get("hyp", ""),
                            seconds=round(float(r["end"]) - float(r["start"]), 3), n_entries=len(r.get("history", [])),
                            pieces=tr.get(u, {}).get("pieces", ""), forced_cuts=tr.get(u, {}).get("forced", ""),
                            ntok=g(real, "ntok"), logp=g(real), logp_nomem=g(nomem), logp_swapmem=g(swapmem),
                            logp_swapvid=g(swapvid)))
    if a.tokens:
        with open(os.path.join(out, "tokens.jsonl"), "w", encoding="utf-8") as f:
            for r in nll_items:
                u = r["id"]
                ids, offs = token_offsets(model.decoder, r["text"], score_tokens(model))
                if ids != real[u]["ids"]:
                    raise SystemExit(f"token mismatch for {u}")
                rec = dict(id=u, video=r["video"], text=r["text"], tokens=model.decoder.tok.convert_ids_to_tokens(ids),
                           offsets=offs, lp=real[u]["tok_lp"])
                if mem:
                    rec.update(lp_nomem=nomem[u]["tok_lp"], lp_swapmem=swapmem[u]["tok_lp"])
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if mem:
        with open(os.path.join(out, "memory.jsonl"), "w", encoding="utf-8") as f:
            for r in nll_items:
                u = r["id"]
                ents = [dict(units=h["units"], rel=h["rel"], dist=h["dist"]) for h in r.get("history", [])]
                hist_cap = d.get("max_history")
                ents = ents[:hist_cap] if hist_cap else ents
                nov, sur = real[u].get("novelty", []), real[u].get("surprise")
                for j, e in enumerate(ents[:len(nov)]):
                    e["novelty"] = nov[j]
                    if sur is not None:
                        e["surprise"] = sur[j]
                rec = dict(id=u, video=r["video"], entries=ents)
                if "picks" in real[u]:                        # retrieval: which history entries it kept
                    rec["picks"] = real[u]["picks"]
                    for j, e in enumerate(ents):
                        e["picked"] = j in set(real[u]["picks"])
                f.write(json.dumps(rec) + "\n")
    if a.attention and mem:
        att = score_pass(model, cfg, nll_items, device, "attention", want_attn=True, batch=sb)
        with open(os.path.join(out, "attn.jsonl"), "w", encoding="utf-8") as f:
            for r in nll_items:
                rec = dict(id=r["id"], attn=att[r["id"]].get("attn", []))
                if "picks" in att[r["id"]]:                   # retrieval: bank[j] is history entry j; these were kept
                    rec["picks"] = att[r["id"]]["picks"]
                f.write(json.dumps(rec) + "\n")
    if a.bank_curve and mem and model.memory.use_bank:
        old = model.memory.bank_cap
        with open(os.path.join(out, "bank_curve.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["bank_size", "nll_per_token"])
            for k in a.bank_curve:
                model.memory.bank_cap = None if k == "all" else int(k)
                sc = score_pass(model, cfg, nll_items, device, f"bank {k}", batch=sb)
                w.writerow([k, -sum(x["logp"] for x in sc.values()) / max(sum(x["ntok"] for x in sc.values()), 1)])
        model.memory.bank_cap = old
    tot = lambda dct: -sum(x["logp"] for x in dct.values()) / max(sum(x["ntok"] for x in dct.values()), 1)
    summ = dict(run=a.run, split=a.split, targets=len(items), no_features_left_out=len(no_feat),
                memory_text="own translations, turn by turn" if text_mem else None,
                hide_streams=list(a.hide_streams), memory_from=a.memory_from, shuffle_order=a.shuffle_order,
                hyps_from=a.hyps_from, picks_from=a.picks_from,
                nll_targets=len(nll_items), nll=tot(real),
                nll_swapvid=tot(swapvid), video_gap=tot(swapvid) - tot(real))
    if mem:
        summ.update(nll_nomem=tot(nomem), nll_swapmem=tot(swapmem), cxmi=tot(nomem) - tot(real),
                    content_gain=tot(swapmem) - tot(real))
    if tr:
        summ.update(long_units=sum(1 for x in tr.values() if x["pieces"] > 1),
                    forced_cuts=sum(x["forced"] for x in tr.values()))
    summ["minutes"] = (time.time() - t0) / 60
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
