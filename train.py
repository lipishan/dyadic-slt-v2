"""Train one experiment from its config file (one file per experiment; configs/README.md lists them).

    python train.py configs/dyadic_mem_t5.yaml --seed 1

Output: runs/<config name>_s<seed>/
  config.yaml   the full config used (after inheritance)
  log.jsonl     one line per validation: epoch, step, train loss (with label smoothing) and train NLL (plain),
                valid NLL/token (plain), video gap, memory gap
Step lines show the last log_every steps: loss (what is minimised), nll (plain, comparable with valid_nll), lr;
  slot pretraining: next = NLL of the next unit's English from the slots (continue task).
  memory_log.jsonl  memory models only (2026-12-20): every log_every steps the gradient size per memory part
                (compressor / markers / persistent / other; mean over the window) and the total; at every validation
                how far each part has moved from its starting weights (||w - w0|| / ||w0||). A part with ~0 gradient
                and ~0 change gets no training signal (e.g. a compressor the decoder never reads).
  best/         checkpoint with the lowest valid NLL (model selection on valid only)
  last/         latest checkpoint + optimizer state (for --resume)

At every validation (valid targets up to data.valid_max_seconds):
  valid_nll   reference NLL per token (selection criterion)
  video_gap   NLL with another conversation's video minus own (gate: real video must beat shuffled video)
  memory_gap  NLL with another conversation's memory minus own (memory models only; > 0 = memory content is used)
  slot pretraining (step 2): valid_nll = the clip's English from its 8 slots alone (rebuild); frames_nll = the same
  English from the clip's frames (2a, fixed: the best possible); empty_nll = with no input (the worst); next_nll /
  next_empty_nll = the next unit's English from the slots / with no input (continue task)
  (both gaps: the same fixed set of valid targets, train.gap_batches batches (null = all of valid), scored each way)
  hybrid (ECHO) memory only, on the gap-set targets that have OLDER (compressed) turns (data/older_memory.py):
  older_gap       NLL with only the raw recent turns minus full memory (> 0 = the older turns help)
  older_swap_gap  NLL with another conversation's older turns minus full memory (> 0 = their content helps)
  far_gap, far_swap_gap  the same on the targeted subset: targets repeating a content word found only in older turns
Learning rates (train.*): lr (new modules), lr_decoder (pretrained decoder or its LoRA), lr_shubert (SHuBERT).
Recipe (train.*): label_smoothing (loss only; valid NLL is the plain likelihood), schedule cosine (warmup_steps then
cosine to 0 at the end) or sqrt, total_steps (a step budget; sets the number of epochs) or epochs.
"""
import model.quiet  # noqa: F401  (first: silences two harmless warnings)
import argparse
import csv
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import yaml

from model.build import data_cfg, make_dataset, make_loader, make_model, uses_memory
from model.config import load_config

TRAIN_DEFAULTS = dict(epochs=30, total_steps=None, schedule="cosine", label_smoothing=0.0,
                      lr=5e-4, lr_decoder=1e-4, lr_shubert=5e-5, weight_decay=0.01, warmup_steps=500,
                      grad_accum=1, max_grad_norm=1.0, bf16=True, init_from=None, eval_every=1, patience=5,
                      gap_batches=20, shuffled_memory_training=False, log_every=50, runs_dir="runs")


def lr_factor(step, warmup, total, schedule):
    """Linear warmup to 1, then cosine to 0 at `total` (the SHuBERT paper's schedule), or 1/sqrt-style decay."""
    w = min(1.0, (step + 1) / max(warmup, 1))
    if not total:
        return w
    prog = min(1.0, max(0.0, (step - warmup) / max(total - warmup, 1)))
    if schedule == "cosine":
        return w * 0.5 * (1 + math.cos(math.pi * prog))
    return w * max(0.0, 1 - step / total) ** 0.5


def param_groups(model, t):
    """Three learning rates (SHuBERT / pretrained decoder / new parts). Weight decay only on weight matrices: biases,
    normalisation weights, the layer-mix weights and other 1-D parameters get none (as Hugging Face's trainer)."""
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        part = "shubert" if n.startswith("video.streams.") else "decoder" if n.startswith("decoder.model.") else "new"
        decay = p.ndim >= 2
        groups.setdefault((part, decay), []).append(p)
    lrs = {"shubert": t["lr_shubert"], "decoder": t["lr_decoder"], "new": t["lr"]}
    return [dict(params=ps, lr=lrs[part], weight_decay=t["weight_decay"] if decay else 0.0,
                 name=f"{part}{'' if decay else '_nodecay'}") for (part, decay), ps in sorted(groups.items())]


def autocast(t, device):
    on = t["bf16"] and device.type == "cuda"
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=on)


@torch.no_grad()
def mean_nll(model, loader, t, device, max_batches=None):
    model.eval()
    lp = n = 0.0
    for k, b in enumerate(loader):
        if max_batches and k >= max_batches:
            break
        with autocast(t, device):
            r = model.score(b)
        lp += float(r["logp"].sum())
        n += float(r["ntok"].sum())
    return -lp / max(n, 1)


@torch.no_grad()
def mean_recon(model, loader, t, device):
    """Reconstruction NLL per token on a valid loader (model.recon_weight > 0): can an earlier sentence's memory
    tokens alone give back its English? Lower = the memory carries more of the words. None if nothing to score."""
    model.eval()
    s = n = 0.0
    for b in loader:
        with autocast(t, device):
            x = model.recon_nll(b, model.score(b)["info"])
        if x is not None:
            s, n = s + float(x), n + 1
    return s / n if n else None


def gap_loaders(cfg, valid_ds, valid_loader, n_batches, max_seconds, seed=0):
    """The gap checks score ONE fixed set of valid targets (the first n_batches valid batches; None or 0 = all of
    valid) three ways: own video and memory, another conversation's video, another conversation's memory. Same targets
    -> same reference tokens, so the NLL difference is only the effect of the swap. Hybrid memory: also the
    older-memory sets of data/older_memory.py on the same targets."""
    batches = list(valid_loader.batch_sampler)
    idx = [i for b in (batches[:n_batches] if n_batches else batches) for i in b]
    sub = [valid_ds.items[i] for i in idx]
    mk = lambda items=sub, **kw: make_loader(cfg, make_dataset(cfg, None, max_seconds=max_seconds, items=items, **kw),
                                             shuffle=False)
    out = dict(gap_own=mk(), gap_swap_video=mk(swap_video=True))
    if uses_memory(cfg):
        out["gap_swap_memory"] = mk(swap_memory=True)
    mem = (cfg.get("model") or {}).get("memory") or {}
    if uses_memory(cfg) and mem.get("entry_mode") in ("hybrid", "retrieve", "slots"):
        from data.older_memory import older_sets
        units = data_cfg(cfg, saved_run=True).get("units")
        texts = ({r["id"]: r["text"] for r in csv.DictReader(open(units, encoding="utf-8"))}
                 if units and os.path.exists(units) else None)
        raw = mem.get("raw_turns", 2)
        cap = data_cfg(cfg, saved_run=True)["max_history"]
        capped = [dict(it, history=it["history"][:cap]) if cap else it for it in sub]   # what the model really sees
        sets = older_sets(capped, raw, texts, seed=seed)
        print(f"older-memory gap sets (raw turns {raw}): {len(sets.get('older_own', []))} of {len(sub)} gap targets "
              f"have older turns; targeted subset {len(sets.get('far_own', []))}"
              + ("" if texts is not None else f" (no units file {units}: subset skipped)"), flush=True)
        for name, items in sets.items():
            out[f"gap_{name}"] = mk(items)
    return out


def gap_report(model, cfg, loaders, t, device):
    """All gap checks on the fixed gap set -> dict (gap_set_nll, video_gap, memory_gap, older/far gaps, memory_recon)."""
    from data.older_memory import gaps
    own = mean_nll(model, loaders["gap_own"], t, device)
    out = dict(gap_set_nll=own, video_gap=mean_nll(model, loaders["gap_swap_video"], t, device) - own)
    if "gap_swap_memory" in loaders:
        out["memory_gap"] = mean_nll(model, loaders["gap_swap_memory"], t, device) - own
    older = {k[4:]: mean_nll(model, v, t, device) for k, v in loaders.items()
             if k.startswith(("gap_older_", "gap_far_"))}
    out.update(gaps(older))
    if cfg["model"].get("recon_weight"):
        r = mean_recon(model, loaders["gap_own"], t, device)
        if r is not None:
            out["memory_recon"] = r
    return out


@torch.no_grad()
def slot_report(model, loader, t, device):
    """Slot pretraining (step 2): NLL per token on valid for each kind of model.slot_eval (rebuild / frames / empty /
    next / next_empty). rebuild between empty (no input) and frames (2a from the frames) shows how much of the clip
    the 8 slots keep; next below next_empty shows that the slots help predict the next unit."""
    model.eval()
    tot = {}
    for b in loader:
        with autocast(t, device):
            r = model.slot_eval(b)
        for k, (lp, n) in r.items():
            a = tot.setdefault(k, [0.0, 0.0])
            a[0], a[1] = a[0] + lp, a[1] + n
    names = dict(frames="frames_nll", empty="empty_nll", next="next_nll", next_empty="next_empty_nll")
    return {names[k]: -lp / max(n, 1) for k, (lp, n) in tot.items() if k in names}


def validate(model, cfg, loaders, t, device):
    out = dict(valid_nll=mean_nll(model, loaders["valid"], t, device))
    if getattr(model, "slot_enc", None) is not None:          # valid_nll = rebuild NLL (the clip's English from slots)
        out.update(slot_report(model, loaders["valid"], t, device))
    out.update({k: v for k, v in gap_report(model, cfg, loaders, t, device).items() if k != "gap_set_nll"})
    return out


def heaviest_batches(ds, loader):
    """The batches with the largest padded cost (clips x largest cost) and the single longest clip: the ones most
    likely to run out of memory. -> list of (description, [indices])"""
    s = loader.batch_sampler
    by_cost = sorted(s.batches, key=lambda b: len(b) * max(s.lengths[i] for i in b), reverse=True)
    longest = max(range(len(s.lengths)), key=lambda i: s.lengths[i])
    out = [("largest padded batch", by_cost[0]), ("longest clip", next(b for b in s.batches if longest in b))]
    if s.mem_budget:
        out.append(("most memory frames", max(s.batches, key=lambda b: sum(s.mem[i] for i in b))))
    # (2026-12-25) the batch whose targets have the most earlier video IN TOTAL (all earlier turns, not only the kept
    # ones): retrieval reads every earlier turn through SHuBERT, and a summary core (memory.state) also sends every
    # earlier turn through the layer mix + adapter with gradient. The batch budget counts only the kept turns, so this
    # batch can be heavier than the three above without being among them.
    if getattr(ds, "memory", False) and hasattr(ds, "mem_frames"):
        tot = [ds.mem_frames(i) for i in range(len(ds))]
        if any(tot):
            out.append(("most earlier frames, all turns", max(s.batches, key=lambda b: sum(tot[i] for i in b))))
    return out


def memory_part(name):
    """parameter name -> memory part for memory_log.jsonl, or None (not a memory parameter). The layer mix, adapter and
    SHuBERT are shared with the current clip and named video.*, so they are not counted here."""
    if not name.startswith("memory."):
        return None
    if name.startswith("memory.compressor."):
        return "compressor"
    if name.startswith(("memory.merge_rel.", "memory.merge_dist.", "memory.rel.", "memory.dist.")):
        return "markers"
    if name.startswith("memory.persistent"):
        return "persistent"
    return "other"


class MemoryLog:
    """Gradient size and weight change of the memory parts (memory_log.jsonl)."""

    def __init__(self, model, out):
        self.params = [(n, memory_part(n), p) for n, p in model.named_parameters() if p.requires_grad and memory_part(n)]
        self.path = os.path.join(out, "memory_log.jsonl")
        init = os.path.join(out, "memory_init.pt")          # starting weights, kept for --resume
        if os.path.exists(init):
            self.w0 = torch.load(init, map_location="cpu", weights_only=False)
        else:
            self.w0 = {n: p.detach().float().cpu().clone() for n, _, p in self.params}
            if self.params:
                torch.save(self.w0, init)
        self.reset()

    def reset(self):
        self.g, self.total, self.n = {}, 0.0, 0

    def measure(self):
        """after backward, BEFORE clipping (clipping would scale every part by the same factor)"""
        sq = {}
        for _, part, p in self.params:
            if p.grad is not None:
                sq[part] = sq.get(part, 0.0) + float(p.grad.detach().float().pow(2).sum())
        for part, v in sq.items():
            self.g[part] = self.g.get(part, 0.0) + v ** 0.5

    def add_total(self, total_norm):
        """the total gradient size that clip_grad_norm_ returns (measured before it clips); one call per step"""
        self.total += float(total_norm)
        self.n += 1

    def write(self, rec):
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def flush_grads(self, step):
        if self.params and self.n:
            self.write(dict(step=step, grad={k: v / self.n for k, v in sorted(self.g.items())}, grad_total=self.total / self.n))
        self.reset()

    def weight_change(self):
        d, base = {}, {}
        for n, part, p in self.params:
            w0 = self.w0[n]
            d[part] = d.get(part, 0.0) + float((p.detach().float().cpu() - w0).pow(2).sum())
            base[part] = base.get(part, 0.0) + float(w0.pow(2).sum())
        return {k: (d[k] ** 0.5) / max(base[k] ** 0.5, 1e-12) for k in sorted(d)}


def check_memory(model, opt, t, device, ds, loader):
    """One full training step (forward, backward, optimizer step) on each of the heaviest batches; prints the peak
    GPU memory. The run is not saved; the weights it changes are thrown away."""
    from model.data import collate
    total = torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else None
    s = loader.batch_sampler
    rule = ("memory + frames + target tokens + fixed tokens" if getattr(s, "one_sequence", False)
            else "larger of frames + memory and target tokens")          # only the rule of the decoder in use
    print(f"budget: max_tokens {s.budget}, batch_size {s.bs}; longest clip cost {max(s.lengths)} ({rule})", flush=True)
    model.train()
    ok = True
    for name, idx in heaviest_batches(ds, loader):
        b = collate([ds[i] for i in idx])
        cost = len(idx) * max(s.lengths[i] for i in idx)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        try:
            with autocast(t, device):
                o = model(b, label_smoothing=t["label_smoothing"])
            o["loss"].backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            if total:
                peak = torch.cuda.max_memory_allocated(device)
                frac = peak / total
                ok &= frac < 0.85
                print(f"{name}: {len(idx)} clips, padded cost {cost}: peak {peak / 2**30:.1f} of "
                      f"{total / 2**30:.1f} GB ({frac:.0%}) -> {'OK' if frac < 0.85 else 'TOO CLOSE (> 85%)'}",
                      flush=True)
            else:
                print(f"{name}: {len(idx)} clips, padded cost {cost}: ran (no GPU, no memory numbers)", flush=True)
        except torch.OutOfMemoryError:
            ok = False
            opt.zero_grad(set_to_none=True)
            print(f"{name}: {len(idx)} clips, padded cost {cost}: OUT OF MEMORY", flush=True)
    print("memory check: " + ("all fit" if ok else "lower max_tokens (or enable gradient checkpointing)"), flush=True)
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--resume", action="store_true", help="continue from runs/<name>_s<seed>/last")
    ap.add_argument("--init_seed", type=int, default=None,
                    help="seed of the run to start from ({seed} in train.init_from); default = --seed. Seeds 2-3 of a "
                         "stage-3 run all start from seed 1's 2a checkpoint: --seed 2 --init_seed 1 (2026-12-29)")
    ap.add_argument("--patience", type=int, default=None,
                    help="stop after this many validations without improvement; overrides train.patience of the "
                         "config and is saved in the run's config.yaml (seed 3 of the main model: 3, user 2026-12-29)")
    ap.add_argument("--max_steps", type=int, default=None, help="stop after this many steps (smoke tests only)")
    ap.add_argument("--gap_every", type=int, default=None,
                    help="every N steps: video_gap on the fixed gap set (log.jsonl 'gap' lines). Short test runs: with "
                         "--max_steps, the final full validation is then skipped (only the gap is the criterion)")
    ap.add_argument("--check_memory", action="store_true",
                    help="run one training step on the heaviest batches, print peak GPU memory, and stop")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    t = {**TRAIN_DEFAULTS, **cfg.get("train", {})}
    if a.patience is not None:
        t["patience"] = a.patience
        cfg.setdefault("train", {})["patience"] = a.patience     # saved in config.yaml below
    d = data_cfg(cfg)
    out = os.path.join(t["runs_dir"], f"{cfg['name']}_s{a.seed}")
    if os.path.exists(os.path.join(out, "log.jsonl")) and not (a.resume or a.check_memory):
        raise SystemExit(f"{out} already holds a run (log.jsonl): rename that folder first, or continue it with "
                         f"--resume. Nothing was changed.")
    if d.get("time_pieces") == "median":                 # ablation 4.4: piece length = median turn length in training
        from model.data import median_turn_frames
        d["time_pieces"] = median_turn_frames(d["train"], d["features"])
        cfg.setdefault("data", {})["time_pieces"] = d["time_pieces"]   # saved as a number: evaluation uses the same
        print(f"time pieces: {d['time_pieces']} frames each (median turn length in training)", flush=True)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(dict(cfg, seed=a.seed, **({"init_seed": a.init_seed} if a.init_seed is not None else {})), f,
                       sort_keys=False)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = make_dataset(cfg, d["train"], max_seconds=d["max_seconds"],
                            swap_memory=t["shuffled_memory_training"], seed=a.seed, train=True)
    valid_ds = make_dataset(cfg, d["valid"], max_seconds=d["valid_max_seconds"])
    print(f"train: {len(train_ds)} targets (skipped {train_ds.skipped}); valid: {len(valid_ds)} (skipped {valid_ds.skipped})",
          flush=True)
    loaders = dict(train=make_loader(cfg, train_ds, shuffle=True, seed=a.seed),
                   valid=make_loader(cfg, valid_ds, shuffle=False))
    loaders.update(gap_loaders(cfg, valid_ds, loaders["valid"], t["gap_batches"], d["valid_max_seconds"], seed=a.seed))

    model = make_model(cfg)
    if t["init_from"]:
        t["init_from"] = t["init_from"].format(seed=a.seed if a.init_seed is None else a.init_seed)
        if not os.path.exists(t["init_from"]):
            raise SystemExit(f"init_from {t['init_from']} not found: train that stage first")
        loaded, skipped = model.load(t["init_from"])
        print(f"init from {t['init_from']}: {len(loaded)} tensors loaded, {len(skipped)} skipped (shape/name)", flush=True)
    model.to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model: {cfg['model'].get('decoder', 't5')}, memory {cfg['model'].get('memory')}, "
          f"{n_train / 1e6:.1f} M trained parameters, device {device}", flush=True)
    opt = torch.optim.AdamW(param_groups(model, t), weight_decay=t["weight_decay"])
    if a.check_memory:                  # after the optimizer: its state (2 numbers per trained weight) counts too
        return 0 if check_memory(model, opt, t, device, train_ds, loaders["train"]) else 1
    steps_per_epoch = math.ceil(len(loaders["train"]) / t["grad_accum"])
    if t["total_steps"]:                                   # a step budget (paper: 250K stage 1, 50K stage 2)
        t["epochs"] = math.ceil(t["total_steps"] / steps_per_epoch)
    total = t["total_steps"] or steps_per_epoch * t["epochs"]
    print(f"{steps_per_epoch} steps per epoch, {total} steps in all ({t['epochs']} epochs), schedule {t['schedule']}, "
          f"label smoothing {t['label_smoothing']}", flush=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, t["warmup_steps"], total, t["schedule"]))
    state = dict(epoch=0, step=0, best=float("inf"), bad=0)
    if a.resume and os.path.exists(os.path.join(out, "last", "train_state.pt")):
        model.load(os.path.join(out, "last"))
        ts = torch.load(os.path.join(out, "last", "train_state.pt"), weights_only=False)
        opt.load_state_dict(ts["opt"])
        sched.load_state_dict(ts["sched"])
        state = ts["state"]
        print(f"resumed at epoch {state['epoch']}, step {state['step']}", flush=True)
    elif state["epoch"] == 0:
        v = validate(model, cfg, loaders, t, device)
        print("before training: " + ", ".join(f"{k} {x:.3f}" for k, x in v.items()), flush=True)

    mlog = MemoryLog(model, out) if getattr(model, "memory", None) is not None else None
    t0 = time.time()
    done_steps = 0
    for epoch in range(state["epoch"], t["epochs"]):
        model.train()
        loaders["train"].batch_sampler.set_epoch(epoch)
        run_loss, run_nll, run_hf, run_n = 0.0, 0.0, 0.0, 0      # epoch averages (log.jsonl)
        win_loss, win_nll, win_hf, win_n = 0.0, 0.0, 0.0, 0      # last log_every steps (step lines)
        run_rec, win_rec, n_rec, wn_rec = 0.0, 0.0, 0, 0         # reconstruction NLL (model.recon_weight > 0)
        run_rk, win_rk, n_rk, wn_rk = 0.0, 0.0, 0, 0             # ranking loss (model.rank_weight > 0)
        run_nx, win_nx, n_nx, wn_nx = 0.0, 0.0, 0, 0             # slot pretraining, continue task (next unit's NLL)
        has_hf = False
        for k, b in enumerate(loaders["train"]):
            with autocast(t, device):
                o = model(b, label_smoothing=t["label_smoothing"])
            (o["loss"] / t["grad_accum"]).backward()
            run_loss += float(o["loss"])
            run_nll += float(o["nll"])
            run_n += 1
            win_loss += float(o["loss"])
            win_nll += float(o["nll"])
            win_n += 1
            if o.get("recon_nll") is not None:
                run_rec, win_rec = run_rec + float(o["recon_nll"]), win_rec + float(o["recon_nll"])
                n_rec, wn_rec = n_rec + 1, wn_rec + 1
            if o.get("next_nll") is not None:
                run_nx, win_nx = run_nx + float(o["next_nll"]), win_nx + float(o["next_nll"])
                n_nx, wn_nx = n_nx + 1, wn_nx + 1
            if o.get("rank_loss") is not None:
                run_rk, win_rk = run_rk + float(o["rank_loss"]), win_rk + float(o["rank_loss"])
                n_rk, wn_rk = n_rk + 1, wn_rk + 1
            if o.get("hf_nll") is not None:                     # Hugging Face's own loss (T5 / ByT5)
                has_hf = True
                run_hf += float(o["hf_nll"])
                win_hf += float(o["hf_nll"])
            if (k + 1) % t["grad_accum"] and k + 1 != len(loaders["train"]):
                continue
            if mlog is not None:
                mlog.measure()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), t["max_grad_norm"])   # size before clipping
            if mlog is not None:
                mlog.add_total(gnorm)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            state["step"] += 1
            done_steps += 1
            if state["step"] % t["log_every"] == 0:
                el = time.time() - t0
                left = el / done_steps * (total - state["step"])
                lr = next(g["lr"] for g in opt.param_groups if g["name"].startswith("decoder") or g["name"] == "new")
                hf = f", hf {win_hf / win_n:.3f}" if has_hf else ""
                hf += f", recon {win_rec / wn_rec:.3f}" if wn_rec else ""
                win_rec, wn_rec = 0.0, 0
                hf += f", rank {win_rk / wn_rk:.4f}" if wn_rk else ""
                win_rk, wn_rk = 0.0, 0
                hf += f", next {win_nx / wn_nx:.3f}" if wn_nx else ""
                win_nx, wn_nx = 0.0, 0
                print(f"epoch {epoch + 1}/{t['epochs']} step {state['step']}/{total} loss {win_loss / win_n:.3f} "
                      f"(nll {win_nll / win_n:.3f}{hf}) lr {lr:.2e} | {el / 60:.1f} min so far, about "
                      f"{left / 60:.0f} min left", flush=True)
                if has_hf and abs(win_hf - win_nll) / win_n > 0.02 * (win_nll / win_n) + 1e-3:
                    print("  WARNING: Hugging Face's loss and ours differ by more than rounding", flush=True)
                win_loss, win_nll, win_hf, win_n = 0.0, 0.0, 0.0, 0
                if mlog is not None:
                    mlog.flush_grads(state["step"])
            if a.gap_every and state["step"] % a.gap_every == 0:
                rec = dict(gap=True, step=state["step"], **gap_report(model, cfg, loaders, t, device))
                model.train()
                extra = ", ".join(f"{k} {rec[k]:.3f}" for k in ("memory_gap", "older_gap", "older_swap_gap", "far_gap",
                                                                 "far_swap_gap", "memory_recon") if k in rec)
                print(f"  step {state['step']}: video_gap {rec['video_gap']:.3f}" + (f", {extra}" if extra else "")
                      + f" (gap set NLL {rec['gap_set_nll']:.3f})", flush=True)
                with open(os.path.join(out, "log.jsonl"), "a") as f:
                    f.write(json.dumps(dict(rec, minutes=(time.time() - t0) / 60)) + "\n")
            if (a.max_steps and done_steps >= a.max_steps) or state["step"] >= total:
                break
        state["epoch"] = epoch + 1
        short_test = bool(a.max_steps and a.gap_every and done_steps >= a.max_steps)
        if not short_test and ((epoch + 1) % t["eval_every"] == 0 or epoch + 1 == t["epochs"] or a.max_steps):
            v = validate(model, cfg, loaders, t, device)
            rec = dict(epoch=epoch + 1, step=state["step"], train_loss=run_loss / max(run_n, 1),
                       train_nll=run_nll / max(run_n, 1), **v, minutes=(time.time() - t0) / 60)
            if has_hf:
                rec["train_hf_nll"] = run_hf / max(run_n, 1)
            if n_rec:
                rec["train_recon_nll"] = run_rec / n_rec
            if n_rk:
                rec["train_rank_loss"] = run_rk / n_rk
            if n_nx:
                rec["train_next_nll"] = run_nx / n_nx
            with open(os.path.join(out, "log.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
            if mlog is not None and mlog.params:
                wc = mlog.weight_change()
                mlog.write(dict(epoch=epoch + 1, step=state["step"], weight_change=wc))
                print("  memory parts moved from their start (||w - w0|| / ||w0||): "
                      + ", ".join(f"{k} {x:.4f}" for k, x in wc.items()), flush=True)
            better = v["valid_nll"] < state["best"]
            hf = f", hf {rec['train_hf_nll']:.3f}" if has_hf else ""
            print(f"epoch {epoch + 1}: train_loss {rec['train_loss']:.3f} (nll {rec['train_nll']:.3f}{hf}), "
                  + ", ".join(f"{k} {x:.3f}" for k, x in v.items()) + (" (best)" if better else ""), flush=True)
            if v["video_gap"] < 0.05 and epoch + 1 >= 3:
                print("  WARNING: video_gap < 0.05: the model barely uses the video (gate fails)", flush=True)
            if better:
                state["best"], state["bad"] = v["valid_nll"], 0
                model.save(os.path.join(out, "best"), extra=dict(epoch=epoch + 1, **v))
            else:
                state["bad"] += 1
        model.save(os.path.join(out, "last"))
        torch.save(dict(opt=opt.state_dict(), sched=sched.state_dict(), state=state),
                   os.path.join(out, "last", "train_state.pt"))
        if (a.max_steps and done_steps >= a.max_steps) or state["step"] >= total:
            break
        if state["bad"] >= t["patience"]:
            print(f"stopping: no valid improvement for {t['patience']} validations", flush=True)
            break
    if a.max_steps and a.gap_every:
        print(f"short test done: {done_steps} steps, video_gap every {a.gap_every} steps in {out}/log.jsonl", flush=True)
    else:
        print(f"done: best valid NLL {state['best']:.3f} -> {out}/best", flush=True)


if __name__ == "__main__":
    sys.exit(main())
