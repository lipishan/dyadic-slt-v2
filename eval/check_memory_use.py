"""Does a trained memory run use its memory? A direct check on a saved checkpoint (like check_video_use.py).

    python eval/check_memory_use.py --run runs/stage2b_openasl_mem_qwen_s1 [--ckpt best] [--n 64] [--split valid]

On n valid targets WITH memory (at least one earlier entry) it measures, step by step along the path
memory -> decoder:
  0. coverage: how many targets have memory, how many memory units have no stream/feature file, and how many of the
     targets in train.py's memory_gap subset (the first gap_batches valid batches = the SHORTEST clips) have memory
  1. entry content (pooled video of each earlier turn, before the self/partner and distance embeddings): how much it
     differs between entries (share of its energy that differs from the average entry; 0 = every entry the same),
     next to the same measure for the current clips (mean of the adapter output); and |content| / |self/partner +
     distance embedding| (near 0 = an entry carries almost only its position, not its video)
  2. size of the prefix vectors the decoder receives: persistent / state / bank / video (and Qwen's word embeddings)
  3. attention from the target tokens to the prefix: share on persistent / state / bank / video, and per position
  4. NLL per token: own memory, another conversation's memory (memory gap), no memory (entries removed)
  5. gradient: does the loss reach the memory parts? (gradient size per part on a few batches; 0 = blocked path)
Reading: 1 near 0 or 5 zero for the memory parts = a blocked path (a bug). 1 and 5 fine but 3 tiny and 4 without a
gap = the memory arrives and the decoder ignores it (training, not a bug).
"""
import argparse
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import model.quiet  # noqa: F401,E402
from model.data import collate  # noqa: E402
from model.translator import PERSISTENT, STATE, VIDEO  # noqa: E402

KINDS = ("persistent", "state", "bank", "video")


def kind_masks(layout):
    return dict(persistent=layout == PERSISTENT, state=layout == STATE, bank=layout >= 0, video=layout == VIDEO)


def diversity(vectors):
    """Share of the energy of a set of vectors that differs from their average: mean |x - mean|^2 / mean |x|^2."""
    if len(vectors) < 2:
        return float("nan")
    x = torch.stack(vectors).double()
    return float(((x - x.mean(0)) ** 2).sum(1).mean() / (x ** 2).sum(1).mean().clamp(min=1e-12))


def group_of(name):
    if name.startswith("memory."):
        return "memory " + name.split(".")[1]
    if name.startswith("video.streams."):
        return "SHuBERT"
    if "lora_" in name:
        return "decoder LoRA"
    if name.startswith("video."):
        return "video layer mix + adapter"
    if name.startswith("decoder."):
        return "decoder (other)"
    return "other (type embedding)"


def batches_of(ds, bs):
    idx = list(range(len(ds)))
    return [collate([ds[i] for i in idx[k:k + bs]]) for k in range(0, len(idx), bs)]


def check(model, own, swap, none, batch_size=2, grad_batches=4, label_smoothing=0.0, bf16=True, log=print):
    """own / swap / none: datasets over the SAME targets with own memory, another conversation's memory, no memory.
    -> dict of results (also printed by main)."""
    dev = model.device
    mem = model.memory
    use_bf16 = bf16 and dev.type == "cuda"
    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16)    # noqa: E731
    t0 = time.time()

    # capture each entry's pooled content (streams mode: frame_entries; features mode: the pool over pieces)
    cap = {}
    orig_fe = mem.frame_entries

    def fe(units, unit_entry, n_entries):
        out, a = orig_fe(units, unit_entry, n_entries)
        if a is not None and a.dtype == torch.bool:                  # entry_mode merge: tokens + mask -> mean
            w = a.unsqueeze(-1).float()
            cap["content"] = ((out * w).sum(1) / w.sum(1).clamp(min=1)).detach().float()
        else:
            cap["content"] = (out.mean(1) if out.dim() == 3 else out).detach().float()  # K queries: mean
        return out, a
    mem.frame_entries = fe
    hook = mem.pool.register_forward_hook(lambda m, i, o: cap.__setitem__(
        "content", (o[0].mean(1) if o[0].dim() == 3 else o[0]).detach().float()))

    res = dict(content=[], clips=[], content_ratio=[], norms={k: [] for k in KINDS},
               attn={k: 0.0 for k in KINDS}, attn_pos={k: 0.0 for k in KINDS}, attn_n=0)
    lp = {"own": 0.0, "swap": 0.0, "none": 0.0}
    ntok = 0
    sets = {"own": batches_of(own, batch_size), "swap": batches_of(swap, batch_size),
            "none": batches_of(none, batch_size)}
    n_b = len(sets["own"])
    model.eval()
    with torch.no_grad():
        for bi in range(n_b):
            b = sets["own"][bi]
            cap.clear()
            with amp():
                prefix, pmask, layout, _ = model.prefix(b)
            mm = b["mem_mask"].to(dev)
            B, E = mm.shape
            if "content" in cap and E:
                c = cap["content"].reshape(B, E, -1)
                rel_e, dist_e = (mem.merge_rel, mem.merge_dist) if mem.entry_mode == "merge" else (mem.rel, mem.dist)
                pos = rel_e(b["rel"].to(dev)) + dist_e(b["dist"].to(dev).clamp(max=mem.max_dist - 1))
                for i in range(B):
                    for e in range(E):
                        if mm[i, e] and c[i, e].norm() > 0:
                            res["content"].append(c[i, e].cpu())
                            res["content_ratio"].append(float(c[i, e].norm() / pos[i, e].float().norm().clamp(min=1e-6)))
            km = kind_masks(layout)
            vid = model.type_emb.weight[1].float()
            for i in range(B):
                v = prefix[i][km["video"][i]].float()
                if len(v):
                    res["clips"].append((v - vid).mean(0).cpu())
                for k in KINDS:
                    x = prefix[i][km[k][i]].float()
                    if len(x):
                        res["norms"][k].append(float(x.norm(dim=-1).mean()))
            # NLL: own / another conversation's / no memory (same targets, same reference tokens)
            for name in ("own", "swap", "none"):
                with amp():
                    r = model.score(sets[name][bi])
                lp[name] += float(r["logp"].sum())
                if name == "own":
                    ntok += int(r["ntok"].sum())
            # attention from the target tokens to the prefix (own memory)
            with amp():
                r = model.score(b, attentions=True)
            if r["attn"] is not None:
                att, lay, im = r["attn"].float(), r["layout"], r["idmask"].float()
                km = kind_masks(lay)
                for i in range(B):
                    n_t = im[i].sum().clamp(min=1)
                    for k in KINDS:
                        s = float((att[i][:, km[k][i]].sum(-1) * im[i][:att.shape[1]]).sum() / n_t)
                        res["attn"][k] += s
                        res["attn_pos"][k] += s / max(int(km[k][i].sum()), 1)
                    res["attn_n"] += 1
            el = time.time() - t0
            log(f"  [{bi + 1}/{n_b}] {el / 60:.1f} min so far, about {el / (bi + 1) * (n_b - bi - 1) / 60:.1f} min left",
                flush=True)
    del mem.frame_entries                                      # back to the class method
    hook.remove()

    # gradient per part (eval mode: no dropout; one backward per batch, nothing is updated)
    grads = {}
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    for b in sets["own"][:grad_batches]:
        model.zero_grad(set_to_none=True)
        with amp():
            out = model(b, label_smoothing=label_smoothing)
        out["loss"].backward()
        for n, p in params.items():
            g = grads.setdefault(group_of(n), [0.0, 0.0, 0])
            if p.grad is not None:
                g[0] += float(p.grad.float().norm() ** 2)
            g[1] += float(p.detach().float().norm() ** 2)
            g[2] += 1
    model.zero_grad(set_to_none=True)
    nb = max(min(grad_batches, n_b), 1)
    grad = {k: dict(grad=(v[0] / nb) ** 0.5, weight=(v[1] / nb) ** 0.5, tensors=v[2] // nb) for k, v in grads.items()}

    n_a = max(res["attn_n"], 1)
    nll = {k: -v / max(ntok, 1) for k, v in lp.items()}
    qwen_emb = None
    if model.decoder.kind == "qwen":
        qwen_emb = float(model.decoder.embed().weight.float().norm(dim=-1).mean())
    mean = lambda x: sum(x) / len(x) if x else float("nan")    # noqa: E731
    return dict(
        entries=len(res["content"]), content_diversity=diversity(res["content"]),
        clip_diversity=diversity(res["clips"]), content_ratio=mean(res["content_ratio"]),
        norms={k: mean(v) for k, v in res["norms"].items()}, qwen_word_norm=qwen_emb,
        attn={k: v / n_a for k, v in res["attn"].items()}, attn_pos={k: v / n_a for k, v in res["attn_pos"].items()},
        nll=nll, grad=grad, grad_batches=nb, minutes=(time.time() - t0) / 60)


def main(argv=None):
    from eval.evaluate import load_run
    from model.build import data_cfg, make_dataset, make_loader
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_batches", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    cfg, model = load_run(a.run, a.ckpt)
    if model.memory is None:
        raise SystemExit("this run has no memory")
    d = data_cfg(cfg, saved_run=True)
    t = cfg.get("train", {})
    full = make_dataset(cfg, d[a.split], max_seconds=d["valid_max_seconds"])
    hist = [len(full.history(i)) for i in range(len(full))]
    units = [u for i in range(len(full)) for h in full.history(i) for u in h["units"]]
    missing = sum(u not in full.index for u in units)
    print(f"{a.run}/{a.ckpt}: decoder {cfg['model'].get('decoder_name')}, memory {cfg['model']['memory']}", flush=True)
    print(f"0. coverage ({a.split}, {len(full)} targets): {sum(h > 0 for h in hist)} with memory "
          f"({100 * sum(h > 0 for h in hist) / max(len(full), 1):.0f}%), entries per target: mean "
          f"{sum(hist) / max(len(full), 1):.1f}, max {max(hist, default=0)}; memory units without a file: "
          f"{missing} of {len(units)}", flush=True)
    if a.split == "valid":
        loader = make_loader(cfg, full, shuffle=False)
        gap = [i for b in list(loader.batch_sampler)[:t.get("gap_batches", 20)] for i in b]
        secs = sorted(float(full.items[i]["end"]) - float(full.items[i]["start"]) for i in gap)
        print(f"   memory_gap subset in train.py ({len(gap)} targets, the shortest valid clips, median "
              f"{secs[len(secs) // 2] if secs else 0:.1f} s): {sum(hist[i] > 0 for i in gap)} with memory, "
              f"entries per target mean {sum(hist[i] for i in gap) / max(len(gap), 1):.1f}", flush=True)
    with_mem = [full.items[i] for i in range(len(full)) if hist[i] > 0]
    if not with_mem:
        raise SystemExit("no target with memory")
    sub = random.Random(a.seed).sample(with_mem, min(a.n, len(with_mem)))
    own = make_dataset(cfg, None, max_seconds=None, items=sub)
    swap = make_dataset(cfg, None, max_seconds=None, items=sub, swap_memory=True)
    none = make_dataset(cfg, None, max_seconds=None, items=sub, memory=False)
    n_sw = sum(r.get("memory_from") == "swapped" for r in swap.items)
    print(f"{len(sub)} {a.split} targets with memory ({n_sw} got another conversation's memory), batch {a.batch_size}",
          flush=True)
    r = check(model, own, swap, none, a.batch_size, a.grad_batches, t.get("label_smoothing", 0.0), t.get("bf16", True))

    print("\nRESULT")
    print(f"1. entry content differs between entries: {r['content_diversity']:.3f} ({r['entries']} entries); "
          f"current clips differ: {r['clip_diversity']:.3f}   (0 = all the same)")
    print(f"   |entry content| / |self-partner + distance embedding|: {r['content_ratio']:.2f}")
    print("2. mean vector size in the prefix: " + ", ".join(f"{k} {v:.1f}" for k, v in r["norms"].items())
          + (f"; Qwen word embeddings {r['qwen_word_norm']:.2f}" if r["qwen_word_norm"] else ""))
    print("3. attention from target tokens: share " + ", ".join(f"{k} {v:.3f}" for k, v in r["attn"].items())
          + "\n   per position: " + ", ".join(f"{k} {v:.4f}" for k, v in r["attn_pos"].items())
          + "\n   (the rest goes to the start vector and the earlier target tokens; Qwen puts much attention on the"
          " first position of the input, which is a persistent token)")
    n = r["nll"]
    print(f"4. NLL per token: own memory {n['own']:.3f} | another conversation's memory {n['swap']:.3f} "
          f"(gap {n['swap'] - n['own']:+.3f}) | no memory {n['none']:.3f} (gap {n['none'] - n['own']:+.3f})")
    print(f"5. gradient size per part (over {r['grad_batches']} batches; weight size for scale; 0 = the loss does not reach it):")
    for k in sorted(r["grad"]):
        g = r["grad"][k]
        print(f"   {k:28s} grad {g['grad']:.2e}   weight {g['weight']:.2e}   ({g['tensors']} tensors)")
    print(f"done in {r['minutes']:.1f} min")


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
