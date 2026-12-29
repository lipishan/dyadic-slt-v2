"""The learned persistent tokens (Titans' persistent memory: learned, the same for every input, placed first): what did
they learn, and what does the decoder use them for? (user 2026-12-26: analyses a, b, c; d = the no-persistent run.)

  weights    (CPU, no data, reads the checkpoint only)
             (a) how far the tokens moved from their start (memory_init.pt in the run folder; also the per-epoch
                 'weight_change' lines of memory_log.jsonl), next to the self/partner and distance markers;
             (b) their size next to Qwen's word vectors, how alike the tokens are (cosine, share of the largest
                 direction), and the Qwen words closest to each token. Baseline: random vectors of the same size. If
                 the tokens are no closer to any word than random vectors are, the closest words mean nothing.
  attention  (GPU, one forward pass per target, batch 1, no padding)
             (c) share of the decoder's attention, per Qwen layer, from each target-predicting position to: the
                 persistent tokens / the memory / the current clip / the start vector / the earlier target words,
                 plus the share on position 0 (the first input position; Titans: causal attention puts much weight on
                 the first positions). Run it on the main model AND on abl_no_persistent_qwen: in the run without the
                 tokens, position 0 is the first memory frame (or the clip when there is no memory).

    python eval/persistent_tokens.py weights   --run runs/X_s1 [--ckpt best] [--top 10]
    python eval/persistent_tokens.py attention --run runs/X_s1 [--ckpt best] [--split valid] [--n 0]
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import model.quiet  # noqa: F401,E402  (silences library warnings)
from model.translator import PERSISTENT, STATE, VIDEO, WORDS  # noqa: E402

PARTS = ("persistent", "memory", "clip", "start", "earlier target words")


# ---------------------------------------------------------------- (a) + (b): weights only
def weight_report(P, P0, emb, n_random=1000, top=10, seed=12345):
    """P (N, d) learned tokens as Qwen receives them, P0 (N, d) their start (or None), emb (V, d) Qwen's input word
    vectors. -> dict of numbers; 'closest' holds the token ids and cosines of the top words per token."""
    P, emb = P.float(), emb.float()
    en = emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    wn = emb.norm(dim=-1)
    q = lambda x, p: float(torch.quantile(x, p))                                 # noqa: E731
    out = dict(n_tokens=P.shape[0], dim=P.shape[1], numbers=P.numel(),
               token_norm=[float(x) for x in P.norm(dim=-1)],
               word_norm=dict(mean=float(wn.mean()), p5=q(wn, 0.05), p50=q(wn, 0.5), p95=q(wn, 0.95)))
    if P0 is not None:
        P0 = P0.float()
        out["moved"] = [float(x) for x in (P - P0).norm(dim=-1) / P0.norm(dim=-1).clamp(min=1e-12)]
        out["cos_to_start"] = [float(x) for x in torch.cosine_similarity(P, P0, dim=-1)]
    Pn = P / P.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    out["cos_between"] = (Pn @ Pn.T).tolist()
    s = torch.linalg.svdvals(P - P.mean(0)) if P.shape[0] > 1 else torch.ones(1)
    out["largest_direction_share"] = float(s[0] ** 2 / (s ** 2).sum().clamp(min=1e-12))
    sim = Pn @ en.T                                                              # (N, V)
    v, i = sim.topk(min(top, sim.shape[1]), dim=-1)
    out["closest"] = [dict(ids=i[k].tolist(), cos=[float(c) for c in v[k]]) for k in range(P.shape[0])]
    out["top1_cos"] = [float(c) for c in v[:, 0]]
    g = torch.Generator().manual_seed(seed)
    R = torch.randn(n_random, P.shape[1], generator=g)
    R = R / R.norm(dim=-1, keepdim=True)
    r1 = (R @ en.T).max(-1).values
    out["random_top1_cos"] = dict(mean=float(r1.mean()), p95=q(r1, 0.95), p99=q(r1, 0.99))
    if P0 is not None:
        P0n = P0 / P0.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        out["start_top1_cos"] = [float(c) for c in (P0n @ en.T).max(-1).values]
    return out


def epoch_changes(run):
    """memory_log.jsonl 'weight_change' lines -> [(epoch, {part: relative change})]."""
    p = os.path.join(run, "memory_log.jsonl")
    if not os.path.exists(p):
        return []
    rows = [json.loads(l) for l in open(p) if l.strip()]
    return [(r["epoch"], r["weight_change"]) for r in rows if "weight_change" in r]


def best_epoch(run):
    p = os.path.join(run, "log.jsonl")
    if not os.path.exists(p):
        return None
    v = [json.loads(l) for l in open(p) if l.strip()]
    v = [d for d in v if "valid_nll" in d]
    return min(v, key=lambda d: d["valid_nll"])["epoch"] if v else None


def run_weights(a):
    import yaml
    from model.translator import DEFAULTS
    cfg = yaml.safe_load(open(os.path.join(a.run, "config.yaml")))
    m = {**DEFAULTS, **cfg.get("model", {})}
    state = torch.load(os.path.join(a.run, a.ckpt, "model.pt"), map_location="cpu", weights_only=False)["state"]
    if "memory.persistent" not in state:
        raise SystemExit(f"{a.run}/{a.ckpt} has no persistent tokens (memory.n_persistent 0?)")
    P = state["memory.persistent"].float()
    marker = state.get("type_emb.weight")
    if marker is None:
        print("note: no type_emb.weight in the checkpoint; reporting the tokens without the memory type marker")
    seen = P + marker[0].float() if marker is not None else P                   # what Qwen receives (prefix: + marker)
    init = os.path.join(a.run, "memory_init.pt")
    P0 = None
    if os.path.exists(init):
        w0 = torch.load(init, map_location="cpu", weights_only=False)
        P0 = w0.get("memory.persistent")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"loading Qwen's word vectors ({m['decoder_name']}, CPU) ...", flush=True)
    q = AutoModelForCausalLM.from_pretrained(m["decoder_name"], torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    emb = q.get_input_embeddings().weight.detach().float()
    tok = AutoTokenizer.from_pretrained(m.get("tokenizer") or m["decoder_name"])
    del q
    # (a) the tokens themselves (no marker): how far they moved from their start
    ra = weight_report(P, P0, emb, top=a.top)
    rb = weight_report(seen, None, emb, top=a.top)
    out = dict(run=a.run, ckpt=a.ckpt, best_epoch=best_epoch(a.run), epoch_changes=epoch_changes(a.run),
               tokens=ra, as_received=rb)
    for r in (ra, rb):
        for c in r["closest"]:
            c["words"] = [tok.decode([i]) for i in c["ids"]]
    json.dump(out, open(os.path.join(a.run, f"persistent_weights_{a.ckpt}.json"), "w"), indent=1)

    N = ra["n_tokens"]
    print(f"\n{a.run}/{a.ckpt}: {N} persistent tokens x {ra['dim']} numbers = {ra['numbers']:,} learned numbers "
          f"(best epoch {out['best_epoch']})")
    print("\n(a) how far the tokens moved from their start")
    if "moved" in ra:
        print("   change / start size per token: " + ", ".join(f"{x:.2f}" for x in ra["moved"])
              + "   (0 = unchanged; 1 = moved as far as their own size)")
        print("   cosine to their start: " + ", ".join(f"{x:.2f}" for x in ra["cos_to_start"]))
    else:
        print("   memory_init.pt not found: no start to compare with")
    for ep, wc in out["epoch_changes"]:
        print(f"   epoch {ep} (memory_log.jsonl, relative change of all tokens together): "
              + ", ".join(f"{k} {v:.3f}" for k, v in wc.items()))
    print("\n(b) the tokens as Qwen receives them (token + memory type marker)")
    wnorm = rb["word_norm"]
    print("   size per token: " + ", ".join(f"{x:.2f}" for x in rb["token_norm"])
          + f"   | Qwen word vectors: median {wnorm['p50']:.2f} (5-95%: {wnorm['p5']:.2f}-{wnorm['p95']:.2f})")
    cb = rb["cos_between"]
    pairs = [cb[i][j] for i in range(N) for j in range(i + 1, N)]
    if pairs:
        print("   cosine between the tokens: " + ", ".join(f"{x:+.2f}" for x in pairs)
              + f"   | share of the largest direction: {rb['largest_direction_share']:.2f} "
              f"(1 = all tokens on one line; {1 / N:.2f} = spread evenly)")
    rr = rb["random_top1_cos"]
    print(f"   closest Qwen word, cosine: random vectors mean {rr['mean']:.3f} (99% below {rr['p99']:.3f})")
    for k, c in enumerate(rb["closest"]):
        flag = "above random" if c["cos"][0] > rr["p99"] else "NOT above random (words not meaningful)"
        words = ", ".join(f"{w!r} {x:.2f}" for w, x in zip(c["words"], c["cos"]))
        print(f"   token {k}: top-1 {c['cos'][0]:.3f} ({flag}): {words}")
    print(f"\nsaved {os.path.join(a.run, f'persistent_weights_{a.ckpt}.json')}")


# ---------------------------------------------------------------- (c): attention per layer
def part_of(layout, P, L):
    """layout (P,) prefix codes -> (P + 1 + L,) part index per input position: PARTS order; -1 = padding."""
    S = P + 1 + L
    part = torch.full((S,), -1, dtype=torch.long)
    lay = layout[:P]
    part[:P][lay == PERSISTENT] = 0
    part[:P][(lay >= 0) | (lay == STATE)] = 1         # memory: bank entries (frames or their words), summary token
    part[:P][(lay == VIDEO) | (lay == WORDS)] = 2      # current clip (and its 'Now:' / 'English:' labels, text memory)
    part[P] = 3
    part[P + 1:] = 4
    return part


def shares_one_layer(rows, part):
    """rows (L, S): attention of one layer (mean over heads) from the L target-predicting positions (P .. P+L-1) to
    every input position. -> (len(PARTS) + 1,) on the CPU: mean over the rows of the share on each part, and last the
    share on position 0."""
    vals = [rows[:, part == k].sum(-1).mean() for k in range(len(PARTS))] + [rows[:, 0].mean()]
    return torch.stack(vals).float().cpu()


class LayerTap:
    """Forward hooks on every Qwen attention layer: reduce each layer's attention weights to the per-part shares at
    once, and hand back a 1-element tensor, so the full weights are never kept (28 layers x S x S would not fit)."""

    def __init__(self, qwen):
        self.layers = [mod for name, mod in qwen.named_modules() if name.endswith("self_attn")]
        self.hooks = [m.register_forward_hook(self._hook(i)) for i, m in enumerate(self.layers)]
        self.part = None
        self.P = self.L = 0
        self.got = {}

    def _hook(self, i):
        def f(mod, inp, out):
            o, w = out[0], out[1]
            if w is None or self.part is None:
                return out
            rows = w[0, :, self.P:self.P + self.L, :].float().mean(0)      # only the target rows: (L, S)
            self.got[i] = shares_one_layer(rows, self.part)
            return (o, w[..., :1, :1].clone()) + tuple(out[2:])   # clone: a view would keep the full weights alive
        return f

    def remove(self):
        for h in self.hooks:
            h.remove()


def attention_shares(tr, batch, tap):
    """One target (batch of 1): -> (layers, len(PARTS) + 1) shares and the prefix layout."""
    dec = tr.decoder
    orig_logp, orig_prefix = dec.token_logp, tr.prefix
    seen = {}

    def prefix(b, video=None):                                 # score() builds the prefix first: keep its layout
        r = orig_prefix(b, video)
        seen["layout"] = r[2][0].cpu()
        return r

    def token_logp(prefix, pmask, ids, idmask, attentions=False):    # then Qwen runs: set the parts for the hooks
        tap.P, tap.L = prefix.shape[1], ids.shape[1]
        tap.part = part_of(seen["layout"], tap.P, tap.L).to(prefix.device)
        return orig_logp(prefix, pmask, ids, idmask, attentions)
    tr.prefix, dec.token_logp = prefix, token_logp
    tap.got = {}
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=tr.device.type == "cuda"):
            tr.score(batch, attentions=True)
    finally:
        del tr.prefix, dec.token_logp                       # back to the class methods
        tap.part = None
    return torch.stack([tap.got[i] for i in sorted(tap.got)]), seen["layout"]


def run_attention(a):
    from eval.evaluate import load_run
    from model.build import data_cfg, make_dataset
    from model.data import collate
    cfg, tr = load_run(a.run, a.ckpt)
    if tr.decoder.kind != "qwen":
        raise SystemExit("attention per layer is built for the Qwen decoder")
    d = data_cfg(cfg, saved_run=True)
    ds = make_dataset(cfg, d[a.split], max_seconds=d["valid_max_seconds"])
    idx = list(range(len(ds)))[: a.n or None]
    tap = LayerTap(tr.decoder.model)
    tot, tot_mem, n, n_mem = None, None, 0, 0
    per_pos, per_pos_n = torch.zeros(3), torch.zeros(3)        # per single position, over targets that have that part
    skipped = []
    t0 = time.time()
    try:
        for j, i in enumerate(idx):
            b = collate([ds[i]])
            try:
                s, layout = attention_shares(tr, b, tap)
            except torch.cuda.OutOfMemoryError:                # eager attention holds one S x S matrix per layer
                skipped.append(ds.items[i]["id"] if "id" in ds.items[i] else i)
                torch.cuda.empty_cache()
                print(f"  target {i}: out of GPU memory, skipped", flush=True)
                continue
            has_mem = bool((layout >= 0).any())
            tot = s if tot is None else tot + s
            n += 1
            if has_mem:
                tot_mem = s if tot_mem is None else tot_mem + s
                n_mem += 1
            counts = torch.tensor([float((layout == PERSISTENT).sum()), float(((layout >= 0) | (layout == STATE)).sum()),
                                   float(((layout == VIDEO) | (layout == WORDS)).sum())])
            per_pos += s.mean(0)[:3] / counts.clamp(min=1)
            per_pos_n += (counts > 0).float()
            if (j + 1) % 10 == 0 or j + 1 == len(idx):
                el = time.time() - t0
                print(f"  [{j + 1}/{len(idx)}] {el / 60:.1f} min so far, about {el / (j + 1) * (len(idx) - j - 1) / 60:.1f}"
                      f" min left", flush=True)
    finally:
        tap.remove()
    avg = tot / max(n, 1)
    if n == 0:
        raise SystemExit("no target scored")
    out = dict(run=a.run, ckpt=a.ckpt, split=a.split, targets=n, targets_with_memory=n_mem, skipped=skipped,
               parts=list(PARTS) +
               ["position 0"], per_layer=avg.tolist(), all_layers=avg.mean(0).tolist(),
               per_layer_with_memory=(tot_mem / max(n_mem, 1)).tolist() if tot_mem is not None else None,
               per_position=dict(zip(("persistent", "memory", "clip"), (per_pos / per_pos_n.clamp(min=1)).tolist())))
    path = os.path.join(a.run, f"persistent_attention_{a.ckpt}_{a.split}.json")
    json.dump(out, open(path, "w"), indent=1)
    names = list(PARTS) + ["position 0"]
    print(f"\n{a.run}/{a.ckpt}, {a.split}: {n} targets ({n_mem} with memory; {len(skipped)} skipped, out of GPU "
          f"memory); attention share from each target word")
    print("layer  " + "  ".join(f"{x[:12]:>12s}" for x in names))
    for li, row in enumerate(avg.tolist()):
        print(f"{li:5d}  " + "  ".join(f"{x:12.3f}" for x in row))
    print("  all  " + "  ".join(f"{x:12.3f}" for x in avg.mean(0).tolist()))
    pp = out["per_position"]
    print(f"per single position (all layers): persistent token {pp['persistent']:.4f}, memory position "
          f"{pp['memory']:.5f}, clip frame {pp['clip']:.5f}")
    print(f"saved {path}  ({(time.time() - t0) / 60:.1f} min)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    w = sub.add_parser("weights")
    w.add_argument("--run", required=True)
    w.add_argument("--ckpt", default="best")
    w.add_argument("--top", type=int, default=10)
    t = sub.add_parser("attention")
    t.add_argument("--run", required=True)
    t.add_argument("--ckpt", default="best")
    t.add_argument("--split", default="valid")
    t.add_argument("--n", type=int, default=0, help="first n targets only (0 = all)")
    a = ap.parse_args(argv)
    (run_weights if a.what == "weights" else run_attention)(a)


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
