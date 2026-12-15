"""Does a trained T5 / ByT5 run use the video? A direct check on a saved checkpoint (can run next to training).

    python eval/check_video_use.py --run runs/stage1_ytasl_byt5_s1 [--ckpt best] [--n 64] [--split valid]

On n valid clips it measures, step by step along the path video -> decoder:
  1. adapter output (the video as the T5 encoder receives it): share of its variation that differs between clips
     (clip means around the overall mean, divided by all frames around the overall mean; 0 = every clip the same)
  2. the same after the T5 encoder
  3. NLL per token with own video, another video's clip (the video gap), and the encoder output set to zero
  4. cross-attention strength per decoder layer: size of what the decoder reads from the video, relative to the
     decoder's state it is added to (near 0 = the decoder has switched the video off)
Reading: 1-2 near 0 means every clip looks the same to the decoder (a blocked path, i.e. a bug); 1-2 clearly above 0
but 3 without a gap and 4 near 0 means the information arrives and the decoder ignores it (training, not a bug).
"""
import argparse
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import model.quiet  # noqa: F401,E402
from eval.evaluate import autocast, load_run  # noqa: E402
from model.build import data_cfg, make_dataset  # noqa: E402
from model.data import collate  # noqa: E402


class Spread:
    """Share of the variation of frame vectors that lies between clips: sum over clips of |clip mean - overall
    mean|^2 / sum over frames of |frame - overall mean|^2, frames weighted equally (0 = all clips the same).
    A vector added to every frame (e.g. the video type embedding) cancels out."""

    def __init__(self):
        self.s1, self.s2, self.n, self.clips = 0.0, 0.0, 0, []

    def add(self, x, m):
        m = m.bool()
        for xi, mi in zip(x.float(), m):
            f = xi[mi].cpu().double()
            self.s1 = self.s1 + f.sum(0)
            self.s2 += float((f * f).sum())
            self.n += f.shape[0]
            self.clips.append((f.mean(0), f.shape[0]))

    def share(self):
        mean = self.s1 / max(self.n, 1)
        total = self.s2 - self.n * float(mean @ mean)
        between = sum(k * float((c - mean) @ (c - mean)) for c, k in self.clips)
        return between / max(total, 1e-12)


def token_logp(t5, enc, pmask, ids, idmask):
    out = t5(encoder_outputs=(enc,), attention_mask=pmask.long(), labels=ids.masked_fill(~idmask, -100))
    lp = torch.log_softmax(out.logits.float(), -1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    return float((lp * idmask).sum()), int(idmask.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    cfg, model = load_run(a.run, a.ckpt)
    if model.decoder.kind != "t5" or model.memory is not None:
        raise SystemExit("this check is for T5 / ByT5 runs without memory (stage 1 / 2a)")
    dev = model.device
    d = data_cfg(cfg, saved_run=True)
    full = make_dataset(cfg, d[a.split], max_seconds=d["valid_max_seconds"], memory=False)
    sub = random.Random(a.seed).sample(full.items, min(a.n, len(full.items)))
    own = make_dataset(cfg, None, max_seconds=None, items=sub, memory=False)
    swap = make_dataset(cfg, None, max_seconds=None, items=sub, memory=False, swap_video=True)
    t5, maxlen = model.decoder.model, model.cfg["max_target_tokens"]
    print(f"{a.run}/{a.ckpt}: {len(sub)} {a.split} clips, decoder {cfg['model'].get('decoder_name')}", flush=True)

    # cross-attention strength: |cross-attention output| / |decoder state entering that sub-layer|
    blocks = t5.decoder.block
    ratio = [[0.0, 0] for _ in blocks]
    state, measure = {}, [None]                                # target mask of the own-video pass; None = off

    def pre(k):
        def f(mod, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            state[k] = h.float().norm(dim=-1)                  # the decoder state the video read is added to
        return f

    def post(k):
        def f(mod, args, out):
            if measure[0] is None:
                return
            r = out[0].float().norm(dim=-1) / state[k].clamp(min=1e-6)
            m = measure[0].float()                             # real target tokens only (no padding)
            ratio[k][0] += float((r * m).sum() / m.sum().clamp(min=1))
            ratio[k][1] += 1
        return f

    hooks = []
    for k, blk in enumerate(blocks):
        cross = blk.layer[1]
        hooks.append(cross.register_forward_pre_hook(pre(k), with_kwargs=True))
        hooks.append(cross.EncDecAttention.register_forward_hook(post(k)))

    spread = {"adapter": Spread(), "encoder": Spread()}
    lp = {"own": 0.0, "swap": 0.0, "zero": 0.0}
    ntok = 0
    idx = list(range(len(own)))
    batches = [idx[i:i + a.batch_size] for i in range(0, len(idx), a.batch_size)]
    with torch.no_grad():
        for bi, b in enumerate(batches):
            for name, ds in (("own", own), ("swap", swap)):
                batch = collate([ds[i] for i in b])
                with autocast(dev):
                    prefix, pmask, _, _ = model.prefix(batch)
                    ids, idmask = model.decoder.labels(batch["texts"], maxlen)
                    ids, idmask = ids.to(dev), idmask.to(dev)
                    enc = t5.encoder(inputs_embeds=prefix, attention_mask=pmask.long()).last_hidden_state
                    if name == "own":
                        measure[0] = idmask
                        s, n = token_logp(t5, enc, pmask, ids, idmask)
                        measure[0] = None
                        lp["own"] += s
                        ntok += n
                        spread["adapter"].add(prefix, pmask)
                        spread["encoder"].add(enc, pmask)
                        lp["zero"] += token_logp(t5, torch.zeros_like(enc), pmask, ids, idmask)[0]
                    else:
                        lp["swap"] += token_logp(t5, enc, pmask, ids, idmask)[0]
            el = time.time() - t0
            left = el / (bi + 1) * (len(batches) - bi - 1)
            print(f"  [{bi + 1}/{len(batches)}] {el / 60:.1f} min so far, about {left / 60:.1f} min left", flush=True)
    for h in hooks:
        h.remove()

    nll = {k: -v / max(ntok, 1) for k, v in lp.items()}
    print("\nRESULT")
    print(f"1. adapter output: share of variation between clips {spread['adapter'].share():.3f} (0 = all clips the same)")
    print(f"2. T5 encoder output: share of variation between clips {spread['encoder'].share():.3f}")
    print(f"3. NLL per token: own video {nll['own']:.3f} | another clip's video {nll['swap']:.3f} "
          f"(gap {nll['swap'] - nll['own']:+.3f}) | encoder output zero {nll['zero']:.3f} "
          f"(gap {nll['zero'] - nll['own']:+.3f})")
    print("4. cross-attention strength per decoder layer (|read from video| / |decoder state|, own video): " + " ".join(f"{s / max(c, 1):.3f}" for s, c in ratio))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
