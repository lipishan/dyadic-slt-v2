"""Memory slots of every dyadic unit (ICAE-style step 3, user 2026-12-23), computed once with the step-2 slot encoder.

    python features/make_slots.py --run runs/slots_pretrain_openasl_dyadic_from2a_qwen_s1
    -> data-bin/dyadasl/slots/<run folder name>.pt : {unit id: (k, d) bfloat16 slots}

Every unit in the dyadic streams index is encoded (targets and memory-only units of all splits). A unit's slots come
from its own video only, so using them as memory of later targets stays causal. Prints progress.
"""
import argparse
import os
import sys
import time

import torch
import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from model.data import DyadDataset, collate  # noqa: E402


def unit_batches(ds, max_frames, max_clips=16):
    """unit indices sorted by length, cut into batches of at most max_clips units and max_frames padded frames"""
    order = sorted(range(len(ds)), key=ds.frames)
    out, cur, longest = [], [], 0
    for i in order:
        L = max(longest, ds.frames(i))
        if cur and (len(cur) >= max_clips or L * (len(cur) + 1) > max_frames):
            out.append(cur)
            cur, L = [], ds.frames(i)
        cur.append(i)
        longest = L
    if cur:
        out.append(cur)
    return out


@torch.no_grad()
def compute_slots(model, ds, max_frames=16000, bf16=True, log_every=20):
    """-> {unit id: (k, d) bfloat16 slots on the CPU}"""
    model.eval()
    dev = model.device
    batches = unit_batches(ds, max_frames)
    out, t0 = {}, time.time()
    for n, idx in enumerate(batches):
        b = collate([ds[i] for i in idx])
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16 and dev.type == "cuda"):
            s = model.encode_slots(b)
        for j, uid in enumerate(b["ids"]):
            out[uid] = s[j].to(torch.bfloat16).cpu()
        if (n + 1) % log_every == 0 or n + 1 == len(batches):
            el = time.time() - t0
            print(f"slots: {n + 1}/{len(batches)} batches, {len(out)} units, {el / 60:.1f} min so far, about "
                  f"{el / (n + 1) * (len(batches) - n - 1) / 60:.1f} min left", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None, help="the step-2 run folder (slot pretraining)")
    ap.add_argument("--fake", default=None, metavar="SLOTS_FILE",
                    help="write RANDOM slots (k 8, d 2048) for every unit to this file, marked as fake, for the step-3 "
                         "GPU memory check only (needs ECHO_ALLOW_FAKE_SLOTS=1; training refuses it)")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--streams", default="data-bin/dyadasl/shubert/streams.csv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max_frames", type=int, default=16000)
    a = ap.parse_args(argv)
    from model.build import make_model
    from model.data import read_index
    if a.fake:
        bank = {u: torch.randn(8, 2048).to(torch.bfloat16) for u in read_index(a.streams)}
        bank["__fake__"] = True
        os.makedirs(os.path.dirname(a.fake) or ".", exist_ok=True)
        torch.save(bank, a.fake)
        print(f"RANDOM slots for {len(bank) - 1} units -> {a.fake} (GPU memory check only)", flush=True)
        return
    if not a.run:
        raise SystemExit("--run is needed")
    cfg = yaml.safe_load(open(os.path.join(a.run, "config.yaml"), encoding="utf-8"))
    if not cfg.get("model", {}).get("slot_pretrain"):
        raise SystemExit(f"{a.run} is not a slot-pretraining run (model.slot_pretrain)")
    model = make_model(cfg)
    loaded, skipped = model.load(os.path.join(a.run, a.ckpt))
    if not any(k.startswith("slot_enc.") for k in loaded):
        raise SystemExit("the checkpoint holds no slot encoder weights")
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    ids = sorted(read_index(a.streams))
    items = [dict(id=u, video=u.split("__")[0], text="", start=0, end=0) for u in ids]
    ds = DyadDataset(None, a.streams, mode="streams", items=items, memory=False)
    print(f"{len(ds)} dyadic units (skipped {ds.skipped})", flush=True)
    slots = compute_slots(model, ds, a.max_frames)
    out = a.out or os.path.join("data-bin", "dyadasl", "slots", os.path.basename(os.path.normpath(a.run)) + ".pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(slots, out)
    k, d = next(iter(slots.values())).shape
    print(f"done: {len(slots)} units x {k} slots x {d} -> {out}", flush=True)


if __name__ == "__main__":
    main()
