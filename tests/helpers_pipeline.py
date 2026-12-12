"""A tiny on-disk DyadASL-like dataset + configs for end-to-end tests (train -> evaluate -> metrics)."""
import csv
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "features"))
sys.path.insert(0, os.path.dirname(__file__))

def load_train():
    """Our train.py by file path (fairseq, once on sys.path, has a train.py too)."""
    import importlib.util
    path = os.path.join(os.path.dirname(__file__), "..", "train.py")
    spec = importlib.util.spec_from_file_location("echo_train", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SENT = ["hello alex", "we are signing today", "alex the news is good", "my name alex", "thank you alex", "good news today"]


def make_data(root, n_videos=6, units_per_video=5, seed=0):
    """Two signers per video alternating turns; features (12, T, 768); memory pieces; lists; units.csv."""
    import compress_memory as cm
    rng = np.random.default_rng(seed)
    os.makedirs(f"{root}/shubert/shubert_feats", exist_ok=True)
    os.makedirs(f"{root}/memory", exist_ok=True)
    os.makedirs(f"{root}/lists", exist_ok=True)
    feats, units = [], []
    for v in range(n_videos):
        vid = f"V{v}"
        split = "train" if v < 2 else ("valid" if v < 4 else "test")
        t = 0.0
        for k in range(units_per_video):
            uid = f"{vid}__{k}"
            T = int(rng.integers(5, 12)) if not (split == "test" and k == units_per_video - 1) else 40
            dur = T / 10.0
            f = rng.normal(size=(12, T, 768)).astype("float32")
            np.save(f"{root}/shubert/shubert_feats/{uid}.npy", f)
            p, c, s = cm.compress(f, 4)
            np.savez(f"{root}/memory/{uid}.npz", pieces=p, counts=c, starts=s)
            feats.append((uid, T, f"shubert_feats/{uid}.npy"))
            units.append(dict(id=uid, video=vid, split=split, signer="AB"[k % 2], turn_id=str(k), start=t,
                              end=t + dur, target="yes", text=SENT[(v + k) % len(SENT)]))
            t += dur + 0.5
    with open(f"{root}/shubert/features.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "frames", "file"])
        w.writerows(feats)
    with open(f"{root}/lists/units.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(units[0]))
        w.writeheader()
        w.writerows(units)
    for split in ("train", "valid", "test"):
        with open(f"{root}/lists/{split}.jsonl", "w") as fh:
            for u in units:
                if u["split"] != split:
                    continue
                earlier = [e for e in units if e["video"] == u["video"] and e["end"] <= u["start"]][::-1]
                hist = [dict(units=[e["id"]], rel="self" if e["signer"] == u["signer"] else "partner", dist=i + 1,
                             same_turn=False, start=e["start"], end=e["end"]) for i, e in enumerate(earlier)]
                fh.write(json.dumps(dict(u, history=hist)) + "\n")
    return root


def write_config(root, name, kind="t5", memory=True, extra=None):
    from helpers_model import config, tokenizer
    tok_dir = f"{root}/tok_{kind}"
    if not os.path.exists(tok_dir):
        tokenizer(kind).save_pretrained(tok_dir)
    model = config(kind, tokenizer=tok_dir)
    if memory:
        model["memory"] = dict(state="mamba", n_persistent=2) if memory is True else memory
    cfg = dict(model=model,
               data=dict(train=f"{root}/lists/train.jsonl", valid=f"{root}/lists/valid.jsonl",
                         test=f"{root}/lists/test.jsonl", units=f"{root}/lists/units.csv",
                         features=f"{root}/shubert/features.csv", memory_dir=f"{root}/memory", batch_size=4,
                         batch_frames=None, num_workers=0, max_seconds=3.0, valid_max_seconds=3.0),
               train=dict(epochs=2, lr=3e-3, lr_decoder=3e-3, warmup_steps=1, bf16=False, log_every=1,
                          runs_dir=f"{root}/runs", gap_batches=2))
    for sec, vals in (extra or {}).items():
        cfg.setdefault(sec, {}).update(vals)
    path = f"{root}/{name}.yaml"
    with open(path, "w") as fh:
        yaml.safe_dump(cfg, fh)
    return path
