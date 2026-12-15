"""Check that SHuBERT really loads from its checkpoint, and that a trained run started from it.

  python features/check_shubert_load.py                                   # official checkpoint only
  python features/check_shubert_load.py --run runs/stage1_ytasl_t5_s1     # + the run's fine-tuned SHuBERT

1. Official checkpoint: how many SHuBERT weights are loaded, missing (would stay random), or unused.
2. With --run: per weight, how far the run's SHuBERT moved from the official one (relative change ||run - official||
   / ||official||). Fine-tuning from the checkpoint gives small changes (typically well under 1); a SHuBERT that
   started random differs by about 1 or more everywhere.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from features.shubert_extract import find_weights  # noqa: E402
from model.encoder import load_shubert, shubert_load_report  # noqa: E402

PREFIX = "video.streams.shubert."


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="third_party/SHuBERT")
    ap.add_argument("--ckpt", default="auto", help="official SHuBERT checkpoint (auto = third_party/shubert_weights)")
    ap.add_argument("--run", help="a training run folder (uses RUN/best/model.pt)")
    a = ap.parse_args(argv)
    ck = find_weights("third_party/shubert_weights")["shubert"] if a.ckpt == "auto" else a.ckpt
    raw = torch.load(ck, map_location="cpu", weights_only=False)
    state = raw["model"] if "model" in raw else raw
    model = load_shubert(a.repo, None)
    rep = shubert_load_report(model, state)
    print(f"1. {ck}: {len(rep['loaded'])} of {len(model.state_dict())} SHuBERT weights loaded, "
          f"{len(rep['missing'])} missing, {len(rep['unused'])} in the file but not used")
    if rep["missing"]:
        print("   MISSING (would stay random):", rep["missing"][:10])
    if rep["unused"]:
        print("   unused (fine if they are pretraining-only heads):", rep["unused"][:10])
    if not a.run:
        return 0 if not rep["missing"] else 1
    path = os.path.join(a.run, "best", "model.pt") if os.path.isdir(a.run) else a.run
    run = torch.load(path, map_location="cpu", weights_only=False)["state"]
    rel = []
    for k, v in run.items():
        if k.startswith(PREFIX) and k[len(PREFIX):] in state:
            o = state[k[len(PREFIX):]].float()
            if o.shape == v.shape and o.norm() > 0:
                rel.append(((v.float() - o).norm() / o.norm()).item())
    if not rel:
        print("2. the run has no SHuBERT weights (was SHuBERT frozen, or features mode?)")
        return 1
    rel.sort()
    q = lambda p: rel[min(len(rel) - 1, int(p * len(rel)))]
    print(f"2. {path}: {len(rel)} SHuBERT weights compared with the official ones; relative change median "
          f"{q(0.5):.3f}, 90% {q(0.9):.3f}, max {rel[-1]:.3f}")
    print("   small (well under 1) = fine-tuned from the official checkpoint; about 1 or more everywhere = it "
          "did not start from it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
