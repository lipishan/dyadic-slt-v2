"""Check the SHuBERT GPU env before the long run (user, 2026-12-10).

Env: feature_extraction (upgraded to torch 2.7.1 cu128 for this GPU; user 2026-12-11).
Runs SHuBERT (random weights) and DINOv2 ViT-S/14-reg on random input on the GPU and prints the shapes.
Expected: SHuBERT 12 layers x (frames, 768); DINO (n, 384).

Usage:  python features/check_shubert_env.py --shubert_repo third_party/SHuBERT
"""
import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shubert_repo", default="third_party/SHuBERT")
    ap.add_argument("--dinov2", default="facebookresearch/dinov2", help="torch hub repo, or a local clone")
    ap.add_argument("--cpu", action="store_true", help="test on the CPU (no GPU check)")
    a = ap.parse_args()
    import torch
    print(f"torch {torch.__version__}, CUDA build {torch.version.cuda}")
    if a.cpu:
        dev = "cpu"
    else:
        if not torch.cuda.is_available():
            sys.exit("no GPU visible to torch")
        dev = "cuda"
        sm = "sm_" + "".join(map(str, torch.cuda.get_device_capability(0)))
        print(f"GPU: {torch.cuda.get_device_name(0)}, capability {sm}, torch built for: {' '.join(torch.cuda.get_arch_list())}")
        if sm not in torch.cuda.get_arch_list():
            sys.exit(f"This torch cannot use this GPU ({sm} missing). Wrong env, or torch not upgraded yet? Use the feature_extraction env with torch built for cu128")
    code = os.path.join(a.shubert_repo, "fairseq", "examples", "shubert")
    if not os.path.isdir(code):
        sys.exit(f"SHuBERT code not found at {a.shubert_repo} (looked for {code}). "
                 "Clone it there (setup step 1), or give --shubert_repo")
    sys.path.insert(0, os.path.join(a.shubert_repo, "fairseq"))
    from examples.shubert.models.shubert import SHubertModel, SHubertConfig
    m = SHubertModel(SHubertConfig()).eval().to(dev)
    T = 50
    src = [{"face": torch.randn(T, 384, device=dev), "left_hand": torch.randn(T, 384, device=dev),
            "right_hand": torch.randn(T, 384, device=dev), "body_posture": torch.randn(T, 14, device=dev),
            **{f"label_{k}": torch.zeros(T, 1, device=dev) for k in ("face", "left_hand", "right_hand", "body_posture")}}]
    with torch.no_grad():
        r = m.extract_features(src, padding_mask=None, kmeans_labels=None, mask=False)
    print(f"SHuBERT: {len(r['layer_results'])} layers, one layer {tuple(r['layer_results'][0][-1].squeeze(1).shape)}")
    local = os.path.isdir(a.dinov2)
    d = torch.hub.load(a.dinov2, "dinov2_vits14_reg", pretrained=False, **({"source": "local"} if local else {}))
    with torch.no_grad():
        y = d.eval().to(dev)(torch.randn(2, 3, 224, 224, device=dev))
    print(f"DINOv2: output {tuple(y.shape)}")
    print("OK: the env works")


if __name__ == "__main__":
    main()
