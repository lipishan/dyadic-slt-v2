"""Does mamba_ssm work on this GPU? (2026-12-19, Blackwell sm_120, torch 2.7.1+cu128, no nvcc.)

    python eval/check_mamba_install.py

Checks, in order: the package imports (it loads its compiled selective-scan kernel at import), the kernel runs on
this GPU (forward + backward, fp32 as in our memory module), the result matches our plain-PyTorch Mamba-2 block in
size and speed terms, and how long one compressor-sized call takes. Prints OK / FAILED per check.
"""
import sys
import time

import torch


def main():
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, GPU capability {torch.cuda.get_device_capability()}",
          flush=True)
    try:
        import mamba_ssm
        from mamba_ssm import Mamba
        print(f"1. import: OK (mamba_ssm {mamba_ssm.__version__})", flush=True)
    except Exception as e:                                         # noqa: BLE001
        print(f"1. import: FAILED ({type(e).__name__}: {e})")
        sys.exit(1)
    dev = torch.device("cuda")
    torch.manual_seed(0)
    m = Mamba(d_model=256, d_state=16).to(dev)
    x = torch.randn(8, 12000, 256, device=dev, requires_grad=True)  # ~ 8 targets x 60 older sentences x 200 frames
    try:
        y = m(x)
        y.float().pow(2).mean().backward()
        torch.cuda.synchronize()
        ok = bool(torch.isfinite(y).all() and torch.isfinite(x.grad).all())
        print(f"2. kernel on this GPU (forward + backward): {'OK' if ok else 'FAILED (non-finite values)'}", flush=True)
    except Exception as e:                                         # noqa: BLE001
        print(f"2. kernel on this GPU: FAILED ({type(e).__name__}: {e})")
        sys.exit(1)
    for name, blk in (("mamba_ssm Mamba", m),):
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(5):
            x.grad = None
            blk(x).float().pow(2).mean().backward()
        torch.cuda.synchronize()
        print(f"3. {name}: {(time.time() - t) / 5 * 1000:.0f} ms per forward + backward "
              f"(8 x 12,000 x 256), peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    sys.path.insert(0, __file__.rsplit("/eval/", 1)[0])
    from model.ssd import Mamba2Block
    b = Mamba2Block(256, d_state=16).to(dev)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(5):
        x.grad = None
        b(x).float().pow(2).mean().backward()
    torch.cuda.synchronize()
    print(f"4. our plain-PyTorch Mamba-2 (model/ssd.py), same input: {(time.time() - t) / 5 * 1000:.0f} ms, "
          f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    print("done: if 1-3 are OK, the hybrid can use compressor_impl official")


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
