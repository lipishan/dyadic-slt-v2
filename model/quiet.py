"""Start-up settings (import this first, before torch / transformers / SHuBERT). Silences two known, harmless
warnings, turns on PyTorch's expandable GPU memory segments, and sets how data-loader processes share tensors (3):
1. huggingface/tokenizers "process just got forked": the tokenizer turns off its own threads in the data-loader
   helper processes; we only tokenize in the main process, so nothing is lost.
2. SHuBERT's FutureWarning "Positional args are being deprecated" (its state_dict call in the official code).
Only these exact messages are hidden; every other warning still shows."""
import os
import warnings

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# less GPU memory fragmentation (suggested by PyTorch's own out-of-memory message); must be set before CUDA starts
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore", message="Positional args are being deprecated", category=FutureWarning)

# 3. Data-loader helper processes pass tensors to the main process. PyTorch's default ("file_descriptor") keeps one open
#    file per tensor; a stage-2b batch carries thousands of small memory-unit tensors, which hit the open-file limit
#    ("OSError: [Errno 24] Too many open files", 2026-12-17). "file_system" passes them through shared-memory files.
try:
    import torch.multiprocessing as _mp
    _mp.set_sharing_strategy("file_system")
except ImportError:                                    # scripts and tests without torch
    pass
