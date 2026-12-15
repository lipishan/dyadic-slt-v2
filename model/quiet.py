"""Start-up settings (import this first, before torch / transformers / SHuBERT). Silences two known, harmless
warnings and turns on PyTorch's expandable GPU memory segments:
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
