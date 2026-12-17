import os
import subprocess
import sys
import warnings

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_only_the_two_known_warnings_are_silenced():
    code = ("import sys, warnings; sys.path.insert(0, %r); import model.quiet, os; "
            "print(os.environ['TOKENIZERS_PARALLELISM']); "
            "warnings.warn('Positional args are being deprecated, use kwargs', FutureWarning); "
            "warnings.warn('something else', FutureWarning)" % ROOT)
    r = subprocess.run([sys.executable, "-W", "default", "-c", code], capture_output=True, text=True,
                       env={k: v for k, v in os.environ.items() if k != "TOKENIZERS_PARALLELISM"})
    assert r.stdout.strip() == "false"
    assert "Positional args" not in r.stderr and "something else" in r.stderr


def test_loader_processes_share_tensors_through_files_not_descriptors():
    """2b crash 2026-12-17: thousands of memory-unit tensors per batch hit the open-file limit."""
    import pytest
    pytest.importorskip("torch")
    code = ("import sys; sys.path.insert(0, %r); import model.quiet, torch.multiprocessing as mp; "
            "print(mp.get_sharing_strategy())" % ROOT)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.stdout.strip() == "file_system"


def test_many_small_tensors_pass_through_loader_workers_under_a_low_file_limit():
    import pytest
    pytest.importorskip("torch")
    code = ("import resource, sys; resource.setrlimit(resource.RLIMIT_NOFILE, (256, resource.getrlimit("
            "resource.RLIMIT_NOFILE)[1])); sys.path.insert(0, %r); import model.quiet, torch; "
            "from torch.utils.data import DataLoader, Dataset\n"
            "class D(Dataset):\n    def __len__(self): return 16\n"
            "    def __getitem__(self, i): return [torch.zeros(5, 4) for _ in range(400)]\n"
            "n = sum(len(b) for b in DataLoader(D(), batch_size=4, num_workers=2, "
            "collate_fn=lambda b: [t for x in b for t in x]))\nprint(n)" % ROOT)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.stdout.strip() == "6400", r.stderr[-500:]
