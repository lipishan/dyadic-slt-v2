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
