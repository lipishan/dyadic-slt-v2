import glob
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def run(tmp_path, body):
    (tmp_path / "job.py").write_text(f"import sys\nsys.path.insert(0, {os.path.join(ROOT, 'eval')!r})\n"
                                     f"def main():\n    {body}\nfrom runlog import logged\nlogged(main)\n")
    p = subprocess.run([sys.executable, "job.py", "--x", "1"], cwd=tmp_path, capture_output=True, text=True)
    files = sorted(glob.glob(str(tmp_path / "runs" / "logs" / "*_job*.txt")))
    return p, files


def test_output_errors_and_exit_code_are_kept(tmp_path):
    p, files = run(tmp_path, "print('BLEU-4 16.75'); print('note', file=sys.stderr); return 0")
    text = open(files[0]).read()
    assert p.returncode == 0 and "BLEU-4 16.75" in p.stdout and files[0].split("runs")[-1] in p.stdout
    assert "BLEU-4 16.75" in text and "note" in text and "job.py --x 1" in text
    p, files = run(tmp_path, "raise SystemExit('no such file')")
    assert p.returncode == 1 and len(files) == 2 and "no such file" in open(files[1]).read() + open(files[0]).read()
    p, files = run(tmp_path, "1 / 0")
    assert p.returncode == 1 and len(files) == 3 and any("ZeroDivisionError" in open(f).read() for f in files)


def test_every_eval_script_with_a_main_saves_its_output():
    for f in glob.glob(os.path.join(ROOT, "eval", "*.py")):
        s = open(f, encoding="utf-8").read()
        if 'if __name__ == "__main__":' in s and not f.endswith("runlog.py"):
            assert "logged(main)" in s, f
