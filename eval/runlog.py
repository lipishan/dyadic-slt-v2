"""Every evaluation script saves what it prints (user, 2026-12-29). One file per run, never overwritten:

  runs/logs/2026-12-29_153912_metrics.txt      command, date, code version, everything printed, and errors

Used in the scripts as:  if __name__ == "__main__":
                             from runlog import logged
                             logged(main)
"""
import datetime
import os
import subprocess
import sys
import traceback

FOLDER = os.path.join("runs", "logs")


class Tee:
    """writes to the terminal and to the log file"""

    def __init__(self, stream, f):
        self.stream, self.f = stream, f

    def write(self, s):
        n = self.stream.write(s)
        self.f.write(s)
        self.f.flush()
        return n

    def flush(self):
        self.stream.flush()
        self.f.flush()

    def __getattr__(self, name):                       # isatty, encoding, fileno, ...
        return getattr(self.stream, name)


def version():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def open_log(name, folder):
    os.makedirs(folder, exist_ok=True)
    stem = f"{datetime.datetime.now():%Y-%m-%d_%H%M%S}_{name}"
    for k in range(1, 1000):                           # two runs in the same second get different files
        path = os.path.join(folder, stem + (f"_{k}" if k > 1 else "") + ".txt")
        try:
            return path, open(path, "x", encoding="utf-8")
        except FileExistsError:
            continue
    raise OSError(f"no free log name for {stem}")


def logged(main, folder=FOLDER):
    """runs main() and exits with its code; everything printed also goes to a log file"""
    name = os.path.splitext(os.path.basename(sys.argv[0]))[0]
    try:
        path, f = open_log(name, folder)
    except OSError as e:                               # a log that cannot be written never stops the script
        print(f"note: no log file ({e})", file=sys.stderr)
        sys.exit(main())
    f.write(f"command  python {' '.join(sys.argv)}\nstarted  {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n"
            f"code     {version()}\n\n")
    out, err, code = sys.stdout, sys.stderr, 1
    sys.stdout, sys.stderr = Tee(out, f), Tee(err, f)
    try:
        code = main()
    except SystemExit as e:
        code = e.code
        if isinstance(code, str):
            print(code, file=sys.stderr)
            code = 1
    except BaseException:                              # crash or Ctrl-C: the error is kept in the log too
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout, sys.stderr = out, err
        f.write(f"\nfinished {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.close()
    print(f"output saved in {path}")
    sys.exit(code if isinstance(code, int) else 0)
