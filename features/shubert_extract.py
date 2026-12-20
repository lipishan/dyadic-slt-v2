"""SHuBERT features for our clips, with the official SHuBERT scripts unchanged (user, 2026-12-11).

Runs, in order (each step skips what is already done, so a stopped run can resume):
  1 pose        dataset/kpe_mediapipe.py   MediaPipe face/hand/pose landmarks   -> poses/ID_pose.json (+ stats/)
  2 face        dataset/crop_face.py       224x224 face crop video              -> face/ID_face.mp4
  3 hands       dataset/crop_hands.py      224x224 hand crop videos             -> hands/ID_hand1.mp4 (left), _hand2 (right)
  4 body        features/body_features.py  7 upper-body points per frame        -> body_feats/ID_pose.npy
  5 face_feats  features/dinov2_features.py with the DINO face model (GPU)      -> face_feats/ID_face.npy
  6 hand_feats  features/dinov2_features.py with the DINO hand model (GPU)      -> hand_feats/ID_hand1.npy, _hand2.npy
  7 shubert     features/shubert_inference.py, all layers (GPU)                 -> shubert_feats/ID.npy  (12, frames, 768)
ID = the clip's file name, e.g. 31FNb7MTR34__13 (the unit id used in lists/).
Step 1 is CPU-heavy and runs in --workers processes; steps 5-7 use the GPU.
Our clips (features/cut_clips.py) replace SHuBERT's own signer crop (dataset/clips_bbox.py).
Failures: problems/<step>.txt. At the end: shubert/features.csv (id, frames, file) and a summary.

Env: feature_extraction (mediapipe 0.10.14 + torch 2.7.1 cu128).

Usage:
  python features/shubert_extract.py                 # all steps, default folders
  python features/shubert_extract.py --steps pose face hands body --workers 16
"""
import argparse
import csv
import glob
import gzip
import math
import os
import pickle
import subprocess
import sys
import threading
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
STEPS = ["pose", "face", "hands", "body", "face_feats", "hand_feats", "shubert"]
CPU_STEPS = {"pose", "face", "hands", "body"}


def find_weights(folder):
    """-> dict(face_task, hand_task, dino_face, dino_hand, shubert) from the file names in folder."""
    files = sorted(glob.glob(os.path.join(folder, "**", "*"), recursive=True))
    tasks = [f for f in files if f.endswith(".task")]
    pts = [f for f in files if f.endswith((".pt", ".pth", ".ckpt"))]
    pick = lambda fs, word: [f for f in fs if word in os.path.basename(f).lower()]
    out = dict(face_task=pick(tasks, "face"), hand_task=pick(tasks, "hand"),
               dino_face=[f for f in pick(pts, "face") if "dino" in f.lower() or "shubert" not in f.lower()],
               dino_hand=[f for f in pick(pts, "hand") if "dino" in f.lower() or "shubert" not in f.lower()])
    used = set(out["dino_face"]) | set(out["dino_hand"])
    out["shubert"] = [f for f in pts if f not in used]
    problems = [f"{k}: {len(v)} files {v}" for k, v in out.items() if len(v) != 1]
    if problems:
        raise SystemExit("could not tell the weight files apart in " + folder + ":\n  " + "\n  ".join(problems)
                         + "\nGive them explicitly (--face_task --hand_task --dino_face --dino_hand --shubert_ckpt)")
    return {k: v[0] for k, v in out.items()}


def unit_ids(clips_csv, clips_dir):
    """-> [(id, clip path)] for every unit that has a clip."""
    out = []
    for r in csv.DictReader(open(clips_csv, encoding="utf-8")):
        if r.get("clip"):
            p = os.path.join(clips_dir, r["clip"])
            out.append((os.path.splitext(os.path.basename(p))[0], p))
    return out


def step_plan(step, ids, out):
    """-> ({id: [inputs for the script]}, {id: [output files that mean done]})"""
    j = os.path.join
    if step == "shubert":
        inp = {i: [f"{j(out, 'face_feats', i + '_face.npy')}\t{j(out, 'hand_feats', i + '_hand1.npy')}\t"
                   f"{j(out, 'hand_feats', i + '_hand2.npy')}\t{j(out, 'body_feats', i + '_pose.npy')}"] for i, _ in ids}
        return inp, {i: [j(out, "shubert_feats", f"{i}.npy")] for i, _ in ids}
    src = {"pose": lambda i, p: [p], "face": lambda i, p: [p], "hands": lambda i, p: [p],
           "body": lambda i, p: [j(out, "poses", f"{i}_pose.json")],
           "face_feats": lambda i, p: [j(out, "face", f"{i}_face.mp4")],
           "hand_feats": lambda i, p: [j(out, "hands", f"{i}_hand{h}.mp4") for h in (1, 2)]}[step]
    dst = {"pose": lambda i: [j(out, "poses", f"{i}_pose.json")],
           "face": lambda i: [j(out, "face", f"{i}_face.mp4")],
           "hands": lambda i: [j(out, "hands", f"{i}_hand{h}.mp4") for h in (1, 2)],
           "body": lambda i: [j(out, "body_feats", f"{i}_pose.npy")],
           "face_feats": lambda i: [j(out, "face_feats", f"{i}_face.npy")],
           "hand_feats": lambda i: [j(out, "hand_feats", f"{i}_hand{h}.npy") for h in (1, 2)]}[step]
    return {i: src(i, p) for i, p in ids}, {i: dst(i) for i, _ in ids}


def ready(step, inp):
    """Only give a step inputs that exist (the earlier step may have failed for that unit)."""
    if step == "shubert":
        return all(os.path.exists(p) for p in inp.split("\t"))
    return os.path.exists(inp)


def script_cmd(step, repo, w, lst, out, idx, bs, problems):
    py = [sys.executable]
    common = ["--index", str(idx), "--batch_size", str(bs), "--time_limit", "1000000000", "--files_list", lst]
    j = os.path.join
    if step == "pose":
        return py + [j(repo, "dataset", "kpe_mediapipe.py")] + common + [
            "--pose_path", j(out, "poses"), "--stats_path", j(out, "stats"), "--problem_file_path", problems,
            "--face_model_path", w["face_task"], "--hand_model_path", w["hand_task"]]
    if step == "face":
        return py + [j(repo, "dataset", "crop_face.py")] + common + [
            "--problem_file_path", problems, "--pose_path", j(out, "poses"), "--face_path", j(out, "face")]
    if step == "hands":
        return py + [j(repo, "dataset", "crop_hands.py")] + common + [
            "--problem_file_path", problems, "--pose_path", j(out, "poses"), "--hand_path", j(out, "hands")]
    if step == "body":
        return py + [j(repo, "features", "body_features.py")] + common + ["--pose_features_path", j(out, "body_feats")]
    if step in ("face_feats", "hand_feats"):
        return py + [j(repo, "features", "dinov2_features.py")] + common + [
            "--output_folder", j(out, step), "--dino_path", w["dino_face" if step == "face_feats" else "dino_hand"]]
    if step == "shubert":
        return py + [j(repo, "features", "shubert_inference.py"), "--index", str(idx), "--csv_path", lst,
                     "--checkpoint_path", w["shubert"], "--output_dir", j(out, "shubert_feats"), "--batch_size", str(bs)]
    raise ValueError(step)


def write_list(step, items, path):
    if step == "shubert":                       # shubert_inference.py reads a csv, one tab-joined row per unit
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(x + "\n" for x in items)
    else:                                       # the other scripts read a gzipped pickle list
        with gzip.open(path, "wb") as f:
            pickle.dump(items, f)


def count_done(done):
    return sum(all(os.path.exists(p) for p in fs) for fs in done.values())


def run_step(step, ids, out, repo, w, workers, log):
    inputs, done = step_plan(step, ids, out)
    todo_ids = [i for i, _ in ids if not all(os.path.exists(p) for p in done[i])]
    keep = {i for i in todo_ids if all(ready(step, x) for x in inputs[i])}
    items = [x for i in todo_ids if i in keep for x in inputs[i]]
    total, before = len(ids), len(ids) - len(todo_ids)
    if not items:
        print(f"[{step}] nothing to do ({before}/{total} done; {len(todo_ids)} waiting for an earlier step)", flush=True)
        return
    n = workers if step in CPU_STEPS else 1
    n = max(1, min(n, len(items)))
    bs = math.ceil(len(items) / n)
    os.makedirs(os.path.join(out, "lists"), exist_ok=True)
    os.makedirs(os.path.join(out, "problems"), exist_ok=True)
    lst = os.path.join(out, "lists", f"{step}.list" + (".csv" if step == "shubert" else ""))
    write_list(step, items, lst)
    problems = os.path.join(out, "problems", f"{step}.txt")
    env = dict(os.environ, PYTHONPATH=os.path.join(repo, "fairseq") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    print(f"[{step}] {len(items)} inputs for {len(keep)} units, {n} process(es); {before}/{total} already done", flush=True)
    t0 = time.time()
    cmds = [script_cmd(step, repo, w, lst, out, k, bs, problems) for k in range(n)]
    procs = [subprocess.Popen(c, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=os.path.dirname(c[1])) for c in cmds]
    stop = threading.Event()

    def report():
        while not stop.wait(30):
            d = count_done(done) - before
            el = time.time() - t0
            left = el / d * (len(keep) - d) if d else float("nan")
            print(f"[{step}] {d}/{len(keep)} units, {el / 60:.1f} min so far, about {left / 60:.0f} min left", flush=True)
    th = threading.Thread(target=report, daemon=True)
    th.start()
    codes = [p.wait() for p in procs]
    stop.set()
    d = count_done(done) - before
    bad = [c for c in codes if c != 0]
    print(f"[{step}] finished: {d}/{len(keep)} units in {(time.time() - t0) / 60:.1f} min"
          + (f"; {len(bad)} process(es) stopped with an error, see {log.name}" if bad else ""), flush=True)


def summary(ids, out, write=True):
    """write=False (runs with --only): report only, never overwrite features.csv, which indexes ALL clips."""
    import numpy as np
    rows, missing = [], {s: 0 for s in STEPS}
    for i, _ in ids:
        for s in STEPS:
            if not all(os.path.exists(p) for p in step_plan(s, [(i, "")], out)[1][i]):
                missing[s] += 1
        f = os.path.join(out, "shubert_feats", f"{i}.npy")
        if os.path.exists(f):
            a = np.load(f, mmap_mode="r")
            rows.append((i, a.shape[1], os.path.relpath(f, out)))
    if write:
        with open(os.path.join(out, "features.csv"), "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["id", "frames", "file"])
            wr.writerows(rows)
        print(f"SHuBERT features for {len(rows)}/{len(ids)} units -> {os.path.join(out, 'features.csv')}")
    else:
        print(f"SHuBERT features for {len(rows)}/{len(ids)} of the --only units (features.csv not changed)")
    print("missing per step: " + ", ".join(f"{s} {m}" for s, m in missing.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips_csv", default="data-bin/dyadasl/clips/clips.csv")
    ap.add_argument("--clips_dir", default="data-bin/dyadasl/clips")
    ap.add_argument("--out", default="data-bin/dyadasl/shubert")
    ap.add_argument("--repo", default="third_party/SHuBERT")
    ap.add_argument("--weights", default="third_party/shubert_weights")
    for k in ("face_task", "hand_task", "dino_face", "dino_hand", "shubert_ckpt"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="processes for CPU steps")
    ap.add_argument("--only", nargs="*", help="only these ids (for a test run)")
    a = ap.parse_args()
    a.out, a.repo, a.clips_dir = (os.path.abspath(x) for x in (a.out, a.repo, a.clips_dir))
    given = {k: getattr(a, k) for k in ("face_task", "hand_task", "dino_face", "dino_hand")} | {"shubert": a.shubert_ckpt}
    w = {k: os.path.abspath(v) for k, v in given.items() if v}
    if len(w) < 5:
        w = {k: os.path.abspath(v) for k, v in find_weights(a.weights).items()} | w
    for k, v in w.items():
        if not os.path.exists(v):
            sys.exit(f"{k}: {v} not found")
        print(f"{k}: {v}")
    if not os.path.isdir(os.path.join(a.repo, "dataset")):
        sys.exit(f"SHuBERT code not found at {a.repo}")
    ids = unit_ids(a.clips_csv, a.clips_dir)
    if a.only:
        ids = [x for x in ids if x[0] in set(a.only)]
    print(f"{len(ids)} clips", flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "run.log"), "a", encoding="utf-8") as log:
        for step in STEPS:
            if step in a.steps:
                run_step(step, ids, a.out, a.repo, w, a.workers, log)
    summary(ids, a.out, write=not a.only)


if __name__ == "__main__":
    main()
