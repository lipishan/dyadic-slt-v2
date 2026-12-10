"""Step 1a: find the people in each video and follow them over time (person tracking).

For every video it saves one row per detected person per sampled frame:
  time, track_id (same number = same person across frames), box (x1 y1 x2 y2), and both wrists
(x y conf), from a pose model. Wrists are what we use to tell who is signing.

Uses the `ultralytics` package (YOLO pose + ByteTrack tracker): `pip install ultralytics`.
The model file (default yolo11n-pose.pt) downloads on first use.

Usage:
  python features/track_people.py --videos_dir /path/to/videos --out_dir tracks/ --videos VID1 VID2
  python features/track_people.py --videos_dir /path/to/videos --out_dir tracks/ --dataset dataset/dyadasl_v1.csv
Output: tracks/VID.csv  (a video that already has a file is skipped, so a stopped run can resume)
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
from people_index import find_video  # noqa: E402

FIELDS = ["time", "track_id", "x1", "y1", "x2", "y2", "conf",
          "lw_x", "lw_y", "lw_c", "rw_x", "rw_y", "rw_c"]
L_WRIST, R_WRIST = 9, 10          # COCO keypoint order used by YOLO pose


def rows_from_result(t, res):
    """One ultralytics result (one frame) -> list of FIELDS dicts. Persons without a track id are skipped."""
    out = []
    b = res.boxes
    if b is None or b.id is None:
        return out
    kp = res.keypoints
    for i in range(len(b)):
        x1, y1, x2, y2 = (float(v) for v in b.xyxy[i])
        r = dict(time=round(t, 3), track_id=int(b.id[i]), x1=round(x1, 1), y1=round(y1, 1),
                 x2=round(x2, 1), y2=round(y2, 1), conf=round(float(b.conf[i]), 3))
        for name, k in (("lw", L_WRIST), ("rw", R_WRIST)):
            if kp is not None and kp.data.shape[1] > k:
                x, y, c = (float(v) for v in kp.data[i, k])
                r.update({f"{name}_x": round(x, 1), f"{name}_y": round(y, 1), f"{name}_c": round(c, 3)})
            else:
                r.update({f"{name}_x": "", f"{name}_y": "", f"{name}_c": 0})
        out.append(r)
    return out


def track_video(path, model_name="yolo11n-pose.pt", stride=3, device=None):
    """Run pose tracking on every `stride`-th frame; returns FIELDS rows."""
    import cv2
    from ultralytics import YOLO
    fps = cv2.VideoCapture(path).get(cv2.CAP_PROP_FPS) or 30.0
    model = YOLO(model_name)
    rows = []
    for n, res in enumerate(model.track(source=path, stream=True, persist=True, vid_stride=stride,
                                        tracker="bytetrack.yaml", classes=[0], verbose=False, device=device)):
        rows += rows_from_result(n * stride / fps, res)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos_dir", required=True)
    ap.add_argument("--out_dir", default="data-bin/dyadasl/crops/tracks")
    ap.add_argument("--videos", nargs="*", default=[])
    ap.add_argument("--dataset", help="take the video list from this dataset csv")
    ap.add_argument("--model", default="yolo11n-pose.pt")
    ap.add_argument("--stride", type=int, default=3, help="use every n-th frame (3 = ~10 per second at 30 fps)")
    ap.add_argument("--device", default=None, help="e.g. 0 for the first GPU, cpu")
    a = ap.parse_args()
    vids = list(a.videos)
    if a.dataset:
        vids += sorted({r["video"] for r in csv.DictReader(open(a.dataset, encoding="utf-8"))})
    os.makedirs(a.out_dir, exist_ok=True)
    for i, v in enumerate(dict.fromkeys(vids), 1):
        out = os.path.join(a.out_dir, f"{v}.csv")
        if os.path.exists(out):
            continue
        path = find_video(a.videos_dir, v)
        if not path:
            print(f"[{i}] {v}: video not found")
            continue
        rows = track_video(path, a.model, a.stride, a.device)
        tmp = out + ".part"
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, out)
        print(f"[{i}] {v}: {len(rows)} person-frames, {len({r['track_id'] for r in rows})} tracks")


if __name__ == "__main__":
    main()
