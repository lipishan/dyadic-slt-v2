import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "features"))
import shubert_extract as se  # noqa: E402


def test_weights_are_told_apart(tmp_path):
    for n in ("face_landmarker.task", "hand_landmarker.task", "dino_faces.pt", "dino_hands.pt", "checkpoint_836_400000.pt"):
        (tmp_path / n).write_bytes(b"x")
    w = se.find_weights(str(tmp_path))
    assert os.path.basename(w["dino_face"]) == "dino_faces.pt" and os.path.basename(w["shubert"]).startswith("checkpoint")
    assert os.path.basename(w["hand_task"]) == "hand_landmarker.task"


def test_only_units_with_a_clip(tmp_path):
    p = tmp_path / "clips.csv"
    p.write_text("video,lines,status,clip\nV,13,ok,V/V__13.mp4\nV,14,no_clip_x,\nV,tool 5,ok,V/V__tool_5.mp4\n", encoding="utf-8")
    assert [i for i, _ in se.unit_ids(str(p), "/c")] == ["V__13", "V__tool_5"]


def test_steps_chain_their_files():
    ids = [("V__13", "/c/V/V__13.mp4")]
    inp, done = se.step_plan("hand_feats", ids, "/o")
    assert inp["V__13"] == ["/o/hands/V__13_hand1.mp4", "/o/hands/V__13_hand2.mp4"]
    assert done["V__13"] == ["/o/hand_feats/V__13_hand1.npy", "/o/hand_feats/V__13_hand2.npy"]
    inp, done = se.step_plan("shubert", ids, "/o")
    assert inp["V__13"][0].split("\t") == ["/o/face_feats/V__13_face.npy", "/o/hand_feats/V__13_hand1.npy",
                                           "/o/hand_feats/V__13_hand2.npy", "/o/body_feats/V__13_pose.npy"]


def test_pose_command_uses_the_official_options():
    w = dict(face_task="/w/f.task", hand_task="/w/h.task", dino_face="", dino_hand="", shubert="")
    cmd = se.script_cmd("pose", "/r", w, "/o/lists/pose.list", "/o", 3, 100, "/o/problems/pose.txt")
    assert cmd[1] == "/r/dataset/kpe_mediapipe.py"
    for opt in ("--index", "--batch_size", "--pose_path", "--stats_path", "--time_limit", "--files_list",
                "--problem_file_path", "--face_model_path", "--hand_model_path"):
        assert opt in cmd
    assert cmd[cmd.index("--index") + 1] == "3" and cmd[cmd.index("--face_model_path") + 1] == "/w/f.task"


def test_summary_with_only_keeps_features_csv(tmp_path):
    import shubert_extract as se
    (tmp_path / "features.csv").write_text("id,frames,file\nA,10,shubert_feats/A.npy\n")
    se.summary([("B", "")], str(tmp_path), write=False)
    assert (tmp_path / "features.csv").read_text() == "id,frames,file\nA,10,shubert_feats/A.npy\n"
