"""Loader for all three datasets (DyadASL, OpenASL, YouTube-ASL): target clip + memory of earlier turns.

List file (*.jsonl), one target per line:
  id, video, text, start, end, history (nearest first; entry: units, rel self/partner, dist, same_turn)
  optional parts: [unit ids] -> the target is these units joined in time (YouTube-ASL multi-caption spans)
Features
  mode "features": features.csv (id, frames, file) -> SHuBERT layers (12, T, 768) per unit (frozen SHuBERT)
  mode "streams" : streams.csv -> SHuBERT's per-stream inputs (stage 1, SHuBERT fine-tuned): face (T, 384),
                   left hand (T, 384), right hand (T, 384), body (T, 14). Two layouts (features/index_features.py):
                   SHuBERT's own (columns face, hand1 = left, hand2 = right, body: one .npy each) or one .npz per clip
                   (column npz; keys face, left_hand, right_hand, body_posture; other keys are ignored)
Memory, one entry per earlier turn:
  streams mode (main, decision 2026-12-14): the stream inputs of the turn's units (face / hands / body, like the
                   target); the model runs its current SHuBERT on them at every step and reads ALL their frames
  features mode:   memory_dir/ID.npz per unit (features/compress_memory.py, 16 pieces per unit); only for the later
                   ablation with features precomputed by the stage-1 SHuBERT

Options
  max_seconds   training cap on target length (decision 2026-12-12: 60 s); longer targets are skipped as targets
                (they stay in other targets' memory)
  max_history   load only the nearest N earlier turns (state AND bank see at most these). Dyadic: unset (max 52 turns);
                OpenASL videos can have hundreds of earlier sentences, so cap there (e.g. 64). The bank cap itself is
                applied in model/memory.py
  memory        False -> no memory at all (the no-memory baseline)
  time_pieces   None (default) or L frames (user 2026-12-24, ablation 4.4, streams mode): the earlier video is cut by
                TIME instead of by turns: all earlier units in time order are joined into one stream and cut from
                the most recent end into pieces of L frames (the oldest piece can be shorter); each piece is one
                memory entry (nearest first, dist = 1, 2, ... pieces ago, rel 0: a piece can hold both people)
  memory_from   "all" (default), "self" or "partner" (user 2026-12-24, ablations 4.1 / 4.2): keep only the
                earlier turns of the target's own signer, or only the partner's, in training AND at test.
                Applied before max_history; each kept turn keeps its true distance
  mem_texts     {unit id: English} -> each entry also carries its English (joined over its units): gold (oracle) or the
                predictions of a no-memory model (eval/translate.py --all_units). Needed for content video+text / text
  swap_memory   each target gets the memory of a target from ANOTHER conversation (test-time shuffled-memory check)
  swap_video    each target gets the video of a target from ANOTHER conversation (real-vs-shuffled video gate)
  seed          for the swaps
"""
import csv
import json
import os
import random

import numpy as np
import torch


PATH_COLUMNS = ("file", "face", "hand1", "hand2", "body", "npz")
NPZ_KEYS = {"face": "face", "left_hand": "left_hand", "right_hand": "right_hand", "body": "body_posture"}
HIDE_GROUPS = {"face": ("face",), "hands": ("left_hand", "right_hand"), "body": ("body",)}   # RQ2-E


def read_index(path):
    """features.csv / streams.csv -> {id: {column: absolute path (file columns) or value}}"""
    base = os.path.dirname(os.path.abspath(path))
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        # an empty path column stays empty (a merged index mixes both layouts: empty npz on per-stream rows and
        # empty face / hand / body on npz rows; joined, "" would become the folder itself)
        out[r["id"]] = {k: (os.path.join(base, v) if k in PATH_COLUMNS and v else v) for k, v in r.items()}
    return out


def read_streams(row):
    """one streams.csv row -> {face, left_hand, right_hand, body}: float32 (T, d), cut to the shortest stream"""
    if row.get("npz"):
        with np.load(row["npz"]) as z:
            arr = {k: z[key] for k, key in NPZ_KEYS.items()}
    else:
        arr = {"face": np.load(row["face"]), "left_hand": np.load(row["hand1"]), "right_hand": np.load(row["hand2"]),
               "body": np.load(row["body"])}
    T = min(len(a) for a in arr.values())                      # streams can differ by a frame
    return {k: a[:T].reshape(T, -1).astype(np.float32) for k, a in arr.items()}


def read_texts(path, column=None):
    """CSV with id + a text column (text, hyp, ...) -> {id: text}"""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    col = column or next(c for c in ("hyp", "text") if c in rows[0])
    return {r["id"]: r[col] for r in rows}


def other_conversation_pick(items, key, rng):
    """For each item, the `key` value of a random item from another video (None if there is none)."""
    pool = [(r["video"], r[key]) for r in items if r.get(key)]
    out = []
    for r in items:
        others = [v for vid, v in pool if vid != r["video"]]
        out.append(rng.choice(others) if others else None)
    return out


class DyadDataset(torch.utils.data.Dataset):
    def __init__(self, list_path, features_csv, memory_dir=None, mode="features", max_seconds=None, max_history=None,
                 memory=True, mem_texts=None, swap_memory=False, swap_video=False, seed=0, items=None,
                 gold_texts=None, gold_share=0.0, memory_from="all", time_pieces=None, hide_history=False):
        self.mode = mode
        if time_pieces is not None and (mode != "streams" or int(time_pieces) < 1):
            raise ValueError("time_pieces needs streams mode and a piece length of at least 1 frame")
        self.time_pieces = int(time_pieces) if time_pieces is not None else None
        if memory_from not in ("all", "self", "partner", "none"):
            raise ValueError(f"memory_from must be all, self, partner or none, not {memory_from!r}")
        # controls without any history but with the persistent tokens (2026-12-30): memory_from "none" = no history at
        # all; hide_history = the history still counts when the batches are made (so they are THREAD's batches), but the
        # model never gets it. no_history: a long segment's own earlier parts are not added as memory either (evaluation)
        self.hide_history, self.no_history = bool(hide_history), bool(hide_history) or memory_from == "none"
        self.memory_from = memory_from
        self.index = read_index(features_csv)
        self.memory_dir, self.max_history, self.memory, self.mem_texts = memory_dir, max_history, memory, mem_texts
        # video-text memory (user 2026-12-22): in TRAINING each memory entry's English is the gold text with probability
        # gold_share, else the predicted text (mem_texts); valid / test datasets get gold_share 0 (predicted only)
        if gold_share and (gold_texts is None or mem_texts is None):
            raise ValueError("gold_share needs both gold_texts and mem_texts")
        self.gold_texts, self.gold_share = gold_texts, gold_share
        rows = items if items is not None else [json.loads(l) for l in open(list_path, encoding="utf-8") if l.strip()]
        self.skipped = {"no features": 0, "too long": 0}
        self.items = []
        for r in rows:
            r = dict(r)
            r.setdefault("parts", [r["id"]])
            r.setdefault("history", [])
            if memory_from != "all":                     # own-only / partner-only memory (ablations 4.1 / 4.2)
                r["history"] = [h for h in r["history"] if h["rel"] == memory_from]
            if not all(p in self.index for p in r["parts"]):
                self.skipped["no features"] += 1
            elif max_seconds and float(r["end"]) - float(r["start"]) > max_seconds:
                self.skipped["too long"] += 1
            else:
                self.items.append(r)
        rng = random.Random(seed)
        if swap_memory:
            for r, h in zip(self.items, other_conversation_pick(self.items, "history", rng)):
                if h is not None:
                    r["history"], r["memory_from"] = h, "swapped"
        if swap_video:
            for r, p in zip(self.items, other_conversation_pick(self.items, "parts", rng)):
                if p is not None:
                    r["parts"], r["video_from"] = p, "swapped"

    def __len__(self):
        return len(self.items)

    def frames(self, i):
        """Number of target frames (for length-bucketed batches)."""
        return sum(int(self.index[p]["frames"]) for p in self.items[i]["parts"])

    def history(self, i):
        r = self.items[i]
        return r["history"][: self.max_history] if self.max_history else r["history"]

    def piece_sizes(self, i):
        """time_pieces: frames of each piece of target i, nearest first (the oldest piece holds the remainder)."""
        F = sum(int(self.index[u]["frames"]) for h in self.history(i) for u in h["units"] if u in self.index)
        L = self.time_pieces
        return [L] * (F // L) + ([F % L] if F % L else [])

    def mem_frames(self, i):
        """Frames of all memory units of target i (streams mode; for the memory budget per batch)."""
        if not (self.memory and self.mode == "streams"):
            return 0
        return sum(int(self.index[u]["frames"]) for h in self.history(i) for u in h["units"] if u in self.index)

    def _target(self, parts, hide=()):
        """hide (RQ2-E stream ablation, evaluation only): streams of the CURRENT clip set to zero, e.g. ("face",),
        ("hands",) = both hands, ("body",). Memory units are never hidden."""
        if self.mode == "features":
            if hide:
                raise ValueError("hiding streams needs the stream files (streams mode)")
            return {"target": torch.from_numpy(np.concatenate(
                [np.load(self.index[p]["file"]).astype(np.float32) for p in parts], axis=1))}
        streams = {"face": [], "left_hand": [], "right_hand": [], "body": []}
        for p in parts:
            for k, a in read_streams(self.index[p]).items():
                streams[k].append(a)
        out = {k: torch.from_numpy(np.concatenate(v, 0)) for k, v in streams.items()}
        for h in hide:
            for k in HIDE_GROUPS[h]:
                out[k] = torch.zeros_like(out[k])
        return out

    def _pieces(self, unit_ids):
        parts = []
        for u in unit_ids:
            p = os.path.join(self.memory_dir, f"{u}.npz")
            if os.path.exists(p):
                parts.append(np.load(p)["pieces"])
        return np.concatenate(parts, axis=1) if parts else None

    def _unit_streams(self, unit_ids):
        """memory units in streams mode -> list of {face, left_hand, right_hand, body} float16 tensors"""
        out = []
        for u in unit_ids:
            if u in self.index:
                out.append({k: torch.from_numpy(a.astype(np.float16)) for k, a in read_streams(self.index[u]).items()})
        return out

    def _time_pieces(self, i):
        """Ablation 4.4: the earlier units' stream inputs joined in time order (oldest first) and cut from the most
        recent end into pieces of time_pieces frames -> memory entries, nearest first."""
        units = [u for h in reversed(self.history(i)) for u in h["units"] if u in self.index]   # oldest first
        streams = [read_streams(self.index[u]) for u in units]
        if not streams:
            return []
        joined = {k: torch.from_numpy(np.concatenate([s[k] for s in streams], 0).astype(np.float16)) for k in streams[0]}
        F, L = joined["face"].shape[0], self.time_pieces
        out, end, j = [], F, 1
        while end > 0:
            start = max(0, end - L)
            out.append(dict(units=[{k: v[start:end] for k, v in joined.items()}], unit_ids=[None],
                            rel=0, dist=j, same_turn=False))
            end, j = start, j + 1
        return out

    def __getitem__(self, i):
        r = self.items[i]
        ex = dict(id=r["id"], video=r["video"], text=r["text"], memory=[],
                  **self._target(r["parts"], r.get("hide_streams", ())))
        if r.get("next_text"):                       # slot pretraining, "continue" task: the next unit's English
            ex["next_text"] = r["next_text"]
        if self.hide_history:
            return ex
        if self.memory and self.time_pieces:
            ex["memory"] = self._time_pieces(i)
            return ex
        if self.memory and (self.mode == "streams" or self.memory_dir):
            for h in self.history(i):
                if self.mode == "streams":
                    units = self._unit_streams(h["units"])
                    if not units:
                        continue
                    e = dict(units=units, unit_ids=[u for u in h["units"] if u in self.index])   # same order
                else:
                    p = self._pieces(h["units"])
                    if p is None:
                        continue
                    e = dict(pieces=torch.from_numpy(p.astype(np.float32)))
                e.update(rel=int(h["rel"] == "partner"), dist=int(h["dist"]), same_turn=bool(h.get("same_turn")))
                if self.mem_texts is not None:
                    src = self.gold_texts if self.gold_share and random.random() < self.gold_share else self.mem_texts
                    e["text"] = " ".join(src.get(u, "") for u in h["units"]).strip()
                ex["memory"].append(e)
        return ex


def _pad_time(xs):
    """list of (L, T, D) or (T, D) tensors -> padded (B, ..., Tmax, D) + mask (B, Tmax)"""
    T = max(x.shape[-2] for x in xs)
    out = xs[0].new_zeros((len(xs),) + xs[0].shape[:-2] + (T, xs[0].shape[-1]))
    mask = torch.zeros(len(xs), T, dtype=torch.bool)
    for k, x in enumerate(xs):
        out[k, ..., :x.shape[-2], :] = x
        mask[k, :x.shape[-2]] = True
    return out, mask


def collate(batch):
    """-> target (B, L, T, D) or streams face/left_hand/right_hand/body (B, T, d) + target_mask (B, T);
    memory, streams mode: mem_units (list of N unit stream dicts, entry by entry) + mem_unit_entry (N,) = b * E + e
                    + mem_unit_ids (N unit ids, for the saved slots of entry_mode "slots");
    memory, features mode: mem (B, E, L, P, D) + mem_piece_mask (B, E, P);
    both: mem_mask (B, E) + rel / dist / same_turn (B, E);
    mem_texts (B lists of E strings, when present); texts, ids, videos. E = 0 when there is no memory."""
    out = dict(ids=[b["id"] for b in batch], videos=[b["video"] for b in batch], texts=[b["text"] for b in batch])
    if any("next_text" in b for b in batch):
        out["next_texts"] = [b.get("next_text", "") for b in batch]
    if "target" in batch[0]:
        out["target"], out["target_mask"] = _pad_time([b["target"] for b in batch])
    else:
        for k in ("face", "left_hand", "right_hand", "body"):
            out[k], out["target_mask"] = _pad_time([b[k] for b in batch])
    B = len(batch)
    E = max(len(b["memory"]) for b in batch)
    if any("units" in e for b in batch for e in b["memory"]):        # streams mode memory: ragged list of units
        units, entry, unit_ids = [], [], []
        emask = torch.zeros(B, E, dtype=torch.bool)
        rel = torch.zeros(B, E, dtype=torch.long)
        dist = torch.zeros(B, E, dtype=torch.long)
        same = torch.zeros(B, E, dtype=torch.bool)
        for k, b in enumerate(batch):
            for j, e in enumerate(b["memory"]):
                ids = e.get("unit_ids", [])              # pieces of a long test unit added at evaluation have none
                for n, u in enumerate(e["units"]):
                    units.append(u)
                    entry.append(k * E + j)
                    unit_ids.append(ids[n] if n < len(ids) else None)
                emask[k, j] = True
                rel[k, j], dist[k, j], same[k, j] = e["rel"], e["dist"], e["same_turn"]
        out.update(mem_units=units, mem_unit_entry=torch.tensor(entry, dtype=torch.long), mem_unit_ids=unit_ids,
                   mem_mask=emask, rel=rel, dist=dist, same_turn=same)
        if any("text" in e for b in batch for e in b["memory"]):
            out["mem_texts"] = [[e.get("text", "") for e in b["memory"]] for b in batch]
        return out
    P = max((e["pieces"].shape[1] for b in batch for e in b["memory"]), default=0)
    L, D = next(e["pieces"] for b in batch for e in b["memory"]).shape[::2] if E else (12, 768)
    mem = torch.zeros(B, E, L, P, D)
    pmask = torch.zeros(B, E, P, dtype=torch.bool)
    emask = torch.zeros(B, E, dtype=torch.bool)
    rel = torch.zeros(B, E, dtype=torch.long)
    dist = torch.zeros(B, E, dtype=torch.long)
    same = torch.zeros(B, E, dtype=torch.bool)
    for k, b in enumerate(batch):
        for j, e in enumerate(b["memory"]):
            n = e["pieces"].shape[1]
            mem[k, j, :, :n] = e["pieces"]
            pmask[k, j, :n] = True
            emask[k, j] = True
            rel[k, j], dist[k, j], same[k, j] = e["rel"], e["dist"], e["same_turn"]
    out.update(mem=mem, mem_piece_mask=pmask, mem_mask=emask, rel=rel, dist=dist, same_turn=same)
    if any("text" in e for b in batch for e in b["memory"]):
        out["mem_texts"] = [[e.get("text", "") for e in b["memory"]] for b in batch]
    return out


class LengthBatches(torch.utils.data.Sampler):
    """Fairseq-style dynamic batching (user 2026-12-15). Cost of a clip = max(video frames, target tokens), as
    fairseq's translation batching counts max(source, target) length (T5); for Qwen the sum (one_sequence). Clips are sorted by cost (equal costs in a
    random order that changes each epoch, as fairseq's ordered_indices); neighbouring clips form a batch while
    (clips + 1) x the largest cost in the batch <= max_tokens and clips < batch_size; batch order is shuffled each
    epoch (training) or fixed (evaluation). A clip longer than max_tokens forms a batch of its own (no clip is
    skipped). For memory read through SHuBERT, the memory units' frames per batch are capped too (batch_mem_frames)."""

    def __init__(self, ds, batch_size, max_tokens=None, shuffle=True, seed=0, batch_mem_frames=None, tgt_lens=None,
                 extra_lens=None, one_sequence=False, fixed_tokens=0):
        """one_sequence (Qwen, 2026-12-21): the decoder reads memory, video AND the target text in ONE sequence, so a
        clip costs memory + frames + target tokens + fixed_tokens (persistent tokens + start vector). Otherwise (T5):
        max(frames + memory, target tokens), as encoder input and decoder output are separate."""
        frames = [ds.frames(i) for i in range(len(ds))]
        if extra_lens is not None:          # memory tokens the decoder also reads (entry_mode merge): count them too
            frames = [f + e for f, e in zip(frames, extra_lens)]
        tgt = tgt_lens if tgt_lens is not None else [0] * len(ds)
        self.one_sequence = one_sequence
        if one_sequence:
            self.lengths = [f + t + fixed_tokens for f, t in zip(frames, tgt)]
        else:
            self.lengths = [max(f, t) for f, t in zip(frames, tgt)]
        mf = getattr(ds, "mem_frames", None)
        self.mem = [mf(i) for i in range(len(ds))] if (batch_mem_frames and mf) else [0] * len(ds)
        self.mem_budget = batch_mem_frames
        self.bs, self.budget, self.shuffle, self.seed, self.epoch = batch_size, max_tokens, shuffle, seed, 0
        self.batches = self._make(random.Random(seed))

    def _make(self, rng):
        idx = sorted(range(len(self.lengths)), key=lambda i: (self.lengths[i], rng.random() if self.shuffle else i))
        batches, cur, longest, mem = [], [], 0, 0
        for i in idx:
            L = max(longest, self.lengths[i])
            if cur and ((self.bs and len(cur) >= self.bs) or (self.budget and L * (len(cur) + 1) > self.budget)
                        or (self.mem_budget and mem + self.mem[i] > self.mem_budget)):
                batches.append(cur)
                cur, L, mem = [], self.lengths[i], 0
            cur.append(i)
            longest = L
            mem += self.mem[i]
        if cur:
            batches.append(cur)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def set_epoch(self, epoch):
        self.epoch = epoch
        if self.shuffle:
            self.batches = self._make(random.Random(self.seed + epoch))

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def median_turn_frames(list_path, features_csv):
    """Median length in frames of the earlier turns in a training list (each distinct turn counted once): the piece
    length of ablation 4.4 (user 2026-12-24)."""
    index = read_index(features_csv)
    seen = {}
    for line in open(list_path, encoding="utf-8"):
        if not line.strip():
            continue
        for h in json.loads(line).get("history", []):
            key = tuple(h["units"])
            if key not in seen:
                seen[key] = sum(int(index[u]["frames"]) for u in h["units"] if u in index)
    sizes = sorted(v for v in seen.values() if v > 0)
    if not sizes:
        raise ValueError(f"no earlier turns with stream files in {list_path}")
    return int(sizes[len(sizes) // 2])
