"""Loader: one training example = the target clip (all frames) + its memory (earlier turns, compressed pieces).

Reads
  lists/*.jsonl                    one target per line (data/build_lists.py): id, text, history (nearest first;
                                   each entry: units, rel self/partner, dist, same_turn)
  shubert/features.csv             id, frames, file  -> the target's SHuBERT features (12, T, 768)
  memory_k16/ID.npz                each memory unit's 16 pieces (features/compress_memory.py)
Gives per example: target (12, T, 768), and per memory entry (one per earlier turn) the pieces of its units joined
in time order (12, P, 768), rel (0 self, 1 partner), dist, same_turn.

Options
  max_seconds   training cap on target length (decision 2026-12-12: 60 s); longer targets are skipped as targets
                (they stay in other targets' memory)
  bank_cap      load only the nearest N memory entries. Normally leave unset: the compressed state must see the
                whole conversation; the bank cap is applied in model/memory.py (Memory(bank_cap=...))
  memory        False -> no memory at all (the no-memory baseline)
  swap_memory   True -> each target gets the memory of a target from ANOTHER conversation (test-time shuffled-memory
                check; decision 2026-12-11)
"""
import csv
import json
import os
import random

import numpy as np
import torch


def read_features(features_csv):
    base = os.path.dirname(os.path.abspath(features_csv))
    return {r["id"]: os.path.join(base, r["file"]) for r in csv.DictReader(open(features_csv, encoding="utf-8"))}


class DyadDataset(torch.utils.data.Dataset):
    def __init__(self, list_path, features_csv, memory_dir=None, max_seconds=None, bank_cap=None, memory=True,
                 swap_memory=False, seed=0):
        self.feats = read_features(features_csv)
        self.memory_dir, self.bank_cap, self.memory = memory_dir, bank_cap, memory
        rows = [json.loads(l) for l in open(list_path, encoding="utf-8") if l.strip()]
        self.skipped = {"no features": 0, "too long": 0}
        self.items = []
        for r in rows:
            if r["id"] not in self.feats:
                self.skipped["no features"] += 1
            elif max_seconds and float(r["end"]) - float(r["start"]) > max_seconds:
                self.skipped["too long"] += 1
            else:
                self.items.append(r)
        if swap_memory:
            rng = random.Random(seed)
            original = [(r["video"], r["history"]) for r in self.items if r["history"]]   # pick from the originals
            for r in self.items:
                others = [h for v, h in original if v != r["video"]]
                if others:
                    r["history"] = rng.choice(others)
                    r["memory_from"] = "swapped"

    def __len__(self):
        return len(self.items)

    def _pieces(self, unit_ids):
        parts = []
        for u in unit_ids:
            p = os.path.join(self.memory_dir, f"{u}.npz")
            if os.path.exists(p):
                parts.append(np.load(p)["pieces"])
        return np.concatenate(parts, axis=1) if parts else None

    def __getitem__(self, i):
        r = self.items[i]
        target = torch.from_numpy(np.load(self.feats[r["id"]]).astype(np.float32))
        entries = []
        if self.memory and self.memory_dir:
            hist = r["history"][: self.bank_cap] if self.bank_cap else r["history"]
            for h in hist:
                p = self._pieces(h["units"])
                if p is not None:
                    entries.append(dict(pieces=torch.from_numpy(p.astype(np.float32)), rel=int(h["rel"] == "partner"),
                                        dist=int(h["dist"]), same_turn=bool(h.get("same_turn"))))
        return dict(id=r["id"], video=r["video"], text=r["text"], target=target, memory=entries)


def collate(batch):
    """-> dict: target (B, L, T, D) + target_mask (B, T); mem (B, E, L, P, D) + mem_piece_mask (B, E, P) +
    mem_mask (B, E) + rel / dist / same_turn (B, E); texts, ids. E = 0 when there is no memory."""
    B = len(batch)
    L, _, D = batch[0]["target"].shape
    T = max(b["target"].shape[1] for b in batch)
    target = torch.zeros(B, L, T, D)
    tmask = torch.zeros(B, T, dtype=torch.bool)
    for k, b in enumerate(batch):
        n = b["target"].shape[1]
        target[k, :, :n] = b["target"]
        tmask[k, :n] = True
    E = max(len(b["memory"]) for b in batch)
    P = max((e["pieces"].shape[1] for b in batch for e in b["memory"]), default=0)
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
    return dict(ids=[b["id"] for b in batch], texts=[b["text"] for b in batch], target=target, target_mask=tmask,
                mem=mem, mem_piece_mask=pmask, mem_mask=emask, rel=rel, dist=dist, same_turn=same)
