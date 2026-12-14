"""Build datasets / loaders / the model from an experiment config (shared by train.py and eval/)."""
import torch

from model.data import DyadDataset, LengthBatches, collate, read_texts
from model.translator import Translator

DATA_DEFAULTS = dict(train=None, valid=None, test=None, features=None, memory_dir=None, mode="features",
                     max_seconds=60, valid_max_seconds=60, max_history=None, mem_texts=None, mem_texts_column=None,
                     batch_size=16, batch_frames=12000, batch_mem_frames=None, num_workers=4)


def data_cfg(cfg):
    return {**DATA_DEFAULTS, **cfg.get("data", {})}


def uses_memory(cfg):
    return cfg.get("model", {}).get("memory") is not None


def make_dataset(cfg, list_path, max_seconds=None, **kw):
    d = data_cfg(cfg)
    mem_texts = read_texts(d["mem_texts"], d["mem_texts_column"]) if d["mem_texts"] else None
    opts = dict(mode=d["mode"], max_seconds=max_seconds, max_history=d["max_history"], memory=uses_memory(cfg),
                mem_texts=mem_texts)
    opts.update(kw)                                        # e.g. memory=False, swap_memory=True, items=[...]
    return DyadDataset(list_path, d["features"], d["memory_dir"], **opts)


def make_loader(cfg, ds, shuffle, seed=0, batch_size=None):
    d = data_cfg(cfg)
    sampler = LengthBatches(ds, batch_size or d["batch_size"], d["batch_frames"], shuffle=shuffle, seed=seed,
                            batch_mem_frames=d["batch_mem_frames"])
    return torch.utils.data.DataLoader(ds, batch_sampler=sampler, collate_fn=collate, num_workers=d["num_workers"],
                                       persistent_workers=d["num_workers"] > 0)


def make_model(cfg, tokenizer=None):
    return Translator(dict(cfg.get("model", {})), tokenizer)
