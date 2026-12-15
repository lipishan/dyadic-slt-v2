"""Video encoder: SHuBERT layers -> learned layer mix -> adapter (decisions 2026-12-09 / 2026-12-11).

Two modes behind one interface (both give (batch, frames, d_model) + a mask of real frames):
  features  frozen SHuBERT: the saved (12, frames, 768) features of each clip (OpenASL, dyadic stages)
  streams   trainable SHuBERT: run SHuBERT on its per-stream inputs (face 384, left hand 384, right hand 384,
            body 14 per frame) and fine-tune it (YouTube-ASL stage only, small learning rate)
The streams mode takes each layer's output exactly as the official extraction does
(third_party/SHuBERT/features/shubert_inference.py: layer[-1] of every layer result), so the frozen features
of later stages mean the same thing as what the fine-tuned model saw.
Masks: True = real frame (SHuBERT itself wants True = padding; converted inside).
"""
import os
import sys

import torch
from torch import nn


class LayerMix(nn.Module):
    """Learned softmax-weighted sum over SHuBERT layers: (B, L, T, D) -> (B, T, D). Starts as a plain average."""

    def __init__(self, n_layers=12):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n_layers))

    def weights(self):
        return torch.softmax(self.w, dim=0)

    def forward(self, x):
        return torch.einsum("l,bltd->btd", self.weights(), x)


class Adapter(nn.Module):
    """Small trainable bridge from SHuBERT's 768 to the decoder's width."""

    def __init__(self, d_in=768, d_model=768, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_model), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_model, d_model))

    def forward(self, x):
        return self.net(x)


def shubert_load_report(model, state):
    """-> dict(loaded, missing, unused): names of model weights found in / missing from a checkpoint state."""
    own = model.state_dict()
    loaded = [k for k in own if k in state and state[k].shape == own[k].shape]
    missing = [k for k in own if k not in state or state[k].shape != own[k].shape]
    unused = [k for k in state if k not in own]
    return dict(loaded=loaded, missing=missing, unused=unused)


def load_shubert(repo, checkpoint=None, allow_missing=False):
    """SHuBERT from the official code (third_party/SHuBERT), loaded the way shubert_inference.py loads it
    (strict=False), but CHECKED: prints how many weights were loaded and stops if any model weight is missing from
    the checkpoint (it would silently stay random)."""
    path = os.path.join(repo, "fairseq")
    if path not in sys.path:
        sys.path.append(path)          # at the end: fairseq's own train.py etc. must not shadow ours
    from examples.shubert.models.shubert import SHubertModel, SHubertConfig
    model = SHubertModel(SHubertConfig())
    if checkpoint:
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = ck["model"] if "model" in ck else ck
        rep = shubert_load_report(model, state)
        print(f"SHuBERT checkpoint {os.path.basename(checkpoint)}: {len(rep['loaded'])} weights loaded, "
              f"{len(rep['missing'])} missing, {len(rep['unused'])} in the file but not used", flush=True)
        if rep["missing"] and not allow_missing:
            raise RuntimeError(f"SHuBERT weights missing from {checkpoint} (they would stay random), e.g. "
                               f"{rep['missing'][:5]}")
        model.load_state_dict(state, strict=False)
    return model


class SHuBERTStreams(nn.Module):
    """Trainable SHuBERT: per-stream inputs -> all layer outputs (B, L, T, 768)."""

    def __init__(self, shubert):
        super().__init__()
        self.shubert = shubert

    def forward(self, face, left_hand, right_hand, body, mask):
        B, T = mask.shape
        z = torch.zeros(T, 1, device=face.device)
        source = [{"face": face[b], "left_hand": left_hand[b], "right_hand": right_hand[b], "body_posture": body[b],
                   "label_face": z, "label_left_hand": z, "label_right_hand": z, "label_body_posture": z}
                  for b in range(B)]
        pad = None if bool(mask.all()) else ~mask
        r = self.shubert.extract_features(source, padding_mask=pad, kmeans_labels=None, mask=False)
        layers = torch.stack([lr[-1] for lr in r["layer_results"]], dim=0)     # (L, T, B, D)
        return layers.permute(2, 0, 1, 3)                                         # (B, L, T, D)


class VideoEncoder(nn.Module):
    """mode 'features': forward(features=(B, L, T, 768), mask) ; mode 'streams': forward(face=..., left_hand=...,
    right_hand=..., body=..., mask). Returns (B, T, d_model) and the mask."""

    def __init__(self, mode="features", d_model=768, n_layers=12, dropout=0.1, shubert=None, streams_module=None):
        super().__init__()
        assert mode in ("features", "streams")
        if mode == "streams" and shubert is None and streams_module is None:
            raise ValueError("streams mode needs a SHuBERT model (load_shubert)")
        self.mode = mode
        self.streams = (streams_module or SHuBERTStreams(shubert)) if mode == "streams" else None
        self.mix = LayerMix(n_layers)
        self.adapter = Adapter(768, d_model, dropout)

    def forward(self, mask, features=None, face=None, left_hand=None, right_hand=None, body=None):
        if self.mode == "streams":
            features = self.streams(face, left_hand, right_hand, body, mask)
        x = self.adapter(self.mix(features))
        return x * mask.unsqueeze(-1).to(x.dtype), mask
