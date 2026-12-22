"""Shared history-only ranking for live SHuBERT and cached features."""
import torch


def windows(x, w):
    # Preserve the baseline's final window, which includes the remainder.
    n = max(1, len(x) // w)
    sizes = [w] * (n - 1) + [len(x) - w * (n - 1)]
    m = torch.stack([c.mean(0) for c in torch.split(x, sizes)])
    return m / (m.norm(dim=-1, keepdim=True) + 1e-8)


@torch.no_grad()
def rank_history(query, entries, roles, near, older, window, center=True, interaction=False):
    """Return older entry IDs in score order. Entries map IDs to lists of unit tensors."""
    means = {}
    if center:
        for role in (0, 1):
            units = [x.mean(0) for e in near + older if roles[e] == role for x in entries[e]]
            if units:
                means[role] = torch.stack(units).mean(0)

    def encode(x, role):
        if role in means:
            x = x - means[role]
        return windows(x, window or len(x))

    queries = [encode(query, 0)]
    if interaction:
        for role in (0, 1):
            e = next((i for i in near if roles[i] == role), None)
            if e is not None:
                queries.append(encode(torch.cat(entries[e]), role))
    scores = []
    for e in older:
        key = encode(torch.cat(entries[e]), roles[e])
        scores.append(torch.stack([(q @ key.T).max() for q in queries]))
    scores = torch.stack(scores)
    if len(queries) == 1:
        combined = scores[:, 0]
    else:
        # Equalize score scales across candidates. Constant queries contribute zero.
        z = (scores - scores.mean(0)) / scores.std(0, unbiased=False).clamp_min(1e-6)
        combined = (2 * z[:, 0] + z[:, 1:].sum(1)) / (len(queries) + 1)
    return [older[j] for j in combined.argsort(descending=True, stable=True).tolist()]
