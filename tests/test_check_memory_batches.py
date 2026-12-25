"""GPU memory check (train.py --check_memory): the batch with the most earlier video in total is tested too
(2026-12-25), since retrieval and the summary cores read every earlier turn, not only the kept ones."""
from types import SimpleNamespace

import train


class FakeDS:
    memory = True

    def __init__(self, tot):
        self.tot = tot

    def __len__(self):
        return len(self.tot)

    def mem_frames(self, i):
        return self.tot[i]


def sampler(batches, lengths, mem=None):
    return SimpleNamespace(batch_sampler=SimpleNamespace(batches=batches, lengths=lengths, mem_budget=mem is not None,
                                                        mem=mem))


def test_most_earlier_frames_batch_added():
    # batch [2, 3] is not the largest, not the longest clip, not the most kept memory, but has the most earlier video
    loader = sampler([[0, 1], [2, 3], [4]], [10, 10, 1, 1, 50], mem=[100, 100, 1, 1, 5])
    out = dict(train.heaviest_batches(FakeDS([5, 5, 9000, 9000, 0]), loader))
    assert out["most earlier frames, all turns"] == [2, 3]
    assert out["most memory frames"] == [0, 1]


def test_no_memory_no_extra_batch():
    loader = sampler([[0, 1], [2]], [10, 10, 30])
    ds = FakeDS([0, 0, 0])
    ds.memory = False
    assert "most earlier frames, all turns" not in dict(train.heaviest_batches(ds, loader))
