"""eval/text_ceiling.py (T1, 2026-12-18): batched scoring equals scoring alone and a direct computation; end to end."""
import csv
import json
import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
from helpers_model import config, tokenizer  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from transformers import AutoConfig, AutoModelForCausalLM
    d = tmp_path_factory.mktemp("lm")
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(AutoConfig.for_model("qwen3", **config("qwen")["decoder_random_init"]))
    m.save_pretrained(d)
    tokenizer("qwen").save_pretrained(d)
    return str(d)


def test_batched_scores_equal_alone_and_direct(tiny):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from eval.text_ceiling import score
    tok, m = AutoTokenizer.from_pretrained(tiny), AutoModelForCausalLM.from_pretrained(tiny).eval()
    prompts = ["hello world we are", "\n", "my name alex thank you yes no the news"]
    targets = ["signing today", "good news", "hello"]
    batch, nt = score(m, tok, prompts, targets, torch.device("cpu"))
    for p, t, b, n in zip(prompts, targets, batch, nt):
        alone, n1 = score(m, tok, [p], [t], torch.device("cpu"))
        assert abs(alone[0] - b) < 1e-4 and n1[0] == n
        pi = tok(p, add_special_tokens=False).input_ids or [tok.eos_token_id]
        ti = tok(" " + t, add_special_tokens=False).input_ids
        ids = torch.tensor([pi + ti])
        lp = torch.log_softmax(m(input_ids=ids).logits[0, :-1].float(), -1)
        direct = -sum(float(lp[len(pi) - 1 + j, ti[j]]) for j in range(len(ti)))
        assert abs(direct - b) < 1e-4


def test_end_to_end_writes_rows_and_summary(tiny, tmp_path, capsys):
    from eval import text_ceiling
    units = [dict(id=f"V{v}__{k}", text=t) for v in range(3) for k, t in
             enumerate(["hello world", "we are signing", "the news is good", "my name alex"])]
    with open(tmp_path / "units.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text"])
        w.writeheader()
        w.writerows(units)
    with open(tmp_path / "list.jsonl", "w") as f:
        for v in range(3):
            for k in range(4):
                hist = [dict(units=[f"V{v}__{j}"], rel="self", dist=k - j) for j in range(k - 1, -1, -1)]
                f.write(json.dumps(dict(id=f"V{v}__{k}", video=f"V{v}", text=units[v * 4 + k]["text"],
                                        history=hist)) + "\n")
    out = tmp_path / "res.csv"
    text_ceiling.main(["--list", str(tmp_path / "list.jsonl"), "--units", str(tmp_path / "units.csv"),
                       "--model", tiny, "--ks", "1", "2", "--batch_size", "3", "--out", str(out)])
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 12 and {"none", "own_1", "other_1", "own_2", "other_2"} <= set(rows[0])
    first = [r for r in rows if r["n_hist"] == "0"]
    assert all(abs(float(r["own_1"]) - float(r["none"])) < 1e-5 for r in first)    # no history -> same as none
    summ = json.load(open(tmp_path / "res.json"))
    assert {"own_1_vs_none", "own_2_vs_other_2"} <= set(summ)
    assert "RESULT" in capsys.readouterr().out


def test_context_is_oldest_first_and_k_nearest():
    from eval.text_ceiling import context_text
    hist = [dict(units=["c"]), dict(units=["b"]), dict(units=["a"])]               # nearest first
    assert context_text(hist, {"a": "A", "b": "B", "c": "C"}, 2) == ["B", "C"]
