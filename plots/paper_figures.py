"""Figures of the paper (user, 2026-12-29), drawn from the saved results; no numbers are typed in here and no GPU is used.

  mentions              main paper: memory gain at the 1st / 2nd / 3rd+ mention, content words and names
                        (runs/after_ablations/2.mentions.txt)
  mention_recovery      main paper, two panels: (a) memory gain and (b) gain in word recovery at the 1st / 2nd / 3rd+
                        mention, content words and names, "Deaf" and ordinary words not counted as names
                        (runs/after_ablations/2.mentions.txt, made after 2026-12-30)
  whose_history         main paper: THREAD's memory gain with an unrelated conversation, the current signer's history,
                        the partner's history or both (units.csv of THREAD's test runs); also prints the numbers and the
                        direct comparisons for the caption
  masked_streams        main paper: memory gain when the face, body or hands of the current segment are hidden
                        (runs/after_ablations/6.gains_hide_same.txt)
  history_length        appendix: memory gain by number of earlier turns (runs/after_ablations/1.cxmi.txt)
  memory_size           appendix: development NLL by number of recent / retrieved turns (log.jsonl of the 6 runs)
  persistent_attention  appendix: where the generated words look, per decoder layer, with and without persistent
                        memory (persistent_attention_best_valid.json of the 2 runs; segments with memory only)
  persistent_training   optional: how far the 4 persistent vectors move from their start during training
                        (persistent_weights_best.json)

  python plots/paper_figures.py                        all figures -> plots/figures/*.pdf and *.png
  python plots/paper_figures.py --only mentions        one or more figures
A figure whose input files are missing is skipped with a message.
"""
import argparse
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, INK, GRID = "#257de0", "#f47230", "#00b894", "#333333", "#e3e3e3"
PURPLE, GRAY = "#8e44ad", "#8a8a8a"
COLUMN, PAGE = 3.03, 6.3                                    # ACL column and page width in inches
MAIN = "dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen_s1"
NO_PERSISTENT = "abl_no_persistent_qwen_s1"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "legend.frameon": False, "axes.edgecolor": "#8a8a8a",
    "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "ps.fonttype": 42})                 # TrueType fonts in the PDF, as conferences ask


def read_table(path, title):
    """a table printed by eval/analyses.py: {group: (mean, low, high)} under the first line containing `title`"""
    out, on = {}, False
    for line in open(path, encoding="utf-8"):
        if title in line:
            on = True
            continue
        if not on:
            continue
        m = re.match(r"\s+(.+?)\s{2,}\d+\s+(-?[\d.]+)\s+\[\s*(-?[\d.]+),\s*(-?[\d.]+)\]", line)
        if m:
            out[m.group(1).strip()] = tuple(float(x) for x in m.groups()[1:])
        elif out:
            break
    if not out:
        raise ValueError(f"no table '{title}' in {path}")
    return out


def errors(rows):
    return [[m - lo for m, lo, _ in rows], [hi - m for m, _, hi in rows]]


def best_nll(runs, name):
    """lowest development NLL of a run (the checkpoint used in the paper)"""
    with open(os.path.join(runs, name, "log.jsonl"), encoding="utf-8") as f:
        return min(json.loads(x)["valid_nll"] for x in f if x.strip())


def mentions(runs):
    p = os.path.join(runs, "after_ablations", "2.mentions.txt")
    keys, labels = ["1st mention", "2nd mention", "3rd+ mention"], ["First", "Second", "Third or later"]
    fig, ax = plt.subplots(figsize=(COLUMN, 1.95))
    for k, (name, title, color) in enumerate((("Content words", "(content words, corrected)", BLUE), ("Names", "(names, corrected)", ORANGE))):
        t = read_table(p, title)
        rows = [t[x] for x in keys]
        ax.bar([i + (k - 0.5) * 0.36 for i in range(3)], [r[0] for r in rows], 0.33, color=color, label=name,
               yerr=errors(rows), error_kw=dict(ecolor=INK, elinewidth=0.8, capsize=2, capthick=0.8))
    ax.axhline(0, color="#8a8a8a", linewidth=0.6)
    ax.set_xticks(range(3), labels)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Mention in the conversation")
    ax.set_ylabel("Memory gain (nats per word)")
    ax.legend(loc="upper left", handlelength=1, handleheight=0.9)
    return fig


def mention_recovery(runs):
    p = os.path.join(runs, "after_ablations", "2.mentions.txt")
    keys, labels = ["1st mention", "2nd mention", "3rd+ mention"], ["First", "Second", "Third or later"]
    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 1.95))
    panels = [("memory gain per word by mention number", "Memory gain (nats per word)", "(a) Reference likelihood"),
              ("word recovery by mention number", "Improvement in recovery (points)", "(b) Generated translations")]
    for ax, (table, ylabel, title) in zip(axes, panels):
        for k, (name, group, color) in enumerate((("Content words", "content words, corrected", BLUE),
                                                  ("Names", "names, corrected", ORANGE))):
            t = read_table(p, f"{table} ({group})")
            rows = [t[x] for x in keys]
            ax.bar([i + (k - 0.5) * 0.36 for i in range(3)], [r[0] for r in rows], 0.33, color=color, label=name,
                   yerr=errors(rows), error_kw=dict(ecolor=INK, elinewidth=0.8, capsize=2, capthick=0.8))
        ax.axhline(0, color="#8a8a8a", linewidth=0.6)
        ax.set_xticks(range(3), labels)
        ax.tick_params(axis="x", length=0)
        ax.set_xlabel("Mention in the conversation")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    axes[0].legend(loc="upper left", handlelength=1, handleheight=0.9, frameon=True, facecolor="white", edgecolor="none",
                   framealpha=1)
    fig.subplots_adjust(wspace=0.25)
    return fig


def whose_history(runs):
    """memory gain per word of one THREAD model given four histories; intervals over conversations as in eval/analyses.py
    gains. An unrelated conversation's likelihood is in the same units.csv (logp_swapmem)."""
    import csv
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from eval.analyses import boot_gain, load_gains
    d = os.path.join(runs, MAIN, "eval_test")
    both, own, partner = (load_gains(x) for x in (d, d + "_mem-self", d + "_mem-partner"))
    with open(os.path.join(d, "units.csv"), encoding="utf-8") as f:
        swap = {r["id"]: r["logp_swapmem"] for r in csv.DictReader(f)}
    unrelated = {i: (v, -float(swap[i]), none, w) for i, (v, _, none, w) in both.items()}
    if not set(both) == set(own) == set(partner):
        raise ValueError(f"the histories are not scored on the same segments ({len(both)}, {len(own)}, {len(partner)})")
    data = [("Unrelated conversation", unrelated, GRAY), ("Current signer only", own, PURPLE),
            ("Partner only", partner, AQUA), ("Both signers", both, INK)]
    rows = [boot_gain(x) for _, x, _ in data]
    print(f"  {len(both)} segments, memory gain in nats per word")
    for (name, _, _), (m, lo, hi, _) in zip(data, rows):
        print(f"    {name:24s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print("  direct comparisons (same segments)")
    for name, x, _ in data[:3]:
        m, lo, hi, _ = boot_gain(both, x)
        print(f"    both - {name.lower():24s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    fig, ax = plt.subplots(figsize=(COLUMN, 1.45))
    ax.axvline(0, color="#8a8a8a", linewidth=0.8)
    for y, ((_, _, color), (m, lo, hi, _)) in enumerate(zip(data, rows)):
        ax.errorbar([m], [y], xerr=[[m - lo], [hi - m]], fmt="o", color=color, markersize=5, elinewidth=1.3, capsize=2.5,
                    capthick=1.0)
    ax.set_yticks(range(4), [name for name, _, _ in data])
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.set_ylim(3.5, -0.5)                                    # first row on top
    ax.tick_params(axis="y", length=0)
    ax.grid(False, axis="y")
    ax.grid(True, axis="x")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Memory gain (nats per word)")
    return fig


def masked_streams(runs):
    p, t = os.path.join(runs, "after_ablations", "6.gains_hide_same.txt"), {}
    for line in open(p, encoding="utf-8"):                    # name, segments, NLL with, NLL without, gain [low, high]
        m = re.match(r"(\w+)\s+\d+\s+[\d.]+\s+[\d.]+\s+(-?[\d.]+)\s+\[(-?[\d.]+), (-?[\d.]+)\]", line)
        if m:
            t[m.group(1)] = tuple(float(x) for x in m.groups()[1:])
    rows = [t[k] for k in ("all_streams", "no_face", "no_body", "no_hands")]
    fig, ax = plt.subplots(figsize=(COLUMN, 1.8))
    ax.bar(range(4), [r[0] for r in rows], 0.5, color=BLUE, yerr=errors(rows),
           error_kw=dict(ecolor=INK, elinewidth=0.8, capsize=2, capthick=0.8))
    ax.set_xticks(range(4), ["None", "Face", "Body", "Hands"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Masked stream of the current segment")
    ax.set_ylabel("Memory gain (nats per word)")
    return fig


def history_length(runs):
    t = read_table(os.path.join(runs, "after_ablations", "1.cxmi.txt"), "CXMI (no memory - real)")
    keys = ["0", "1-3", "4-10", "11+"]
    rows = [t[f"earlier turns {k}"] for k in keys]
    fig, ax = plt.subplots(figsize=(COLUMN, 1.8))
    ax.bar(range(4), [r[0] for r in rows], 0.5, color=BLUE, yerr=errors(rows),
           error_kw=dict(ecolor=INK, elinewidth=0.8, capsize=2, capthick=0.8))
    ax.axhline(0, color="#8a8a8a", linewidth=0.6)
    ax.set_xticks(range(4), [k.replace("-", "\u2013") for k in keys])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Number of earlier turns")
    ax.set_ylabel("Memory gain (nats per token)")
    return fig


def memory_size(runs):
    k = "dyadic_retrieval_raw2_k{}_from2a_frozenshubert_qwen_s1"
    panels = [("Recent turns (2 retrieved)", {2: MAIN, 5: "abl_nearest5_k2_qwen_s1", 8: "abl_nearest8_k2_qwen_s1"}),
              ("Retrieved turns (2 recent)", {0: k.format(0), 2: MAIN, 5: k.format(5), 8: k.format(8)})]
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.7), sharey=True)
    for ax, (label, names) in zip(axes, panels):
        x, y = list(names), [best_nll(runs, n) for n in names.values()]
        ax.plot(x, y, color=BLUE, linewidth=1.5, marker="o", markersize=4)
        ax.plot([2], [y[x.index(2)]], marker="o", markersize=6.5, color=ORANGE, zorder=3)
        ax.annotate("THREAD", (2, y[x.index(2)]), textcoords="offset points", xytext=(6, -3), fontsize=7)
        ax.set_xticks(x)
        ax.set_xlim(-0.7, 8.7)
        ax.set_xlabel(label, fontsize=7)
    axes[0].margins(y=0.15)
    axes[0].set_ylabel("Development NLL")
    return fig


def persistent_attention(runs):
    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 2.0), sharey=True)
    for ax, title, run in ((axes[0], "With persistent memory", MAIN), (axes[1], "Without persistent memory", NO_PERSISTENT)):
        with open(os.path.join(runs, run, "persistent_attention_best_valid.json"), encoding="utf-8") as f:
            j = json.load(f)
        print(f"  {run}: {j['targets_with_memory']} segments with memory, {len(j['skipped'])} skipped")
        col = {p: i for i, p in enumerate(j["parts"])}
        rows = j["per_layer_with_memory"]
        first = [r[col["position 0"]] for r in rows]
        # without persistent memory, the first position is the first frame of the oldest remembered turn
        taken = first if run == NO_PERSISTENT else [0.0] * len(rows)
        turns = [r[col["memory"]] - t for r, t in zip(rows, taken)]
        x = range(1, len(rows) + 1)
        name = "First position (learned vector)" if run == MAIN else "First position (frame of signing)"
        ax.plot(x, first, color=ORANGE, linewidth=1.6, label=name)
        ax.plot(x, turns, color=BLUE, linewidth=1.6, linestyle="--", label="Remembered turns")
        ax.plot(x, [r[col["clip"]] for r in rows], color=AQUA, linewidth=1.6, linestyle=":", label="Current segment")
        ax.set_title(title)
        ax.set_xlabel("Decoder layer")
        ax.set_xlim(1, len(rows))
        ax.set_xticks([1] + list(range(4, len(rows) + 1, 4)))
        ax.set_ylim(0, 1)
        ax.legend(loc="upper right", handlelength=2.2)
    axes[0].set_ylabel("Share of attention")
    return fig


def persistent_training(runs):
    with open(os.path.join(runs, MAIN, "persistent_weights_best.json"), encoding="utf-8") as f:
        j = json.load(f)
    x = [0] + [e for e, _ in j["epoch_changes"]]
    y = [0.0] + [100 * c["persistent"] for _, c in j["epoch_changes"]]
    fig, ax = plt.subplots(figsize=(COLUMN, 1.8))
    ax.plot(x, y, color=BLUE, linewidth=1.5, marker="o", markersize=4)
    b = j["best_epoch"]
    ax.plot([b], [y[x.index(b)]], marker="o", markersize=6.5, color=ORANGE, zorder=3)
    ax.annotate("selected model", (b, y[x.index(b)]), textcoords="offset points", xytext=(6, -8), fontsize=7)
    ax.set_xticks(x)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Training epoch on SignDyad")
    ax.set_ylabel("Change from start (%)")
    return fig


FIGURES = dict(mentions=mentions, mention_recovery=mention_recovery, whose_history=whose_history, masked_streams=masked_streams,
               history_length=history_length, memory_size=memory_size,
               persistent_attention=persistent_attention, persistent_training=persistent_training)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="plots/figures")
    ap.add_argument("--only", nargs="+", choices=list(FIGURES), default=list(FIGURES))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    made = 0
    for i, name in enumerate(a.only, 1):
        print(f"[{i}/{len(a.only)}] {name}", flush=True)
        try:
            fig = FIGURES[name](a.runs)
        except FileNotFoundError as e:
            print(f"  skipped, file not found: {e.filename}", flush=True)
            continue
        except ValueError as e:                               # the file was made before the table existed
            print(f"  skipped, {e}: run the analysis again", flush=True)
            continue
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(a.out, f"{name}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        made += 1
        print(f"  -> {os.path.join(a.out, name)}.pdf / .png", flush=True)
    return 0 if made else 1


if __name__ == "__main__":
    sys.exit(main())
