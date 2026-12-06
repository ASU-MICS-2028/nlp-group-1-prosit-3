"""Draw the two report figures from the committed result files.

Run (matplotlib is not a project dependency, so uv adds it just for this command):

    uv run --with matplotlib python report/figures/make_figures.py

Reads: eval/results/<run>/scores.json for six runs, and eval/results/error-analysis/summary.json.
Writes, next to this file: wer_by_model.pdf/.png and words_by_frequency.pdf/.png (PDF for the
LaTeX report, PNG for slides).

Place in the pipeline: the last step. It runs after common/score.py and eval/error_analysis.py and
only reads their saved outputs, so the figures always match the committed numbers.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only; no window, so it also works on a server
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RES = ROOT / "eval" / "results"

INK, MUTED, GRID = "#1A1410", "#5E4E40", "#E6DED2"
BASE, PICK = "#C9B48A", "#7A4A2A"  # neutral bars, recommended model in deck brown
SERIES = ["#8E4B9E", "#B5541E", "#0E7A4F", "#2F6DB0"]  # validated: validate_palette.js, light

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
})

RUNS = [  # (label, results dir), worst to best
    ("RNN greedy (M1)", "m1-bilstm4-h512-sub-specaug"),
    ("wav2vec2 tuned (M2)", "m2-wav2vec2-base-960h-keephead-nounk"),
    ("Whisper zero-shot (M3)", "m3-whisper-small-zeroshot-fallback"),
    ("RNN + word LM (M1)", "m1-bilstm4-h512-lm4"),
    ("Whisper LoRA (M4)", "m4-whisper-small-lora-r32"),
    ("Whisper fine-tuned (M3)", "m3-whisper-small-afrispeech"),
]
RECOMMENDED = "m3-whisper-small-afrispeech"

# (summary.json word group, x-axis label) and (summary.json model label, legend label)
BANDS = [("freq: common (100+)", "common\n100+"), ("freq: uncommon (5-99)", "uncommon\n5-99"),
         ("freq: rare (1-4)", "rare\n1-4"), ("freq: unseen in train (0)", "never seen\n0")]
LINES = [("M1 RNN (greedy)", "RNN greedy"), ("M1 RNN + word LM", "RNN + LM"),
         ("M2 wav2vec2 fine-tuned", "wav2vec2"), ("M3 Whisper-small fine-tuned", "Whisper fine-tuned")]


def wer_by_model():
    """Horizontal bar chart of overall test WER per model, best model on top.

    Reads each run's overall WER from scores.json, sorts the bars from worst (bottom) to best (top),
    colours the recommended model brown and the others neutral, and writes the value at the end of each
    bar. The x-axis starts at 0 so bar lengths are honest, with 18% extra room for the value labels.
    """
    wers = [json.loads((RES / d / "scores.json").read_text())["overall"]["wer"] for _, d in RUNS]
    order = sorted(range(len(RUNS)), key=lambda i: -wers[i])  # best ends on top
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for y, i in enumerate(order):
        colour = PICK if RUNS[i][1] == RECOMMENDED else BASE
        ax.barh(y, wers[i], height=0.6, color=colour)
        ax.text(wers[i] + 0.008, y, f"{wers[i]:.3f}", va="center", color=INK, fontsize=8)
    ax.set_yticks(range(len(order)), [RUNS[i][0] for i in order])
    ax.set_xlabel("WER, 1,000 test clips (lower is better)")
    ax.set_xlim(0, max(wers) * 1.18)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    save(fig, "wer_by_model")


def words_by_frequency():
    """Line chart: percentage of reference words recovered, by how often the word appears in training.

    One line per model in LINES, one point per frequency band in BANDS (common to never seen), read from
    the error analysis's summary.json. It shows that the gap between models grows as words get rarer.
    """
    models = json.loads((RES / "error-analysis" / "summary.json").read_text())["models"]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    x = range(len(BANDS))
    for (key, label), colour in zip(LINES, SERIES):
        ys = [100 * models[key]["word_recall"][b]["recall"] for b, _ in BANDS]
        ax.plot(x, ys, color=colour, linewidth=2, marker="o", markersize=4, label=label)
    ax.set_xticks(list(x), [t for _, t in BANDS])
    ax.set_xlabel("Times the word appears in training transcripts")
    ax.set_ylabel("Words recovered (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    save(fig, "words_by_frequency")


def save(fig, name):
    """Save the figure as <name>.pdf and <name>.png (200 dpi) next to this file, then close it."""
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    wer_by_model()
    words_by_frequency()
