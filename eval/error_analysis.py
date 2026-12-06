"""Where each model fails (issue #9): rare and clinical words, drug names, numbers, clip length, accents.

Run (no GPU needed; it only reads saved predictions):

    uv run python -m eval.error_analysis --train-counts eval/results/error-analysis/train_word_counts.tsv.gz

Reads:
    - common/test_set.csv (the references, domains, accents and durations);
    - eval/results/<run>/predictions.csv for the six runs listed in MODELS;
    - train_word_counts.tsv.gz: how often each normalized word appears in the train transcripts
      (one "word<TAB>count" line per word, gzipped).
Writes, into eval/results/error-analysis/:
    - summary.json: every number below;
    - tables.md: three markdown tables (words recovered, WER by clip length, WER by accent), also printed;
    - examples.md: six clips with a drug name or number, with every model's output.

Place in the pipeline: runs after every model has been scored by common/score.py. Text is cleaned with
common.score.normalize, so its numbers agree with scores.json. report/figures/make_figures.py draws a
figure from summary.json.

Main measure, "word recall": a reference word counts as recovered when jiwer's word alignment marks it
as a hit, meaning the right word in the right place. Recall per word group shows *which* words a model
loses, which a single WER number cannot.
"""

import argparse
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import jiwer

from common.score import MIN_ACCENT_CLIPS, TEST_SET, normalize

RESULTS = Path("eval/results")
OUT = RESULTS / "error-analysis"
MODELS = {  # label -> run folder
    "M1 RNN (greedy)": "m1-bilstm4-h512-sub-specaug",
    "M1 RNN + word LM": "m1-bilstm4-h512-lm4",
    "M2 wav2vec2 fine-tuned": "m2-wav2vec2-base-960h-keephead-nounk",
    "M3 Whisper-small zero-shot": "m3-whisper-small-zeroshot-fallback",
    "M3 Whisper-small fine-tuned": "m3-whisper-small-afrispeech",
    "M4 Whisper-small LoRA r32": "m4-whisper-small-lora-r32",
}
# (name, low, high), both ends included; high None means no upper limit
FREQ_BANDS = [("unseen in train (0)", 0, 0), ("rare (1-4)", 1, 4), ("uncommon (5-99)", 5, 99), ("common (100+)", 100, None)]
DURATION_BANDS = [("under 5 s", 0, 5), ("5-10 s", 5, 10), ("10-20 s", 10, 20), ("over 20 s", 20, 1e9)]
# Drug-name endings (INN stems) plus common names in AfriSpeech's clinical text; matched on whole words.
DRUG_RE = re.compile(r"^(?:\w+(?:olol|pril|sartan|statin|mycin|cillin|floxacin|azole|oxetine|azepam|dipine|parin|"
                     r"tidine|prazole|vir|mab|platin|xaban|gliptin|lukast|semide|thiazide|olone|asone|profen)|"
                     r"lopressor|digoxin|lasix|aspirin|paracetamol|acetaminophen|insulin|morphine|heparin|warfarin|"
                     r"metformin|coumadin|tylenol|ibuprofen|amoxicillin|ceftriaxone|vancomycin|furosemide|"
                     r"prednisone|dexamethasone|hydrocortisone|albuterol|nitroglycerin|amiodarone|diltiazem|"
                     r"potassium|magnesium|fentanyl|narcan|ativan|haldol|zofran|protonix|plavix|lipitor)$")
NOT_DRUGS = {"april"}  # matches the -pril stem


def is_drug(word: str) -> bool:
    """Return True if a normalized word looks like a drug name.

    A word is a drug when it ends in a standard drug-name stem (for example -olol for beta blockers,
    -pril for ACE inhibitors) or is one of the listed common names, and is not in NOT_DRUGS ("april"
    ends in -pril but is a month). A regex is used instead of a drug dictionary because it is short,
    needs no download, and catches drugs we did not think to list.
    """
    return bool(DRUG_RE.match(word)) and word not in NOT_DRUGS


def word_hits(ref: str, hyp: str) -> list[bool]:
    """For each word of the reference, say whether the model recovered it.

    Steps:
      1. Start with every reference word marked as missed. An empty reference gives an empty list.
      2. Align the reference and hypothesis word by word with jiwer (the same alignment WER uses). An
         empty hypothesis is replaced by "<empty>", because jiwer refuses empty strings; that token never
         matches a real word, so every reference word stays missed.
      3. Mark the reference words inside every "equal" chunk of the alignment as hits.

    Args:
        ref: normalized reference transcript.
        hyp: normalized model output.

    Returns:
        One bool per reference word, True when it was recovered in the right place.
    """
    ref_words = ref.split()
    hits = [False] * len(ref_words)
    if not ref_words:
        return hits
    out = jiwer.process_words(ref, hyp if hyp.strip() else "<empty>")
    for chunk in out.alignments[0]:
        if chunk.type == "equal":
            for i in range(chunk.ref_start_idx, chunk.ref_end_idx):
                hits[i] = True
    return hits


def band(n: float, bands: list[tuple]) -> str:
    """Return the name of the first band (name, low, high) with low <= n <= high (high None: no limit)."""
    for name, lo, hi in bands:
        if n >= lo and (hi is None or n <= hi):
            return name
    raise ValueError(f"{n} is in none of the bands")


def load_counts(path: Path) -> Counter:
    """Read the gzipped "word<TAB>count" file into a Counter; words never seen in train count as 0."""
    counts = Counter()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            word, count = line.rstrip("\n").split("\t")
            counts[word] = int(count)
    return counts


def load_predictions(run: str) -> dict[str, str]:
    """Read eval/results/<run>/predictions.csv and return audio_id -> normalized hypothesis."""
    with open(RESULTS / run / "predictions.csv", newline="", encoding="utf-8") as f:
        return {r["audio_id"]: normalize(r["hypothesis"] or "") for r in csv.DictReader(f)}


def rate(hit: int, total: int) -> float | None:
    """hit / total rounded to 4 decimals, or None when there are no words in the group."""
    return round(hit / total, 4) if total else None


def analyse(rows: list[dict], preds: dict[str, dict[str, str]], counts: Counter) -> dict:
    """Compute word recall by word group and WER by clip length, for every model.

    For each model and each test clip:
      1. Put the clip in a duration band and keep its reference and hypothesis for that band's WER.
      2. For each reference word, find whether it was recovered (word_hits) and add it to every group
         it belongs to: "all words"; its training-frequency band; "numbers" if it has a digit; "drug
         names" if is_drug says so; "rare words in clinical clips" if the clip is clinical and the word
         appeared fewer than 5 times in train.
    The training frequency tells us whether a model fails on words it rarely or never heard in training,
    which is the main question of the error analysis.

    Args:
        rows: the test set, as read from common/test_set.csv.
        preds: model label -> (audio_id -> normalized hypothesis).
        counts: training word counts.

    Returns:
        {"n_clips": int, "models": {label: {"word_recall": {group: {"recall", "n"}},
                                            "wer_by_duration": {band: {"wer", "n"}}}}}
        WER per duration band is corpus-level, like common/score.py.
    """
    summary = {"n_clips": len(rows), "models": {}}
    for label, hyps in preds.items():
        tally = defaultdict(lambda: [0, 0])  # group -> [hits, total]
        dur_refs, dur_hyps = defaultdict(list), defaultdict(list)
        for r in rows:
            ref = normalize(r["transcript"])
            hyp = hyps[r["audio_id"]]
            d = band(float(r["duration"]), DURATION_BANDS)
            dur_refs[d].append(ref)
            dur_hyps[d].append(hyp)
            for w, h in zip(ref.split(), word_hits(ref, hyp)):
                keys = ["all words", f"freq: {band(counts[w], FREQ_BANDS)}"]
                if any(ch.isdigit() for ch in w):
                    keys.append("numbers")
                if is_drug(w):
                    keys.append("drug names")
                if r["domain"] == "clinical" and counts[w] < 5:
                    keys.append("rare words in clinical clips")
                for k in keys:
                    tally[k][0] += h
                    tally[k][1] += 1
        word_recall = {}
        for group, (hit, total) in sorted(tally.items()):
            word_recall[group] = {"recall": rate(hit, total), "n": total}
        wer_by_duration = {}
        for d, _, _ in DURATION_BANDS:
            if dur_refs[d]:  # skip a band with no clips
                wer = round(jiwer.wer(dur_refs[d], dur_hyps[d]), 4)
                wer_by_duration[d] = {"wer": wer, "n": len(dur_refs[d])}
        summary["models"][label] = {"word_recall": word_recall, "wer_by_duration": wer_by_duration}
    return summary


def examples(rows: list[dict], preds: dict[str, dict[str, str]], k: int = 6) -> list[dict]:
    """Pick k example clips for examples.md: where fine-tuned Whisper beats the RNN most.

    Steps:
      1. Keep clips of at most 25 words whose reference has a drug name or a number (short enough to
         read in the report, and about the words the analysis is about).
      2. Score each clip by (words fine-tuned Whisper recovered) minus (words the greedy RNN recovered).
      3. Sort by that gap, largest first (ties keep test-set order), and return the top k.

    Returns:
        One dict per clip: audio_id, domain, accent, the raw reference, and each model's normalized output.
    """
    best, rnn = "M3 Whisper-small fine-tuned", "M1 RNN (greedy)"
    picked = []
    for r in rows:
        ref = normalize(r["transcript"])
        words = ref.split()
        has_drug = any(is_drug(w) for w in words)
        has_number = any(ch.isdigit() for ch in ref)
        if not (has_drug or has_number) or len(words) > 25:
            continue
        whisper_hits = sum(word_hits(ref, preds[best][r["audio_id"]]))
        rnn_hits = sum(word_hits(ref, preds[rnn][r["audio_id"]]))
        picked.append((whisper_hits - rnn_hits, r))
    picked.sort(key=lambda pair: pair[0], reverse=True)  # largest gap first; Python's sort keeps ties in order
    chosen = []
    for _, r in picked[:k]:
        example = {"audio_id": r["audio_id"], "domain": r["domain"], "accent": r["accent"], "reference": r["transcript"]}
        for label in preds:
            example[label] = preds[label][r["audio_id"]]  # each model's output for this clip
        chosen.append(example)
    return chosen


def accents(rows: list[dict], preds: dict[str, dict[str, str]]) -> dict:
    """Corpus-level WER per accent for every model, for accents with at least MIN_ACCENT_CLIPS (30) clips.

    The same 30-clip cut-off as common/score.py: an accent with only a few clips gives a WER that swings
    with one bad clip, so it is left out rather than over-read.

    Returns:
        {accent: {"n": number of clips, label: WER, ...}}, accents in alphabetical order.
    """
    by = defaultdict(list)
    for r in rows:
        by[r["accent"]].append(r)
    out = {}
    for acc, rs in sorted(by.items()):
        if len(rs) < MIN_ACCENT_CLIPS:
            continue
        refs = [normalize(r["transcript"]) for r in rs]
        out[acc] = {"n": len(rs)}
        for label in preds:
            hyps = [preds[label][r["audio_id"]] for r in rs]  # this model's output for each clip, in the same order
            out[acc][label] = round(jiwer.wer(refs, hyps), 4)
    return out


def tables(summary: dict, labels: list[str]) -> list[str]:
    """Format the summary as three markdown tables, one column per model, and return their lines.

    1. Words recovered (recall as a percentage, "-" for an empty group) per word group.
    2. WER per clip-length band.
    3. WER per accent with 30+ clips.
    The "n" column is the group's word or clip count, taken from the first model (it is the same for all).
    """
    keys = ["all words", "freq: common (100+)", "freq: uncommon (5-99)", "freq: rare (1-4)", "freq: unseen in train (0)",
            "rare words in clinical clips", "drug names", "numbers"]
    models = summary["models"]
    recall = ["| Words recovered | n | " + " | ".join(labels) + " |", "|---|---:|" + "---:|" * len(labels)]
    for k in keys:
        n = models[labels[0]]["word_recall"].get(k, {}).get("n", 0)
        cells = [models[m]["word_recall"].get(k, {}).get("recall") for m in labels]
        recall.append(f"| {k} | {n} | " + " | ".join("-" if c is None else f"{c:.0%}" for c in cells) + " |")
    dur = ["| WER by clip length | n | " + " | ".join(labels) + " |", "|---|---:|" + "---:|" * len(labels)]
    for d, *_ in DURATION_BANDS:
        n = models[labels[0]]["wer_by_duration"].get(d, {}).get("n", 0)
        dur.append(f"| {d} | {n} | " + " | ".join(f"{models[m]['wer_by_duration'][d]['wer']:.3f}" for m in labels) + " |")
    acc = ["| Accent (30+ clips) | n | " + " | ".join(labels) + " |", "|---|---:|" + "---:|" * len(labels)]
    for a, v in summary["accents_30plus"].items():
        acc.append(f"| {a} | {v['n']} | " + " | ".join(f"{v[m]:.3f}" for m in labels) + " |")
    return recall + [""] + dur + [""] + acc


def main() -> None:
    """Load everything, run the analysis, and write summary.json, examples.md and tables.md.

    --train-counts points at the training word-count file (default: the committed one in
    eval/results/error-analysis/). The tables are also printed, so stdout.log holds them as proof.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-counts", type=Path, default=OUT / "train_word_counts.tsv.gz")
    args = ap.parse_args()
    with open(TEST_SET, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    counts = load_counts(args.train_counts)
    preds = {label: load_predictions(run) for label, run in MODELS.items()}
    summary = analyse(rows, preds, counts)
    summary["accents_30plus"] = accents(rows, preds)
    summary["runs"] = MODELS
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    lines = ["# Examples: clips with a drug name or a number, largest gap between fine-tuned Whisper and the RNN", ""]
    for e in examples(rows, preds):
        lines += [f"## {e['domain']}, {e['accent']} (`{e['audio_id']}`)", "", f"- **Reference:** {e['reference']}"]
        lines += [f"- **{label}:** {e[label]}" for label in preds] + [""]
    (OUT / "examples.md").write_text("\n".join(lines))

    table_lines = tables(summary, list(preds))
    (OUT / "tables.md").write_text("\n".join(table_lines) + "\n")
    print("\n".join(table_lines))


if __name__ == "__main__":
    main()
