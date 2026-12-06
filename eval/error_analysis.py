"""Where each model fails (issue #9): rare and clinical words, drug names, numbers, clip length, accents.

    uv run python -m eval.error_analysis --train-counts eval/results/error-analysis/train_word_counts.tsv.gz

Reads every model's eval/results/<run>/predictions.csv and common/test_set.csv; writes
eval/results/error-analysis/{summary.json,README.md,examples.md}. Text is cleaned with common.score.normalize,
so the numbers agree with scores.json. A reference word counts as "recovered" when the word alignment
(jiwer) marks it as a hit: right word, right place.
"""

import argparse
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import jiwer

from common.score import TEST_SET, normalize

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
    return bool(DRUG_RE.match(word)) and word not in NOT_DRUGS


def word_hits(ref: str, hyp: str) -> list[bool]:
    """For each word of the (normalized) reference, whether the alignment counts it as recovered."""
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


def band(n: int, bands) -> str:
    return next(name for name, lo, hi in bands if n >= lo and (hi is None or n <= hi))


def load_counts(path: Path) -> Counter:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return Counter({w: int(c) for w, c in (line.rstrip("\n").split("\t") for line in f)})


def load_predictions(run: str) -> dict[str, str]:
    with open(RESULTS / run / "predictions.csv", newline="", encoding="utf-8") as f:
        return {r["audio_id"]: normalize(r["hypothesis"] or "") for r in csv.DictReader(f)}


def rate(hit: int, total: int) -> float | None:
    return round(hit / total, 4) if total else None


def analyse(rows: list[dict], preds: dict[str, dict[str, str]], counts: Counter) -> dict:
    summary = {"n_clips": len(rows), "models": {}}
    for label, hyps in preds.items():
        tally = defaultdict(lambda: [0, 0])  # key -> [hits, total]
        dur_refs, dur_hyps = defaultdict(list), defaultdict(list)
        for r in rows:
            ref, hyp = normalize(r["transcript"]), hyps[r["audio_id"]]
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
        summary["models"][label] = {
            "word_recall": {k: {"recall": rate(*v), "n": v[1]} for k, v in sorted(tally.items())},
            "wer_by_duration": {d: {"wer": round(jiwer.wer(dur_refs[d], dur_hyps[d]), 4), "n": len(dur_refs[d])}
                                for d, *_ in DURATION_BANDS if dur_refs[d]},
        }
    return summary


def examples(rows: list[dict], preds: dict[str, dict[str, str]], k: int = 6) -> list[dict]:
    """Clips with a drug name or a number, where fine-tuned Whisper and the RNN differ most."""
    best, rnn = "M3 Whisper-small fine-tuned", "M1 RNN (greedy)"
    picked = []
    for r in rows:
        ref = normalize(r["transcript"])
        words = ref.split()
        if not (any(is_drug(w) for w in words) or any(ch.isdigit() for ch in ref)) or len(words) > 25:
            continue
        gap = sum(word_hits(ref, preds[best][r["audio_id"]])) - sum(word_hits(ref, preds[rnn][r["audio_id"]]))
        picked.append((gap, r))
    picked.sort(key=lambda t: -t[0])
    return [{"audio_id": r["audio_id"], "domain": r["domain"], "accent": r["accent"], "reference": r["transcript"],
             **{label: preds[label][r["audio_id"]] for label in preds}} for _, r in picked[:k]]


def accents(rows: list[dict], preds: dict[str, dict[str, str]], min_clips: int = 30) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r["accent"]].append(r)
    out = {}
    for acc, rs in sorted(by.items()):
        if len(rs) < min_clips:
            continue
        refs = [normalize(r["transcript"]) for r in rs]
        out[acc] = {"n": len(rs), **{label: round(jiwer.wer(refs, [preds[label][r["audio_id"]] for r in rs]), 4)
                                     for label in preds}}
    return out


def main() -> None:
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
    ex = examples(rows, preds)
    lines = ["# Examples: clips with a drug name or a number, largest gap between fine-tuned Whisper and the RNN", ""]
    for e in ex:
        lines += [f"## {e['domain']}, {e['accent']} (`{e['audio_id']}`)", "", f"- **Reference:** {e['reference']}"]
        lines += [f"- **{label}:** {e[label]}" for label in preds] + [""]
    (OUT / "examples.md").write_text("\n".join(lines))
    labels = list(preds)
    keys = ["all words", "freq: common (100+)", "freq: uncommon (5-99)", "freq: rare (1-4)", "freq: unseen in train (0)",
            "rare words in clinical clips", "drug names", "numbers"]
    table = ["| Words recovered | n | " + " | ".join(labels) + " |", "|---|---:|" + "---:|" * len(labels)]
    for k in keys:
        n = summary["models"][labels[0]]["word_recall"].get(k, {}).get("n", 0)
        cells = [summary["models"][m]["word_recall"].get(k, {}).get("recall") for m in labels]
        table.append(f"| {k} | {n} | " + " | ".join("-" if c is None else f"{c:.0%}" for c in cells) + " |")
    dur = ["| WER by clip length | n | " + " | ".join(labels) + " |", "|---|---:|" + "---:|" * len(labels)]
    for d, *_ in DURATION_BANDS:
        n = summary["models"][labels[0]]["wer_by_duration"].get(d, {}).get("n", 0)
        dur.append(f"| {d} | {n} | " + " | ".join(f"{summary['models'][m]['wer_by_duration'][d]['wer']:.3f}"
                                                 for m in labels) + " |")
    acc = ["| Accent (30+ clips) | n | " + " | ".join(labels) + " |", "|---|---:|" + "---:|" * len(labels)]
    for a, v in summary["accents_30plus"].items():
        acc.append(f"| {a} | {v['n']} | " + " | ".join(f"{v[m]:.3f}" for m in labels) + " |")
    (OUT / "tables.md").write_text("\n".join(table + [""] + dur + [""] + acc) + "\n")
    print("\n".join(table + [""] + dur + [""] + acc))


if __name__ == "__main__":
    main()
