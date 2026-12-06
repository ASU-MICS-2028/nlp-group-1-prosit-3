"""Count Whisper's two zero-shot failure types in one or more predictions files (one CSV row per file).

- loops: clips whose WER is above 1 (more wrong words than reference words, usually a phrase repeated over and over)
- spoken punctuation: hypotheses that say "comma", "full stop" etc. when the reference does not

How it is run (used for the table in eval/results/m3-whisper-small-afrispeech/run.md):

    uv run python -m models.whisper_full.failure_checks eval/results/<run>/predictions.csv [...]

Reads the test references (common.data.load_test_set) and each predictions.csv; prints CSV to the terminal.
"""

import csv
import re
import sys

import jiwer

from common.data import load_test_set
from common.score import normalize

PUNCT = re.compile(r"\b(comma|full stop|period|new line|new paragraph|colon|semicolon|question mark)\b")


def count(predictions_csv: str) -> tuple[int, int]:
    """Count looping and spoken-punctuation clips in one predictions file.

    Args:
        predictions_csv: path to a CSV with audio_id and hypothesis columns.

    Returns:
        (loops, punct): clips with WER above 1 (empty references skipped), and clips whose hypothesis contains a
        spoken punctuation word (PUNCT) that the reference does not. Both texts are normalised as the scorer does.
    """
    refs = {r["audio_id"]: normalize(r["transcript"]) for r in load_test_set()}
    loops = 0
    punct = 0
    with open(predictions_csv, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ref = refs[row["audio_id"]]
            hyp = normalize(row["hypothesis"])
            if ref and jiwer.wer(ref, hyp) > 1:  # an empty reference is skipped
                loops += 1
            if PUNCT.search(hyp) and not PUNCT.search(ref):
                punct += 1
    return loops, punct


if __name__ == "__main__":
    print("predictions,clips_wer_over_1,spoken_punctuation_not_in_reference")
    for path in sys.argv[1:]:
        loops, punct = count(path)
        print(path, loops, punct, sep=",")
