"""Build common/test_set.csv: the fixed 1,000-clip test set every model is scored on.

Run (once; the CSV is committed):

    uv run python -m common.build_test_set

Reads: the AfriSpeech-200 "test" split (text columns only, through common.data.read_split).
Writes: common/test_set.csv with the columns audio_id, transcript, domain, accent, duration.

Place in the pipeline: this is step zero. Every predict script reads the CSV through
common.data.load_test_set, and common/score.py scores against it. Re-running gives the same file
(fixed seed). Changing the test set needs a new decision record, because it would make old scores
incomparable with new ones.
"""

import csv
import random

from common.data import TEST_SET, read_split

PER_DOMAIN = 500
COLUMNS = ["audio_id", "transcript", "domain", "accent", "duration"]


def main() -> None:
    """Sample 500 clinical and 500 general clips with seed 42 and write them to common/test_set.csv.

    Steps:
      1. Read the test split's text columns and drop clips with an empty transcript (they cannot be scored).
      2. For each domain, in the fixed order clinical then general, sort its clips by audio_id and draw
         500 with random.Random(42). Sorting first matters: the parquet row order is not guaranteed,
         and the same seed only gives the same sample if the pool is in the same order.
      3. Sort the 1,000 chosen clips by audio_id, so the file is easy to diff.
      4. Write the CSV, collapsing whitespace inside each transcript and rounding duration to 3 decimals
         (milliseconds), so the file is stable and readable.

    An equal split between domains lets the report compare clinical and general WER on equal footing.
    """
    rows = [r for r in read_split("test", COLUMNS) if r["transcript"].strip()]
    rng = random.Random(42)
    chosen = []
    for domain in ["clinical", "general"]:
        pool = sorted((r for r in rows if r["domain"] == domain), key=lambda r: r["audio_id"])
        chosen += rng.sample(pool, PER_DOMAIN)
    chosen.sort(key=lambda r: r["audio_id"])
    with open(TEST_SET, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        for r in chosen:
            w.writerow({**r, "transcript": " ".join(r["transcript"].split()), "duration": round(r["duration"], 3)})
    print(f"wrote {len(chosen)} rows to {TEST_SET}")


if __name__ == "__main__":
    main()
