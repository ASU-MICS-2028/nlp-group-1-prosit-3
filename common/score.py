"""Score one model's predictions on the fixed 1,000-clip test set.

Every model (M1 RNN-CTC, M2 wav2vec2, M3 Whisper, M4 Whisper LoRA) is scored by this one file, so all
the numbers in the report are computed the same way and can be compared directly.

Run:

    uv run python -m common.score eval/results/<run>/predictions.csv

Reads:
    - the predictions file named on the command line: a CSV with two columns, `audio_id,hypothesis`,
      holding every test-set ID exactly once;
    - common/test_set.csv: the reference transcripts with each clip's domain and accent.
Writes:
    - scores.json next to the predictions file: WER and CER overall, per domain (clinical, general)
      and per accent (only accents with 30+ clips);
    - one summary line per group to the terminal.

Place in the pipeline: a model's predict script writes predictions.csv, this file turns it into
scores.json, and eval/error_analysis.py and report/figures/make_figures.py read those results.
"""

import csv
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import jiwer

# Same file as common.data.TEST_SET. Defined again here so scoring does not import the audio libraries.
TEST_SET = Path(__file__).with_name("test_set.csv")
MIN_ACCENT_CLIPS = 30  # smaller accents give noisy WER (decision 0009)


def normalize(text: str) -> str:
    """Clean a transcript so that only real word differences count as errors.

    Both the reference and the model output go through this before scoring. Without it, a model would
    be penalised for writing "Fever." where the reference says "fever", which is not a recognition error.

    Steps:
      1. Unicode NFKC normalization, so look-alike characters (for example full-width letters) become
         the plain form, and curly apostrophes (U+2019, U+2018, U+02BC) become a straight "'".
      2. Lowercase, then replace every character that is not a letter, digit, apostrophe or space with
         a space. The underscore is removed too, because regex `\\w` counts it as a letter. Apostrophes
         are kept because "don't" and "dont" are different words.
      3. Collapse runs of whitespace into single spaces and trim the ends.
      4. Join a number and a following lone "s" ("50 s" -> "50s"), because AfriSpeech's references
         write "50s" as "50 s", and a model writing "50s" should not lose two words for it.

    Args:
        text: a raw transcript or model output.

    Returns:
        The normalized text: lowercase words separated by single spaces.
    """
    text = unicodedata.normalize("NFKC", text).replace("’", "'").replace("‘", "'").replace("ʼ", "'")
    text = re.sub(r"[^\w' ]|_", " ", text.lower())
    text = " ".join(text.split())
    return re.sub(r"(\d) s\b", r"\1s", text)


def _wer_cer(refs: list[str], hyps: list[str]) -> dict:
    """Compute word error rate (WER) and character error rate (CER) for one group of clips.

    Both are corpus-level: jiwer adds up the errors (substitutions, deletions, insertions) over all the
    clips and divides by the total number of reference words (or characters). This is not an average of
    per-clip WERs. A per-clip average lets a 3-word clip weigh as much as a 60-word clip, so a few short
    clips could swing the result; corpus-level WER counts every word once.

    Args:
        refs: normalized reference transcripts.
        hyps: normalized model outputs, in the same order as refs.

    Returns:
        {"wer": float, "cer": float, "n": number of clips}, rates rounded to 4 decimals.
    """
    return {"wer": round(jiwer.wer(refs, hyps), 4), "cer": round(jiwer.cer(refs, hyps), 4), "n": len(refs)}


def score(predictions_csv: Path, test_csv: Path = TEST_SET) -> dict:
    """Score a predictions file against the test set, overall, per domain and per accent.

    Steps:
      1. Read the test set into a dict keyed by audio_id.
      2. Read the predictions. The file is opened as "utf-8-sig" so a byte-order mark (which Excel's
         "CSV UTF-8" adds) is ignored. It must have the columns audio_id and hypothesis.
      3. Check that the predictions cover the test set exactly: no duplicate IDs, none missing, none
         extra. A partial file would give a WER on a different set of clips, which is not comparable,
         so it is rejected instead of scored.
      4. Normalize each reference and hypothesis (an empty hypothesis counts as ""), and add the pair to
         three groups: "overall", its domain, and its accent.
      5. Compute WER/CER per group. Accents with fewer than MIN_ACCENT_CLIPS clips are left out.

    Args:
        predictions_csv: path to the model's predictions.csv.
        test_csv: path to the test set; tests pass a small one, normal runs use common/test_set.csv.

    Returns:
        {"overall": {...}, "domain": {name: {...}}, "accent": {name: {...}}}, each inner dict as
        returned by _wer_cer, with names sorted alphabetically.

    Raises:
        ValueError: when a column is missing or the IDs do not match the test set.
    """
    with open(test_csv, newline="", encoding="utf-8") as f:
        test = {row["audio_id"]: row for row in csv.DictReader(f)}
    with open(predictions_csv, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"audio_id", "hypothesis"} <= set(reader.fieldnames or []):
            raise ValueError(f"{predictions_csv} needs columns audio_id,hypothesis; found {reader.fieldnames}")
        preds = list(reader)

    ids = [p["audio_id"] for p in preds]
    duplicates = sorted(i for i, n in Counter(ids).items() if n > 1)
    missing = sorted(test.keys() - set(ids))
    extra = sorted(set(ids) - test.keys())
    if duplicates or missing or extra:
        raise ValueError(f"{predictions_csv} does not match the test set: "
                         f"duplicates={duplicates[:20]} missing={missing[:20]} extra={extra[:20]} "
                         f"(counts {len(duplicates)}/{len(missing)}/{len(extra)})")

    groups = {"overall": {"all": ([], [])}, "domain": {}, "accent": {}}  # kind -> name -> (refs, hyps)
    for p in preds:
        row = test[p["audio_id"]]
        ref, hyp = normalize(row["transcript"]), normalize(p["hypothesis"] or "")
        for kind, key in [("overall", "all"), ("domain", row["domain"]), ("accent", row["accent"])]:
            refs, hyps = groups[kind].setdefault(key, ([], []))
            refs.append(ref)
            hyps.append(hyp)

    return {
        "overall": _wer_cer(*groups["overall"]["all"]),
        "domain": {k: _wer_cer(*v) for k, v in sorted(groups["domain"].items())},
        "accent": {k: _wer_cer(*v) for k, v in sorted(groups["accent"].items()) if len(v[0]) >= MIN_ACCENT_CLIPS},
    }


def main() -> None:
    """Command-line entry: score the file given as the first argument and save scores.json beside it.

    Prints the overall WER/CER, then one line per domain and per accent, so the run's log shows the
    numbers as well as the JSON file.
    """
    predictions = Path(sys.argv[1])
    result = score(predictions)
    (predictions.parent / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"overall  WER {result['overall']['wer']:.3f}  CER {result['overall']['cer']:.3f}  n={result['overall']['n']}")
    for kind in ["domain", "accent"]:
        for name, s in result[kind].items():
            print(f"{kind:7}  {name:20} WER {s['wer']:.3f}  CER {s['cer']:.3f}  n={s['n']}")


if __name__ == "__main__":
    main()
