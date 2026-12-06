"""Shared data access: the AfriSpeech-200 splits, the fixed test set, and its audio.

Not run on its own; imported by the training and predict scripts. Every model predicts with the same loop:

    from common.data import fetch_test_audio, load_audio, load_test_set
    paths = fetch_test_audio()
    for row in load_test_set():
        hyp = model(load_audio(paths[row["audio_id"]]))

Reads:
    - AfriSpeech-200 parquet files from the public Hugging Face mirror evie-8/afrispeech-200
      (decision 0010), pinned to one revision so everyone gets the same files. They are downloaded
      once into the Hugging Face cache.
    - common/test_set.csv: the 1,000 test clips every model is scored on (made by common/build_test_set.py).
Writes:
    - data/afrispeech-test/<speaker>/<clip>.wav: the audio of the 1,000 test clips (not committed).

Place in the pipeline: training scripts read the train/dev splits through split_files/read_split;
predict scripts read the test set and its audio here; common/score.py then scores the predictions.
"""

import csv
import glob
from pathlib import Path

import librosa
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import list_repo_files, snapshot_download

REPO = "evie-8/afrispeech-200"
REVISION = "cafdc16d1e1dcfcd2b599c00b1ea44d5624db08f"
TEST_SET = Path(__file__).with_name("test_set.csv")


def split_files(split: str, limit: int | None = None) -> list[str]:
    """Download one split's parquet files (once, into the Hugging Face cache) and return their paths.

    Args:
        split: "train", "dev" or "test".
        limit: keep only the first N files. The train split is 28 files of about 2 GB each, so a machine
            with little disk can train on a part of it. None means all files.

    Steps:
      1. Without a limit, download every file matching data/<split>-*.
      2. With a limit, list the repo's files, sort them, and download only the first N names.
      3. Return the sorted local paths, cut to the limit again, because the cache may still hold more
         files of this split from an earlier, larger download.

    Returns:
        Sorted list of local parquet file paths.
    """
    patterns = [f"data/{split}-*"]
    if limit:
        names = []
        for n in list_repo_files(REPO, repo_type="dataset", revision=REVISION):
            if n.startswith(f"data/{split}-"):  # this split's files only
                names.append(n)
        names.sort()
        patterns = names[:limit]
    root = snapshot_download(REPO, repo_type="dataset", revision=REVISION, allow_patterns=patterns)
    return sorted(glob.glob(f"{root}/data/{split}-*.parquet"))[:limit]


def read_split(split: str, columns: list[str]) -> list[dict]:
    """Read chosen columns of a whole split into memory.

    Only the named columns are read from each parquet file, so the (large) audio column is skipped
    unless asked for.

    Args:
        split: "train", "dev" or "test".
        columns: column names to read, for example ["audio_id", "transcript"].

    Returns:
        One dict per clip, mapping column name to value.
    """
    rows = []
    for f in split_files(split):  # one parquet file at a time
        rows.extend(pq.read_table(f, columns=columns).to_pylist())
    return rows


def load_test_set(path: Path = TEST_SET) -> list[dict]:
    """Read the fixed test set (common/test_set.csv).

    Args:
        path: the CSV to read; defaults to the committed test set.

    Returns:
        One dict per clip with the keys audio_id, transcript, domain, accent and duration (all strings,
        as read from the CSV), in the file's order (sorted by audio_id).
    """
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fetch_test_audio(dest: Path = Path("data/afrispeech-test")) -> dict[str, Path]:
    """Save the audio of the 1,000 test clips as WAV files and return where each one is.

    Steps:
      1. Build the target path of every test clip: dest/<audio_id>.wav. audio_id looks like
         "<speaker>/<clip>", so this gives one folder per speaker.
      2. If any file is missing, go through the test split's parquet files and write the raw audio
         bytes of every test-set clip to its path. If all files already exist, nothing is downloaded or
         written, so calling this again is cheap.
      3. Check that every clip now has a file, and fail loudly if not, so a model is never scored on
         fewer clips than the others.

    Args:
        dest: folder to write the WAV files into.

    Returns:
        Dict from audio_id to the WAV file's path.

    Raises:
        FileNotFoundError: when some test clips were not found in the test split.
    """
    ids = set()  # the test clips' IDs
    for r in load_test_set():
        ids.add(r["audio_id"])
    paths = {}  # clip ID -> where its .wav file goes
    for i in ids:
        paths[i] = Path(dest) / f"{i}.wav"
    all_saved = True
    for p in paths.values():
        if not p.exists():
            all_saved = False
            break
    if not all_saved:  # download only when some clip is missing
        for f in split_files("test"):
            for row in pq.read_table(f, columns=["audio_id", "audio"]).to_pylist():
                if row["audio_id"] in ids:
                    paths[row["audio_id"]].parent.mkdir(parents=True, exist_ok=True)
                    paths[row["audio_id"]].write_bytes(row["audio"]["bytes"])
    missing = []
    for i, p in paths.items():
        if not p.exists():
            missing.append(i)
    missing.sort()
    if missing:
        raise FileNotFoundError(f"{len(missing)} test clips have no audio, e.g. {missing[:5]}")
    return paths


def load_audio(path: Path) -> np.ndarray:
    """Load an audio file as a mono float32 waveform at 16 kHz.

    All four models (RNN-CTC, wav2vec2, Whisper, Whisper LoRA) were trained on 16 kHz mono audio, so
    librosa resamples and mixes down to that whatever the file's own format is.

    Args:
        path: the audio file.

    Returns:
        1-D numpy array of samples, roughly in [-1, 1].
    """
    return librosa.load(path, sr=16000, mono=True)[0]
