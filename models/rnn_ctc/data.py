"""Data side of M1 (BiLSTM + CTC): characters, log-mel features, SpecAugment and the AfriSpeech-200 loaders.

Not run on its own: `models.rnn_ctc.train` imports it to build the training and dev loaders,
`models.rnn_ctc.predict`, `models.rnn_ctc.lm_decode_modal` and `demo/app.py` import it to turn
test audio into features.

What it reads: AfriSpeech-200 Parquet shards (columns `audio_id`, `audio`, `transcript`, `duration`),
found through `common.data.split_files`. It writes nothing.

Pipeline: audio bytes -> 16 kHz mono waveform -> 80-band log-mel spectrogram (time, 80)
-> (optionally SpecAugment) -> padded batch -> BiLSTM (model.py) -> CTC loss / decoding.
Transcripts go the other way: text -> normalized text -> list of character IDs (the CTC targets).
"""

import io
import random
from collections.abc import Sequence

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from common.data import split_files
from common.score import normalize

SAMPLE_RATE = 16_000
N_MELS = 80
N_FFT = 400        # 25 ms analysis window at 16 kHz
HOP_LENGTH = 160   # 10 ms between frames, so 100 frames per second
MAX_DURATION_S = 20.0  # longer clips are skipped in training and dev (memory)
COLUMNS = ["audio_id", "audio", "transcript", "duration"]

# Vocabulary. ID 0 is the CTC blank; IDs 1..38 are the characters below, in this exact order.
# The order is baked into every trained checkpoint (and the LM decoder labels): never change it.
BLANK_IDX = 0
CHARS = " abcdefghijklmnopqrstuvwxyz0123456789'"
VOCAB = ["<blank>"] + list(CHARS)  # the blank, then one entry per character
CHAR_TO_ID = {ch: idx + 1 for idx, ch in enumerate(CHARS)}
ID_TO_CHAR = {idx + 1: ch for idx, ch in enumerate(CHARS)}


def text_to_ids(text: str) -> list[int]:
    """Turn a transcript into the list of character IDs the model must learn to output (the CTC target).

    Args:
        text: a raw transcript, e.g. "His BP was 120/80."

    Returns:
        One ID per character (space = 1, 'a' = 2, ...). Never contains the blank (0).

    Steps: normalize the text exactly as the scorer `common.score.normalize` does (lowercase,
    punctuation removed, spaces collapsed), so the model is trained on the same form it is scored
    on; then look each character up in CHAR_TO_ID, dropping any character outside the vocabulary.
    """
    clean = normalize(text)
    ids = []
    for ch in clean:
        if ch in CHAR_TO_ID:  # drop any character outside the vocabulary
            ids.append(CHAR_TO_ID[ch])
    return ids


def ids_to_text(ids: Sequence[int]) -> str:
    """Turn character IDs back into a string, skipping the blank and any unknown ID.

    Args:
        ids: token IDs, e.g. the output of CTC decoding after repeats were collapsed.

    Returns:
        The decoded text, e.g. [9, 10] -> "hi".
    """
    chars = []
    for i in ids:
        if i in ID_TO_CHAR:  # skip the blank (0) and any unknown ID
            chars.append(ID_TO_CHAR[i])
    return "".join(chars)


def decode_audio_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode an audio file held in memory (WAV/FLAC bytes from a Parquet row) into a waveform.

    Args:
        raw_bytes: the encoded audio file.

    Returns:
        A 1-D float32 array of samples at 16 kHz, mono.

    Steps: read the bytes with soundfile; if the clip is stereo, average the channels into one;
    if its sample rate is not 16 kHz, resample it with librosa so every clip has the same rate.
    """
    audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    return audio.astype(np.float32, copy=False)


def waveform_to_log_mel(audio: np.ndarray) -> torch.Tensor:
    """Feature extraction: turn a 16 kHz waveform into a normalized log-mel spectrogram.

    A log-mel spectrogram describes how much energy the sound has in each frequency band over time,
    with bands spaced like human hearing (the mel scale) and loudness on a log scale (like the ear).
    It is the input of the BiLSTM.

    Args:
        audio: 1-D float waveform at 16 kHz.

    Returns:
        A float32 tensor of shape (time, 80): one row per 10 ms frame, one column per mel band.
        A 1-second clip gives about 100 frames.

    Raises:
        ValueError: if the waveform is empty or contains NaN/inf (it would poison training).

    Steps:
        1. Short-time Fourier transform with a 25 ms window (400 samples) every 10 ms (160 samples),
           then pool the frequency bins into 80 mel bands (0 to 8 kHz).
        2. Take the log (plus 1e-6 so silence does not give log(0)).
        3. Transpose to (time, bands).
        4. Normalize per clip: subtract the clip's mean and divide by its standard deviation, so loud
           and quiet recordings look alike to the model.
    """
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError("Audio waveform is empty or contains non-finite values.")
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=N_FFT,
        n_mels=N_MELS,
        fmin=0.0,
        fmax=SAMPLE_RATE / 2.0,
    )
    log_mel = np.log(mel + 1e-6).T
    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
    return torch.from_numpy(log_mel.astype(np.float32, copy=False))


def spec_augment(
    features: torch.Tensor,
    freq_mask_param: int = 12,
    time_mask_param: int = 35,
    num_freq_masks: int = 2,
    num_time_masks: int = 2,
) -> torch.Tensor:
    """SpecAugment: hide random stripes of a spectrogram so the model cannot rely on any one part.

    Used only on training clips (when train.py gets --spec-augment). It is a cheap form of data
    augmentation: the model must still recognise the words when some frequency bands or some short
    stretches of time are missing, which reduces overfitting.

    Args:
        features: log-mel spectrogram of shape (time, n_mels). It is not modified.
        freq_mask_param: widest frequency mask, in mel bands (12 of 80).
        time_mask_param: longest time mask, in frames (35 frames = 0.35 s), and never more than 1/5
            of the clip.
        num_freq_masks: how many frequency masks to draw (2).
        num_time_masks: how many time masks to draw (2).

    Returns:
        A copy of `features` with the masked stripes set to 0 (0 is the clip's mean after normalization).

    Steps: for each frequency mask, pick a random width from 0 to 12 and a random start band, and zero
    those columns; for each time mask, pick a random width from 0 to 35 frames and a random start
    frame, and zero those rows.
    """
    augmented = features.clone()
    num_frames, num_mels = augmented.shape
    for _ in range(num_freq_masks):
        width = random.randint(0, min(freq_mask_param, num_mels))
        if width > 0:
            start = random.randint(0, num_mels - width)
            augmented[:, start : start + width] = 0.0
    for _ in range(num_time_masks):
        width = random.randint(0, min(time_mask_param, max(1, num_frames // 5)))
        if width > 0 and num_frames > width:
            start = random.randint(0, num_frames - width)
            augmented[start : start + width, :] = 0.0
    return augmented


def _parse_row(row: dict, subsample_factor: int) -> dict | None:
    """Check one Parquet row and keep it only if CTC can learn from it.

    Args:
        row: one dataset row with keys audio_id, audio, transcript, duration.
        subsample_factor: how much the model shortens time (4 with --subsample, else 1).

    Returns:
        A dict with audio_id, the still-encoded audio bytes, the normalized transcript and its
        target IDs; or None if the clip must be skipped.

    A clip is skipped if it is shorter than 0.1 s or longer than 20 s, if its transcript is empty
    after normalization, or if it is too short for its text. CTC needs at least one output frame
    per character (more when a letter repeats, since a blank must separate the two), so a clip with
    fewer model frames (seconds x 100 / subsample_factor) than characters + 2 cannot be aligned.
    """
    duration = float(row.get("duration") or 0.0)
    if duration <= 0.1 or duration > MAX_DURATION_S:
        return None
    target_ids = text_to_ids(row.get("transcript") or "")
    if not target_ids:
        return None
    approx_frames = int(duration * SAMPLE_RATE / HOP_LENGTH) // subsample_factor
    if approx_frames < len(target_ids) + 2:
        return None
    return {
        "audio_id": row["audio_id"],
        "audio_bytes": row["audio"]["bytes"],
        "transcript": normalize(row["transcript"]),
        "target_ids": target_ids,
    }


def _to_item(sample: dict, augment: bool) -> dict:
    """Turn a kept row into a training example: decode the audio, compute log-mel features,
    optionally apply SpecAugment, and return {audio_id, features (time, 80), target_ids (tensor),
    transcript}. Audio is decoded here, lazily, so raw bytes (small) rather than features (large)
    are what sits in memory."""
    features = waveform_to_log_mel(decode_audio_bytes(sample["audio_bytes"]))
    if augment:
        features = spec_augment(features)
    return {
        "audio_id": sample["audio_id"],
        "features": features,
        "target_ids": torch.tensor(sample["target_ids"], dtype=torch.long),
        "transcript": sample["transcript"],
    }


class AfriSpeechCTCDataset(Dataset):
    """The dev split held in memory, used to measure WER after every training epoch.

    Args:
        split: "train" or "dev" (train.py uses "dev"). "test" is refused on purpose: the test set is
            only touched once, by predict.py.
        max_files: read only the first N Parquet shards (None = all).
        subsample_factor: the model's time reduction, used to drop clips too short for CTC.

    On creation it reads every shard of the split and keeps the usable rows (see `_parse_row`),
    with their audio still encoded. `dataset[i]` decodes clip i into features; no SpecAugment.
    """

    def __init__(self, split: str, max_files: int | None = None, subsample_factor: int = 1) -> None:
        if split not in {"train", "dev"}:
            raise ValueError(f"Training/validation split must be 'train' or 'dev', got {split!r}")
        self.samples: list[dict] = []
        for parquet_path in split_files(split, limit=max_files):
            for row in pq.read_table(parquet_path, columns=COLUMNS).to_pylist():
                sample = _parse_row(row, subsample_factor)
                if sample is not None:
                    self.samples.append(sample)

    def __len__(self) -> int:
        """Number of usable clips."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        """Clip `idx` as a model-ready item (features, target IDs, transcript, audio_id)."""
        return _to_item(self.samples[idx], augment=False)


class AfriSpeechCTCStreamDataset(IterableDataset):
    """The train split streamed shard by shard, so the ~55 GB of audio never sits in RAM at once.

    Args:
        split: "train" or "dev" ("test" is refused).
        max_files: read only the first N Parquet shards (None = all 28 train shards).
        subsample_factor: the model's time reduction, used to drop clips too short for CTC.
        augment: apply SpecAugment to every clip (train.py's --spec-augment).
        seed: base of the shuffling seed, so a run can be repeated.

    Shuffling is two-level because a stream cannot be shuffled as a whole: the shard order is
    shuffled once per epoch, and rows are shuffled inside each block of 128 rows read from a shard.
    train.py sets `dataset.epoch` before every epoch so each epoch gets a new order.
    """

    def __init__(
        self,
        split: str,
        max_files: int | None = None,
        subsample_factor: int = 1,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        if split not in {"train", "dev"}:
            raise ValueError(f"Training/validation split must be 'train' or 'dev', got {split!r}")
        self.files = split_files(split, limit=max_files)
        self.subsample_factor = subsample_factor
        self.augment = augment
        self.seed = seed
        self.epoch = 0

    def _worker_files(self, files: list[str], worker_id: int, num_workers: int) -> list[str]:
        """Share shards between DataLoader workers: worker k takes shards k, k+n, k+2n, ...
        so no clip is seen twice in one epoch. E.g. 2 workers: [a, b, c, d] -> [a, c] and [b, d]."""
        return files[worker_id::num_workers]

    def __iter__(self):
        """Yield model-ready items one at a time.

        Steps: shuffle the shard list with seed + epoch; if running inside a DataLoader worker, keep
        only this worker's shards (and give it its own row-shuffling seed); then for each shard read
        128 rows at a time, keep the usable ones (`_parse_row`), shuffle them, and yield each as
        features + targets (`_to_item`, with SpecAugment if enabled).
        """
        rng = random.Random(self.seed + self.epoch)
        files = list(self.files)
        rng.shuffle(files)

        worker = get_worker_info()
        if worker is not None:
            files = self._worker_files(files, worker.id, worker.num_workers)
            rng = random.Random(self.seed + self.epoch * 100 + worker.id)

        for parquet_path in files:
            for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=128, columns=COLUMNS):
                samples = []
                for row in batch.to_pylist():
                    sample = _parse_row(row, self.subsample_factor)
                    if sample is not None:  # None means the clip is skipped (see _parse_row)
                        samples.append(sample)
                rng.shuffle(samples)
                for sample in samples:
                    yield _to_item(sample, self.augment)


def collate_ctc_batch(batch: list[dict]) -> dict:
    """Stack clips of different lengths into one batch in the form torch.nn.CTCLoss expects.

    Args:
        batch: items from the datasets above (features (time, 80), target_ids, transcript, audio_id).

    Returns:
        A dict with:
        - features: (batch, longest_time, 80), shorter clips padded with zeros at the end;
        - feature_lengths: each clip's real number of frames (so padding is ignored later);
        - targets: all target IDs concatenated into one 1-D tensor;
        - target_lengths: how many IDs belong to each clip, so CTCLoss can split `targets` back up;
        - transcripts and audio_ids: plain lists, for WER and logging.
    """
    feature_lengths = torch.tensor([item["features"].shape[0] for item in batch], dtype=torch.long)
    padded = torch.zeros(len(batch), int(feature_lengths.max()), batch[0]["features"].shape[1])
    for i, item in enumerate(batch):
        padded[i, : item["features"].shape[0], :] = item["features"]

    return {
        "features": padded,
        "feature_lengths": feature_lengths,
        "targets": torch.cat([item["target_ids"] for item in batch]),
        "target_lengths": torch.tensor([len(item["target_ids"]) for item in batch], dtype=torch.long),
        "transcripts": [item["transcript"] for item in batch],
        "audio_ids": [item["audio_id"] for item in batch],
    }
