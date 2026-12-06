"""M1 acoustic model (bidirectional LSTM trained with CTC) and greedy CTC decoding.

Not run on its own: `models.rnn_ctc.train` builds and trains `BiLSTMCTC`; `predict.py`,
`lm_decode_modal.py` and `demo/app.py` load a trained checkpoint (`best.pt`) and decode with
`greedy_decode` (or, for the LM experiment, pyctcdecode beam search on the same log-probabilities).
It reads and writes no files.

Shape walk-through for the recorded run (4 layers, hidden 512, --subsample), one 10 s clip:
log-mel (1000 frames, 80) -> two stride-2 Conv2d (250 frames, 32 channels x 20 bands = 640)
-> 4-layer BiLSTM (250, 1024) -> LayerNorm -> Linear (250, 39) -> log-softmax.
Each of the 250 output frames is a probability distribution over the 39 tokens (blank + 38 characters).
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from models.rnn_ctc.data import BLANK_IDX, N_MELS, VOCAB, ids_to_text


def _conv2d_out_len(lengths: torch.Tensor, kernel: int = 3, stride: int = 2, padding: int = 1) -> torch.Tensor:
    """Length of a sequence after one Conv2d layer: floor((L + 2*padding - kernel) / stride) + 1.
    With kernel 3, stride 2, padding 1 this roughly halves L (e.g. 1000 -> 500)."""
    return torch.div(lengths + 2 * padding - kernel, stride, rounding_mode="floor") + 1


class BiLSTMCTC(nn.Module):
    """Stacked bidirectional LSTM that outputs, for every frame, log-probabilities over the 39 CTC tokens.

    Args:
        n_mels: number of mel bands in the input (80).
        vocab_size: number of output tokens (39 = blank + 38 characters).
        hidden_size: LSTM units per direction (512 in the recorded run, so 1024 per frame in total).
        num_layers: stacked LSTM layers (4 in the recorded run).
        dropout: dropout between LSTM layers (0.3 in the recorded run).
        subsample: if True, two stride-2 convolutions first cut the number of time frames by 4.

    Parts (attribute names are the state_dict keys in best.pt, so they must not be renamed):
    - `conv` (only with subsample): 4x time subsampling. Two Conv2d layers with stride 2, each
      followed by BatchNorm and ReLU, treat the spectrogram as a 1-channel image and halve both time
      and frequency twice: 100 frames/s become 25 frames/s, 80 bands become 20 (x 32 channels).
      Fewer, richer frames make the LSTM about 4x faster and easier to train; 40 ms per output frame
      is still short enough for one character.
    - `rnn`: the bidirectional LSTM. One LSTM reads the frames left to right, another right to left,
      and their outputs are joined, so every frame "sees" both what came before and after it
      (useful because a sound is easier to identify with its context).
    - `norm`: LayerNorm over the 1024 joined features, to keep their scale stable.
    - `head`: a Linear layer giving one score per token for each frame.
    """

    def __init__(
        self,
        n_mels: int = N_MELS,
        vocab_size: int = len(VOCAB),
        hidden_size: int = 256,
        num_layers: int = 3,
        dropout: float = 0.2,
        subsample: bool = False,
    ) -> None:
        super().__init__()
        self.subsample = subsample

        if subsample:
            self.conv = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
            )
            freq_out = ((n_mels + 2 - 3) // 2 + 1 + 2 - 3) // 2 + 1  # 80 -> 40 -> 20 bands
            rnn_input_size = 32 * freq_out
        else:
            self.conv = None
            rnn_input_size = n_mels

        self.rnn = nn.LSTM(
            input_size=rnn_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.head = nn.Linear(hidden_size * 2, vocab_size)

    def output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        """Number of output frames for each clip: the input frame counts, or, with subsampling,
        the counts after both convolutions (about a quarter). CTC loss and decoding need these so
        they ignore the padded frames at the end of shorter clips."""
        if not self.subsample:
            return input_lengths
        return _conv2d_out_len(_conv2d_out_len(input_lengths))

    def forward(self, features: torch.Tensor, feature_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a padded batch of spectrograms through the model.

        Args:
            features: (batch, time, 80) log-mel features, zero-padded to the longest clip.
            feature_lengths: (batch,) real number of frames in each clip.

        Returns:
            log_probs: (time_out, batch, 39) log-probabilities per output frame, time first because
                torch.nn.CTCLoss expects that layout.
            lengths: (batch,) real number of output frames per clip.

        Steps:
            1. Work out each clip's output length (`output_lengths`).
            2. With subsampling: add a channel axis, apply the two convolutions, then flatten
               channels x bands into one feature vector per frame: (batch, time/4, 32*20).
            3. Pack the sequences so the LSTM skips each clip's padding (otherwise the backward
               direction would start reading from padding zeros), run the BiLSTM, unpack.
            4. LayerNorm, Linear to 39 scores, log-softmax so each frame is a log-probability
               distribution over the tokens, and put time first.
        """
        x = features
        lengths = self.output_lengths(feature_lengths)

        if self.conv is not None:
            x = self.conv(x.unsqueeze(1))  # (batch, 32, time/4, 20)
            b, c, t, f = x.shape
            x = x.permute(0, 2, 1, 3).reshape(b, t, c * f)  # (batch, time/4, 640)

        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(packed_out, batch_first=True)
        logits = self.head(self.norm(out))
        log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)
        return log_probs, lengths


def greedy_decode(log_probs: torch.Tensor, lengths: torch.Tensor) -> list[str]:
    """Greedy CTC decoding: turn per-frame probabilities into text without a language model.

    CTC lets the model emit one token per frame, including a special "blank" (ID 0) meaning
    "no new character here". Many frame sequences therefore spell the same text, and decoding
    reverses that: take the most likely token in every frame, merge runs of the same token into
    one, then drop the blanks. A blank between two equal letters is what keeps a real double
    letter: "h h _ e _ l l _ l _ o" -> "h e l l o" ("_" = blank), but "l l l" -> "l".

    Args:
        log_probs: (time, batch, vocab) output of `BiLSTMCTC.forward`.
        lengths: (batch,) real number of output frames per clip (frames after it are padding).

    Returns:
        One decoded string per clip.
    """
    preds = log_probs.argmax(dim=-1).transpose(0, 1).cpu().tolist()  # best token per frame, (batch, time)
    texts: list[str] = []
    for seq, seq_len in zip(preds, lengths.cpu().tolist()):
        collapsed: list[int] = []
        prev = BLANK_IDX
        for token_id in seq[:seq_len]:
            if token_id != prev and token_id != BLANK_IDX:
                collapsed.append(token_id)
            prev = token_id
        texts.append(ids_to_text(collapsed))
    return texts
