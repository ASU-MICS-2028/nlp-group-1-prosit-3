# Knowledge

What everyone on the team should know, **one idea per file** (Zettelkasten style). Each note links to related notes with `[[slug]]` and names its source. Paper and prosit summaries live in [`sources/`](sources/README.md). Start with [team](team.md) and [environment](environment.md).

New note: copy [`TEMPLATE.md`](TEMPLATE.md), then run `python3 scripts/build_indexes.py`. The table below is generated; don't edit it by hand.

<!-- index -->

| Title | tags | author |
|---|---|---|
| [AfriSpeech-200 is 200 hours of African-accented English, clinical and general](afrispeech-200.md) | [dataset, asr] | Joseph Etse |
| [Fine-tuning every weight can make a model forget what it could do before](catastrophic-forgetting.md) | [fine-tuning, M3, M4] | Joseph Etse |
| [wav2vec2 pre-trains by hiding parts of the audio and picking the true hidden sound out of 100 decoys](contrastive-pretraining-on-masked-audio.md) | [asr, pre-training, M2] | Alice Kare-Acquah |
| [CTC predicts each frame independently with no internal language model, unlike encoder-decoder ASR](ctc-conditional-independence-vs-encoder-decoder.md) | [asr, ctc, architectures, M1, M2, M3] | Bernard Marfo |
| [A CTC model trained on little labelled data leans heavily on a language model to spell words right](ctc-leans-on-a-language-model-when-labels-are-few.md) | [asr, decoding, M1, M2] | Alice Kare-Acquah |
| [CTC lets a speech model learn without anyone marking which sound goes with which letter](ctc.md) | [asr, M1, M2] | Joseph Etse |
| [Simpler models can win on small data; bigger models win once there is enough](data-size-decides-which-model-wins.md) | [modelling, prosit-1] | Joseph Etse |
| [How to set up your machine for Prosit 3](environment.md) | [setup] | Joseph Etse |
| [How to score a model on the shared test set](how-to-score-a-model.md) | [evaluation, howto, s0] | Joseph Etse |
| [Train on Kaggle's free GPUs, with every run's logs saved as proof](how-to-train-on-kaggle.md) | [gpu, kaggle, how-to] | Joseph Etse |
| [A speech encoder's lower layers learn sounds shared by all languages, so fine-tuning can leave them frozen](lower-layers-learn-shared-sounds.md) | [fine-tuning, whisper, M3] | Joseph Etse |
| [Measure before adding complexity: a simpler design often wins](measure-before-adding-complexity.md) | [modelling, prosit-2] | Joseph Etse |
| [wav2vec2 reads the raw waveform with a CNN; Whisper reads a mel spectrogram](raw-waveform-vs-spectrogram.md) | [asr, features, architectures, M2, M3] | Alice Kare-Acquah |
| [Every number in the report must come from a saved result file](save-every-result-to-a-file.md) | [rules, evaluation] | Joseph Etse |
| [Sampling rate sets the Nyquist frequency limit, and frame subsampling shrinks long audio sequences for RNNs](speech-frame-subsampling-and-nyquist.md) | [asr, features, M1] | Bernard Marfo |
| [Who is on the team, which slot each owns, and where things live](team.md) | [team, prosit-3] | Joseph Etse |
| [Plain RNNs forget long speech sequences via vanishing gradients; LSTM gates keep memory open](vanishing-gradients-and-lstm-gating.md) | [asr, architectures, M1, rnn] | Bernard Marfo |
| [Word error rate counts the edits needed to turn the model's text into the right text](word-error-rate.md) | [asr, evaluation] | Joseph Etse |
