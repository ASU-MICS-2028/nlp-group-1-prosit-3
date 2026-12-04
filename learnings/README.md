# Learnings

What we found while building, **one finding per file**: what was compared, the numbers, the winner and the options that lost, in the simplest words. Everyone studies these for the viva. New finding: skill `log-learning` (template [`TEMPLATE.md`](TEMPLATE.md)). The table below is generated.

<!-- index -->

| Title | tags | author |
|---|---|---|
| [A generic medical-vocabulary prompt made the fine-tuned Whisper slightly worse](a-medical-prompt-does-not-help-the-fine-tuned-whisper.md) |  |  |
| [Whisper-large-v3-turbo beats whisper-small zero-shot by about 6 WER points, at the same speed on a laptop](bigger-whisper-helps-zero-shot.md) | [M3, whisper, model-size] | Joseph Etse |
| [The Whisper fine-tuning loop is correct; check any training loop by overfitting one fixed batch](check-a-training-loop-by-overfitting-one-batch.md) | [M3, whisper, training, debugging] | Joseph Etse |
| [Fine-tuning whisper-small on the Mac crashed and restarted it, so training runs go to Kaggle](dont-fine-tune-on-the-laptop.md) | [M3, whisper, gpu] | Joseph Etse |
| [Fully fine-tuning whisper-small on AfriSpeech cuts WER from 0.350 to 0.156, beating the 3× larger turbo zero-shot](fine-tuning-whisper-small-halves-wer.md) | [M3, whisper, fine-tuning] | Joseph Etse |
| [Telling Whisper the speech is English beats letting it guess, by 11 WER points](force-english-for-accented-speech.md) | [M3, whisper, decoding] | Joseph Etse |
| [A new, random letter layer on wav2vec2 never learned to write; it stayed stuck outputting blanks](new-ctc-letter-layer-gets-stuck-on-blanks.md) | [M2, wav2vec2, ctc, training, debugging] | Alice Kare-Acquah |
| [A smoke test that only checks "the loss fell" passed a model that writes nothing; check what it writes](smoke-test-must-check-the-output-not-only-the-loss.md) | [M2, training, debugging] | Alice Kare-Acquah |
| [Some AfriSpeech references contain text the speaker never said (page headers, glued words)](some-references-contain-text-nobody-said.md) | [data, scoring] | Joseph Etse |
| [Doubling fine-tuning from 4,000 to 8,000 steps gains only 0.4 WER points](training-longer-gains-little.md) | [M3, whisper, fine-tuning] | Joseph Etse |
| [wav2vec2-base-960h without AfriSpeech training gets 76% of words wrong; Whisper-small zero-shot gets 35% wrong](wav2vec2-zero-shot-is-weak-on-african-accents.md) | [M2, wav2vec2, zero-shot] | Alice Kare-Acquah |
| [Speakers dictate punctuation ("comma", "full stop") in a third of the clips, and the references write the marks instead](whisper-writes-spoken-punctuation-as-words.md) | [M3, data, scoring, dictation] | Joseph Etse |
| [Zero-shot Whisper gets stuck repeating itself on about 5% of clips, and that alone adds about 15 WER points](whisper-zero-shot-loops-on-hard-clips.md) | [M3, whisper, decoding] | Joseph Etse |
