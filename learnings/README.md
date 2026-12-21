# Learnings

What we found while building, **one finding per file**: what was compared, the numbers, the winner and the options that lost, in the simplest words. Everyone studies these for the viva. New finding: skill `log-learning` (template [`TEMPLATE.md`](TEMPLATE.md)). The table below is generated.

<!-- index -->

| Title | tags | author |
|---|---|---|
| [A generic medical-vocabulary prompt made the fine-tuned Whisper slightly worse](a-medical-prompt-does-not-help-the-fine-tuned-whisper.md) |  |  |
| [The RNN's word language model fixes common words but cannot write words it never saw](a-word-lm-cannot-write-words-it-never-saw.md) | [M1, decoding, error-analysis] | Joseph Etse |
| [Fine-tuning narrows the accent gap; clips over 20 seconds are hardest for Whisper](accents-and-long-clips.md) | [M3, error-analysis] | Joseph Etse |
| [Whisper-large-v3-turbo beats whisper-small zero-shot by about 6 WER points, at the same speed on a laptop](bigger-whisper-helps-zero-shot.md) | [M3, whisper, model-size] | Joseph Etse |
| [The Whisper fine-tuning loop is correct; check any training loop by overfitting one fixed batch](check-a-training-loop-by-overfitting-one-batch.md) | [M3, whisper, training, debugging] | Joseph Etse |
| [Fine-tuning whisper-small on the Mac crashed and restarted it, so training runs go to Kaggle](dont-fine-tune-on-the-laptop.md) | [M3, whisper, gpu] | Joseph Etse |
| [Fully fine-tuning whisper-small on AfriSpeech cuts WER from 0.350 to 0.156, beating the 3× larger turbo zero-shot](fine-tuning-whisper-small-halves-wer.md) | [M3, whisper, fine-tuning] | Joseph Etse |
| [Telling Whisper the speech is English beats letting it guess, by 11 WER points](force-english-for-accented-speech.md) | [M3, whisper, decoding] | Joseph Etse |
| [In Gradio 6.34, a gr.update object reused across events stops applying after its first use](gradio-update-objects-are-single-use.md) | [demo] | Joseph Etse |
| [librosa fails at import in a container that runs as a non-root user, unless numba's cache points somewhere writable](librosa-needs-a-writable-numba-cache.md) | [demo, deployment] | Joseph Etse |
| [On the same L40S, LoRA was no faster than full fine-tuning (0.40 seconds per step each), and the GPU sat idle about a third of the time](lora-is-not-faster-when-the-cpu-feeds-the-gpu.md) | [M4, whisper, lora, speed, gpu] | Eric Sunu |
| [LoRA on whisper-small needs a learning rate near 1e-3, 100 times M3's 1e-5; at 1e-4 it was 0.021 dev WER behind after 1,000 steps](lora-needs-a-learning-rate-near-1e-3.md) | [M4, whisper, lora, learning-rate] | Eric Sunu |
| [Dropping LoRA from rank 32 to rank 8 cost 1.1 WER points (0.174 to 0.185), mostly on clinical speech, and saved no time, money or memory](lora-rank-8-vs-32.md) | [M4, whisper, lora, rank] | Eric Sunu |
| [LoRA on whisper-small reaches test WER 0.174 against full fine-tuning's 0.156, while training 1.5% of the weights and saving a 14 MB file](lora-vs-full-fine-tuning.md) | [M4, whisper, lora, fine-tuning, cost] | Eric Sunu |
| [A word 4-gram language model cuts the RNN's WER by a third, but it stays behind Whisper](m1-a-word-language-model-cuts-rnn-wer-by-a-third.md) | [M1, decoding] | Joseph Etse |
| [Greedy character-level CTC spells phonetically, leaving WER 2.5x higher than CER](m1-ctc-cer-vs-wer-phonetic-spelling.md) | [M1, ctc, error-analysis] | Bernard Marfo |
| [A tuned BiLSTM trained from scratch (WER 0.496) still trails every pretrained transformer on AfriSpeech-200](m1-from-scratch-rnn-trails-pretrained-transformers.md) | [M1, rnn, transformers, recommendation] | Bernard Marfo |
| [SpecAugment and higher capacity cut the BiLSTM + CTC test WER from 0.612 to 0.496](m1-specaugment-and-capacity-cut-rnn-wer.md) | [M1, rnn, ctc, regularisation] | Bernard Marfo |
| [Stream AfriSpeech-200 Parquet shards during RNN training and overfit on one dev shard first](m1-stream-parquet-shards-and-verify-on-one-dev-shard.md) | [M1, data, engineering, kaggle] | Bernard Marfo |
| [A new, random letter layer on wav2vec2 never learned to write; it stayed stuck outputting blanks](new-ctc-letter-layer-gets-stuck-on-blanks.md) | [M2, wav2vec2, ctc, training, debugging] | Alice Kare-Acquah |
| [Rare words are where fine-tuned Whisper pulls away; words never seen in training stay hard for every model](rare-words-separate-fine-tuned-whisper-from-the-rest.md) | [M5, error-analysis] | Joseph Etse |
| [A free rehearsal and review of the Modal app on the laptop caught four bugs before the paid GPU runs: two crashes, a gap in the logs and a silent fall back to the CPU](rehearse-a-cloud-run-on-the-laptop-first.md) | [M4, modal, gpu, debugging, cost] | Eric Sunu |
| [A smoke test that only checks "the loss fell" passed a model that writes nothing; check what it writes](smoke-test-must-check-the-output-not-only-the-loss.md) | [M2, training, debugging] | Alice Kare-Acquah |
| [Some AfriSpeech references contain text the speaker never said (page headers, glued words)](some-references-contain-text-nobody-said.md) | [data, scoring] | Joseph Etse |
| [Doubling fine-tuning from 4,000 to 8,000 steps gains only 0.4 WER points](training-longer-gains-little.md) | [M3, whisper, fine-tuning] | Joseph Etse |
| [wav2vec2 never writes a number, and doses are numbers](wav2vec2-never-writes-numbers.md) | [M2, error-analysis] | Joseph Etse |
| [wav2vec2-base-960h without AfriSpeech training gets 76% of words wrong; Whisper-small zero-shot gets 35% wrong](wav2vec2-zero-shot-is-weak-on-african-accents.md) | [M2, wav2vec2, zero-shot] | Alice Kare-Acquah |
| [Speakers dictate punctuation ("comma", "full stop") in a third of the clips, and the references write the marks instead](whisper-writes-spoken-punctuation-as-words.md) | [M3, data, scoring, dictation] | Joseph Etse |
| [Zero-shot Whisper gets stuck repeating itself on about 5% of clips, and that alone adds about 15 WER points](whisper-zero-shot-loops-on-hard-clips.md) | [M3, whisper, decoding] | Joseph Etse |
