# Learnings

What we found while building, **one finding per file**: what was compared, the numbers, the winner and the options that lost, in the simplest words. Everyone studies these for the viva. New finding: skill `log-learning` (template [`TEMPLATE.md`](TEMPLATE.md)). The table below is generated.

<!-- index -->

| Title | tags | author |
|---|---|---|
| [Whisper-large-v3-turbo beats whisper-small zero-shot by about 6 WER points, at the same speed on a laptop](bigger-whisper-helps-zero-shot.md) | [M3, whisper, model-size] | Joseph Etse |
| [The Whisper fine-tuning loop is correct; check any training loop by overfitting one fixed batch](check-a-training-loop-by-overfitting-one-batch.md) | [M3, whisper, training, debugging] | Joseph Etse |
| [Fine-tuning whisper-small on the Mac crashed and restarted it, so training runs go to Kaggle](dont-fine-tune-on-the-laptop.md) | [M3, whisper, gpu] | Joseph Etse |
| [Fully fine-tuning whisper-small on AfriSpeech cuts WER from 0.350 to 0.156, beating the 3× larger turbo zero-shot](fine-tuning-whisper-small-halves-wer.md) | [M3, whisper, fine-tuning] | Joseph Etse |
| [Telling Whisper the speech is English beats letting it guess, by 11 WER points](force-english-for-accented-speech.md) | [M3, whisper, decoding] | Joseph Etse |
| [[YOUR WORDS: one sentence: on the same L40S, how did LoRA's speed per step compare with full fine-tuning, and why?]](lora-is-not-faster-when-the-cpu-feeds-the-gpu.md) | [M4, whisper, lora, speed, gpu] | Eric Sunu |
| [[YOUR WORDS: one sentence: which learning rate suits LoRA on whisper-small, and how far off was the lowest one?]](lora-needs-a-learning-rate-near-1e-3.md) | [M4, whisper, lora, learning-rate] | Eric Sunu |
| [[YOUR WORDS: one sentence: what dropping LoRA from rank 32 to rank 8 cost in WER, and what it saved]](lora-rank-8-vs-32.md) | [M4, whisper, lora, rank] | Eric Sunu |
| [[YOUR WORDS: one sentence with the headline: LoRA's test WER against full fine-tuning, and what it trains and saves]](lora-vs-full-fine-tuning.md) | [M4, whisper, lora, fine-tuning, cost] | Eric Sunu |
| [[YOUR WORDS: one sentence: what a free rehearsal on the laptop caught before the paid Modal runs]](rehearse-a-cloud-run-on-the-laptop-first.md) | [M4, modal, gpu, debugging, cost] | Eric Sunu |
| [Some AfriSpeech references contain text the speaker never said (page headers, glued words)](some-references-contain-text-nobody-said.md) | [data, scoring] | Joseph Etse |
| [Doubling fine-tuning from 4,000 to 8,000 steps gains only 0.4 WER points](training-longer-gains-little.md) | [M3, whisper, fine-tuning] | Joseph Etse |
| [Speakers dictate punctuation ("comma", "full stop") in a third of the clips, and the references write the marks instead](whisper-writes-spoken-punctuation-as-words.md) | [M3, data, scoring, dictation] | Joseph Etse |
| [Zero-shot Whisper gets stuck repeating itself on about 5% of clips, and that alone adds about 15 WER points](whisper-zero-shot-loops-on-hard-clips.md) | [M3, whisper, decoding] | Joseph Etse |
