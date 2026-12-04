# Results

Every result we report, one folder per run: `<run-name>/predictions.csv` (`audio_id,hypothesis`), `scores.json` (from `uv run python -m common.score`) and `run.md` (frontmatter: `title, model, owner, issue, wer, gpu, cost, date`). A number in the report must come from here. The table below is generated.

<!-- index -->

| Title | model | owner | wer |
|---|---|---|---|
| [Kaggle trial run: 20 training steps, then predict and score the test set](m3-kaggle-smoke/run.md) | openai/whisper-small (20 steps, effectively untrained) | Joseph Etse | 0.341 (not a fine-tuning result) |
| [Whisper-base zero-shot, temperature fallback](m3-whisper-base-zeroshot-fallback/run.md) | openai/whisper-base | Joseph Etse | 0.464 |
| [Whisper-large-v3-turbo zero-shot, temperature fallback](m3-whisper-large-v3-turbo-zeroshot-fallback/run.md) | openai/whisper-large-v3-turbo | Joseph Etse | 0.293 |
| [Whisper-small fully fine-tuned on AfriSpeech-200 (4,000 steps, Kaggle T4)](m3-whisper-small-afrispeech/run.md) | openai/whisper-small, all weights fine-tuned | Joseph Etse | 0.156 |
| [Whisper-small fully fine-tuned on AfriSpeech-200 (8,000 steps, Kaggle T4)](m3-whisper-small-afrispeech-8k/run.md) | openai/whisper-small, all weights fine-tuned | Joseph Etse | 0.152 |
| [M3 follow-up: medical-vocabulary prompt on the fine-tuned whisper-small (4,000 steps)](m3-whisper-small-afrispeech-prompt/run.md) | whisper-small fine-tuned 4,000 steps (the M3 headline model), decoded with a prompt | Joseph Etse | 0.160 |
| [Whisper-small zero-shot, greedy](m3-whisper-small-zeroshot/run.md) | openai/whisper-small | Joseph Etse | 0.480 |
| [Whisper-small zero-shot, temperature fallback](m3-whisper-small-zeroshot-fallback/run.md) | openai/whisper-small | Joseph Etse | 0.350 |
| [Whisper-small zero-shot, temperature fallback, language detected](m3-whisper-small-zeroshot-fallback-detect/run.md) | openai/whisper-small | Joseph Etse | 0.464 |
| [Whisper-tiny zero-shot, temperature fallback](m3-whisper-tiny-zeroshot-fallback/run.md) | openai/whisper-tiny | Joseph Etse | 0.571 |
| [Kaggle notebook: extra zero-shot runs (tiny, base, small with language detection)](m3-whisper-zeroshot-extra/run.md) |  | Joseph Etse |  |
| [LoRA learning-rate check: 1e-3, 1,000 steps, dev WER only](m4-lora-lr1e-3/run.md) | openai/whisper-small + LoRA rank 32, alpha 64, on q_proj and v_proj | Eric Sunu | no test WER (dev only, by design); dev WER 0.2008 on 200 clips at step 1,000 |
| [LoRA learning-rate check: 1e-4, 1,000 steps, dev WER only](m4-lora-lr1e-4/run.md) | openai/whisper-small + LoRA rank 32, alpha 64, on q_proj and v_proj | Eric Sunu | no test WER (dev only, by design); dev WER 0.2220 on 200 clips at step 1,000 |
| [LoRA learning-rate check: 5e-4, 1,000 steps, dev WER only](m4-lora-lr5e-4/run.md) | openai/whisper-small + LoRA rank 32, alpha 64, on q_proj and v_proj | Eric Sunu | no test WER (dev only, by design); dev WER 0.2011 on 200 clips at step 1,000 |
| [Modal trial: M3's script and M4's script, a few steps each on the same L40S](m4-trial/run.md) | openai/whisper-small (50 and 60 steps, effectively untrained) | Eric Sunu | none (no test set prediction; 0.369 dev WER on 20 clips is a pipeline check only) |
| [Whisper-small + LoRA rank 32 on AfriSpeech-200 (4,000 steps, Modal L40S)](m4-whisper-small-lora-r32/run.md) | openai/whisper-small, frozen, + LoRA rank 32, alpha 64, on q_proj and v_proj | Eric Sunu | 0.174 |
| [Whisper-small + LoRA rank 8 on AfriSpeech-200 (4,000 steps, Modal L40S)](m4-whisper-small-lora-r8/run.md) | openai/whisper-small, frozen, + LoRA rank 8, alpha 16, on q_proj and v_proj | Eric Sunu | 0.185 |
