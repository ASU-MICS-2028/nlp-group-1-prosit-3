# Changes

One file per merged PR: what changed, who was in charge, the issue, and **how AI was used** (which parts, which tool, what the owner checked). Written by the `finish-task` skill from [`TEMPLATE.md`](TEMPLATE.md). Named `<issue#>-<slug>.md`. The table below is generated.

<!-- index -->

| Title | owner | issue | ai-use |
|---|---|---|---|
| [Repo setup - guards, generated indexes, workflow templates, skills, decisions 0001-0008](1-repo-setup.md) | Joseph Etse | #1 | Claude Code wrote the scaffold, scripts, templates and skills from Joseph's design; Joseph reviewed them |
| [Section A draft: the case against RNNs and for fine-tuned Whisper](12-section-a.md) | Joseph Etse | #12 | Claude drafted Section A, found and checked every reference, and filled the model numbers; Joseph chose the argument, asked for the additions and reviewed the draft, and the group will review and rewrite it once all results are in |
| [Reading note on wav2vec 2.0 (Baevski et al., 2020), with three concept notes](14-wav2vec2-reading-note.md) | Alice Kare-Acquah | #14 | Claude drafted the source note and three atomic notes from the paper; Alice read the paper alongside, checked the notes and fixed details |
| [Reading note on Liu et al. 2024 (Whisper fine-tuning strategies for low-resource ASR)](15-liu-reading-note.md) | Joseph Etse | #15 | Claude Code downloaded the paper and drafted the three notes from the PDF and Joseph's summary; Joseph read the paper and the notes |
| [Reading note on Ghimire et al. 2024 (PEFT for low-resource ASR)](16-ghimire-reading-note.md) | Eric Sunu | #16 | Claude Code downloaded the paper, drafted the note and checked its numbers; Eric read the paper, checked the numbers against Table 1 and Section 4, and rewrote the note in his own words |
| [Knowledge folder - lectures 1-12, prosits, course, 61 atomic notes](2-knowledge-folder.md) | Joseph Etse | #2 | Claude Code summarised lectures 9-12 from the transcripts and wrote the atomic notes; Joseph reviewed samples. Lectures 1-8 were carried over from Prosit 2 |
| [S0 - fixed 1,000-clip test set, audio access and shared scorer](3-s0-test-set-and-scorer.md) | Joseph Etse | #3 | Claude Code wrote common/ and its tests from the approved plan and ran the checks; Joseph chose the public dataset copy and reviews the PR |
| [Drop the per-PR viva check](31-drop-viva-check.md) | Joseph Etse | #31 | Claude removed the two lines at Joseph's request |
| [M2: wav2vec2 fine-tuned with CTC on AfriSpeech-200, test WER 0.373 (zero-shot 0.759)](5-wav2vec2.md) | Alice Kare-Acquah | #5 | Alice and Claude built M2 together. Claude wrote most of the code, ran the later Kaggle runs and drafted the notes and report; Alice ran the first runs, chose what to try, read the code and the paper, listened to clips and checked the numbers |
| [M3 follow-up: a medical-vocabulary prompt on the fine-tuned whisper-small (no gain: WER 0.160 vs 0.156)](6-whisper-prompt.md) | Joseph Etse | #6 (follow-up) | Claude proposed the experiment, wrote the --prompt option, its tests and the Kaggle notebook, ran it and wrote the records; Joseph approved the GPU run, reviewed the results, read the code diff and checked the numbers |
| [M3: Whisper zero-shot (four sizes) and full fine-tune of whisper-small on Kaggle](6-whisper.md) | Joseph Etse | #6 | Claude Code wrote the code, notebooks and tests, ran every run through the Kaggle CLI and drafted the records and the Section B draft; Joseph directed the work, set up Kaggle, reviewed the draft and checked the numbers against the run files |
| [M4: Whisper-small + LoRA on a Modal L40S, rank 32 and rank 8](7-whisper-lora.md) | Eric Sunu | #7 | Claude Code wrote the code, ran every Modal run and wrote the text (Section B, the slide, the learnings, the decisions and this file), which Eric kept as written; Eric was in charge, made the choices in decisions 0014 and 0015, re-scored both LoRA runs and ran the tests himself |
