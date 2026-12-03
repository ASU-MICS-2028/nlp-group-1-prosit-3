---
title: "[YOUR WORDS: one sentence: what a free rehearsal on the laptop caught before the paid Modal runs]"
tags: [M4, modal, gpu, debugging, cost]
source: "issue #7; models/whisper_lora/modal_app.py; commits 034c27c and 1b24bf3"
author: Eric Sunu
ai-use: "Claude wrote the Modal app, ran the rehearsals and listed what they caught; Eric writes every sentence marked YOUR WORDS (still to come) and checks each bug against the commits"
---

# [YOUR WORDS: same sentence as the title]

**Question:** [YOUR WORDS: what could go wrong the first time code runs on a paid cloud GPU, and how do you find out without paying for it?]

**Options compared and how:** (a) launch on Modal straight away, or (b) first run Modal's own functions on the Mac with `.local()`: `whisper-tiny`, one dev file, an empty working folder outside the repo (as on Modal), and only the Linux-only lines swapped out.

| What the rehearsal or review caught | What would have happened on the L40S | Fix |
|---|---|---|
| The scripts called `/usr/local/bin/python`, but Modal's `uv_sync` puts the libraries in `/.uv/.venv` | crash on the first command, after the machine started | call `python` (first on PATH) |
| `free -g` is not installed in Modal's slim Linux image | crash on the trial's first line | read `/proc/meminfo` |
| `a; b; c` piped into `tee log` sends only `c` to the log, and only `c` can fail the run | silent gaps in the proof files | wrap them: `( set -e; a; b; c )` piped into `tee log` |
| M3's script falls back to the CPU if torch sees no GPU | hours of slow CPU training, billed at the GPU price | stop at once unless `torch.cuda.is_available()` |
| `du -sb` (bytes) does not exist on macOS | (Mac only) | `wc -c` works on both |

Cost of the rehearsals: 0 USD. Snag: Joseph's dev check reads the **whole** dev split, so the rehearsal downloaded 2.2 GB to the laptop without asking first.

**Winner and why:** [YOUR WORDS: which option, and why it is worth the few minutes. Hint: the first paid trial ran end to end and cost about 0.12 USD.]

**Limits:** [YOUR WORDS: what a Mac rehearsal cannot catch. Hints: NVIDIA drivers and CUDA, GPU memory, real speed.]

Related: [[check-a-training-loop-by-overfitting-one-batch]], [[dont-fine-tune-on-the-laptop]]
