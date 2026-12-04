---
title: "A free rehearsal and review of the Modal app on the laptop caught four bugs before the paid GPU runs: two crashes, a gap in the logs and a silent fall back to the CPU"
tags: [M4, modal, gpu, debugging, cost]
source: "issue #7; models/whisper_lora/modal_app.py; commits 034c27c and 1b24bf3"
author: Eric Sunu
ai-use: "Claude wrote the Modal app, ran the rehearsals, listed what they caught and wrote every sentence as a stand-in so nobody is blocked; Eric rewrites them in his own words and checks each bug against the commits"
---

# A free rehearsal and review of the Modal app on the laptop caught four bugs before the paid GPU runs: two crashes, a gap in the logs and a silent fall back to the CPU

**Question:** What can go wrong the first time code runs on a paid cloud GPU (wrong paths, missing tools, logs that miss errors, training on the CPU without noticing), and how do we find it without paying?

**Options compared and how:** (a) launch on Modal straight away, or (b) first run Modal's own functions on the Mac with `.local()`: `whisper-tiny`, one dev file, an empty working folder outside the repo (as on Modal), and only the Linux-only lines swapped out.

| What the rehearsal or review caught | What would have happened on the L40S | Fix |
|---|---|---|
| The scripts called `/usr/local/bin/python`, but Modal's `uv_sync` puts the libraries in `/.uv/.venv` | crash on the first command, after the machine started | call `python` (first on PATH) |
| `free -g` is not installed in Modal's slim Linux image | crash on the trial's first line | read `/proc/meminfo` |
| `a; b; c` piped into `tee log` sends only `c` to the log, and only `c` can fail the run | silent gaps in the proof files | wrap them: `( set -e; a; b; c )` piped into `tee log` |
| M3's script falls back to the CPU if torch sees no GPU | hours of slow CPU training, billed at the GPU price | stop at once unless `torch.cuda.is_available()` |
| `du -sb` (bytes) does not exist on macOS | (Mac only) | `wc -c` works on both |

Cost of the rehearsals: 0 USD. Snag: Joseph's dev check reads the **whole** dev split, so the rehearsal downloaded 2.2 GB to the laptop without asking first.

**Winner and why:** Option (b), rehearse first. It cost nothing, took a few minutes and, with a read-through of the code, caught four bugs. Two would have crashed a paid run after the machine started, one would have left gaps in the proof logs, and one could have trained on the CPU for hours at the GPU price. The first paid trial then ran end to end and cost 0.10 USD (`docs/gpu-log.md`). The snag is a lesson too: check how much data a rehearsal will download before running it.

**Limits:** A Mac rehearsal cannot catch problems that exist only on the real GPU machine: NVIDIA drivers and CUDA, running out of GPU memory, and real speed. Those still need a short paid trial.

Related: [[check-a-training-loop-by-overfitting-one-batch]], [[dont-fine-tune-on-the-laptop]]
