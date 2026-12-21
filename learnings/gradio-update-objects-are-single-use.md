---
title: In Gradio 6.34, a gr.update object reused across events stops applying after its first use
tags: [demo]
source: "issue #47; eval/results/demo-modal/run.md"
author: Joseph Etse
ai-use: Claude found it by polling the button label during a local run; the fix was rerun on the live page with three clips
---

# In Gradio 6.34, a reused gr.update object stops applying after its first use

**Question:** why did the Transcribe button stay on "Transcribing..." after all six columns were filled?

**Options compared and how:** the same page and clip, the button label read every 30 s with Playwright.

| Option | Result |
|---|---|
| One `idle = gr.update(value="Transcribe", interactive=True)` shared by every handler | button never came back in 10 minutes, though all transcripts arrived |
| `idle()` returning a new `gr.update(...)` each time | button back as soon as the last column filled (17 to 22 s per clip, warm) |

**Winner and why:** build a fresh update each time it is returned. The shared object was used once by an earlier event, and after that Gradio ignored it.

**Limits:** seen with gradio 6.34.0 (the page image installs `gradio>=6,<7`). Not checked on other versions; the VM may have run an older 6.x, where it worked.
