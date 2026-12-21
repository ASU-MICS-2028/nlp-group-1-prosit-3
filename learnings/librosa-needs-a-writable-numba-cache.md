---
title: librosa fails at import in a container that runs as a non-root user, unless numba's cache points somewhere writable
tags: [demo, deployment]
source: "issue #47; eval/results/demo-modal/run.md"
author: Joseph Etse
ai-use: Claude found it by running the page image locally and reading the container log; the fixed image was rerun on the same clips
---

# librosa fails at import as a non-root user unless numba's cache points somewhere writable

**Question:** why did every column on the Coolify page show "Error", when the same code ran on the VM?

**Options compared and how:** the same page image (`demo/Dockerfile`, uid 1000), run locally with the same clip.

| Option | Result |
|---|---|
| No `NUMBA_CACHE_DIR` | `RuntimeError: cannot cache function '__o_fold': no locator available` when `load_audio` first imports librosa |
| `NUMBA_CACHE_DIR=/tmp/numba` | all six columns filled |

**Winner and why:** librosa compiles some functions with numba, which by default writes its cache next to the installed package. A non-root user cannot write there, so the import fails. Pointing the cache at `/tmp` fixes it. The VM ran as its owner with a writable virtual environment, so it never showed up there.

**Limits:** only the first librosa import was affected. The page itself (no audio) loaded fine, so a plain HTTP health check passed.
