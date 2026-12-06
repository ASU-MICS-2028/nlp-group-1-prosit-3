---
title: Demo - transcribe once the recording has finished uploading
owner: Joseph Etse
issue: "#8"
pr: "#40"
ai-use: Joseph found the bug on the live demo and asked for the fix; Claude made it and redeployed
---

# Demo: transcribe once the recording has finished uploading

## What changed

`demo/app.py` now transcribes automatically on the audio box's `change` event, which fires once the clip is on the server. Before, it used `stop_recording`, which fires while a phone is still uploading and showed "No audio yet". Clearing the clip leaves the transcripts as they were. The Transcribe button still works.

## AI use in detail

- **What AI did:** Claude Code changed the event and redeployed the VM.
- **What the owner did themselves:** Joseph hit the bug on the live demo and worked out the cause: he pressed Transcribe while the recording was still loading.
- **How the owner checked the AI's part:** the helper tests pass. A retest of recording on the live link is still to do.

## Produced

- Nothing new.
