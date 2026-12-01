---
title: "Reading note: wav2vec 2.0 (Baevski et al., 2020)"
owner: Alice Kara-Acquah
issue: "#14"
status: doing
ai-use: Claude drafted this plan from the issue and the #15 plan; Alice reviewed it
---

# Plan for #14: Reading note on wav2vec 2.0

## Goal

One source note in `knowledge/sources/` on Baevski et al. (2020), plus atomic notes for the concepts the team needs, so M2 and Section A can cite it.

## Steps

1. Get the open-access paper (arXiv 2006.11477), kept outside the repo.
2. Alice reads it and writes a one-line summary in her own words.
3. Source note: what the model is, how it is pre-trained, how it is fine-tuned, the main results checked against the paper's tables, the authors' conclusions, our limits, and what it means for M2 and Section A.
4. Atomic notes for concepts the team doesn't have yet (likely: contrastive pre-training on masked audio; wav2vec2 reads raw waveform with a CNN, not a spectrogram).
5. Rebuild the indexes, commit, open the PR.
6. Summary comment on the issue.

## Alternatives to compare

None: a reading note, no experiments.

## Failure cases

- Numbers copied wrongly from the paper: every number checked against the paper's tables.
- Repeating an existing note (CTC, self-supervised pre-training): link to it instead.

## GPU cost estimate

None.

## Done when

- [ ] Source note plus atomic notes merged
- [ ] Short summary comment on this issue
