# Section A: reference check (2026-12-01)

Every reference marked "(check)" in `section-a.md` was looked up in a primary source. Done by Claude at Joseph's request; Joseph reviews.

| Reference | Source used | What was wrong or missing | Result |
|---|---|---|---|
| Baevski et al. 2020 (wav2vec 2.0) | NeurIPS 2020 proceedings page (citation metadata); arXiv 2006.11477 | Pages missing. arXiv lists "Henry Zhou"; the proceedings list "Yuhao Zhou", which we keep. | Added pages 12449–12460 and link |
| Graves et al. 2006 (CTC) | Crossref, doi:10.1145/1143844.1143891 | Pages and DOI missing | Added ICML full name, pages 369–376, DOI |
| Gulati et al. 2020 (Conformer) | Crossref, doi:10.21437/Interspeech.2020-3015 | Only first author given | Added all 11 authors, pages 5036–5040, DOI |
| Hochreiter and Schmidhuber 1997 (LSTM) | Crossref, doi:10.1162/neco.1997.9.8.1735 | DOI missing; volume, issue and pages were right | Added DOI |
| Hu et al. 2022 (LoRA) | ICLR 2022 virtual site, poster 6319 (main-conference poster); arXiv 2106.09685 for authors | Venue name and link missing; authors were right | Added ICLR 2022 full name and OpenReview link |
| Olatunji et al. 2023 (AfriSpeech-200) | Crossref, doi:10.1162/tacl_a_00627 | Only first author; no pages | Added all 11 authors, 11:1669–1685, DOI |
| Vaswani et al. 2017 (Transformer) | NeurIPS 2017 proceedings page and its BibTeX | Link missing. The proceedings give no page numbers, so none are listed. | Added link |
| Jurafsky and Martin, SLP 3rd ed. | slp3 web page: current draft released 19 Aug 2026; chapter 16 is "Automatic Speech Recognition" | Listed but never cited in the text (ACL lists only cited works) | Removed, then cited in A.1 (ASR definition) at Joseph's request and added back as: Daniel Jurafsky and James H. Martin. 2026. *Speech and Language Processing*, 3rd edition draft (released August 19, 2026), chapter 16. https://web.stanford.edu/~jurafsky/slp3 |

Claims in the text that cite these were also read against what the papers are known for: LSTM gates keep information over long spans (the paper reports lags over 1,000 steps; we say "hundreds of frames", which is safe); CTC solves unaligned frame-to-letter training; wav2vec 2.0 pre-trains on unlabelled audio and fine-tunes with CTC; the Transformer replaces recurrence with attention; the Conformer adds convolution. No changes needed.

DBLP and Semantic Scholar refused automated lookups (bot check, rate limit), so they were not used.
