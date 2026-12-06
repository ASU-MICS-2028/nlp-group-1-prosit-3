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

## Added 2026-12-03 (A.1 RNN-T, A.2.1 architecture vs pre-training, A.2.4 what we did not test)

Each new reference was looked up before it was cited, and the claim we make was checked against the paper's abstract.

| Reference | Source used | Claim we cite it for | Checked against |
|---|---|---|---|
| Graves 2012 (RNN-T) | arXiv 1211.3711 | Introduces the RNN transducer | arXiv title and author |
| He et al. 2019 | Crossref, doi:10.1109/ICASSP.2019.8682336 (20 authors, pp. 6381–6385); arXiv 1811.06621 | RNN-T used for streaming recognition on mobile devices | Abstract: "E2E speech recognizer using a recurrent neural network transducer", decoding "in a streaming fashion" on device |
| Karita et al. 2019 | Crossref, doi:10.1109/ASRU46091.2019.9003750 (13 authors, pp. 449–456); arXiv 1909.06317 | Transformer beat RNN on 13 of 15 ASR benchmarks | Abstract: "superiority of Transformer in 13/15 ASR benchmarks in comparison with RNN" |
| Babu et al. 2022 (XLS-R) | Crossref, doi:10.21437/Interspeech.2022-143 (13 authors, pp. 2278–2282); arXiv 2111.09296 | Nearly half a million hours, 128 languages | Abstract, same words |
| Pratap et al. 2024 (MMS) | JMLR page v25/23-1318 citation metadata (16 authors, 25(97):1–52; no DOI); arXiv 2305.13516 | ASR model for 1,107 languages | Abstract: "a single multilingual automatic speech recognition model for 1,107 languages" |
| Puvvada et al. 2024 (Canary) | Crossref, doi:10.21437/Interspeech.2024-2294 (12 authors, pp. 3964–3968); arXiv 2406.19674 | Beats Whisper on English with an order of magnitude less training data; FastConformer encoder-decoder | Abstract, same words |
