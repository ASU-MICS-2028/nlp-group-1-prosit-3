---
title: The RNN's word language model fixes common words but cannot write words it never saw
tags: [M1, decoding, error-analysis]
source: "issue #9; eval/results/error-analysis/; eval/results/m1-bilstm4-h512-lm4/"
author: Joseph Etse
ai-use: Claude wrote the analysis script and drafted this note; the numbers come from the script's saved output
---

# The RNN's word language model fixes common words but cannot write words it never saw

**Question:** where does the 4-gram language model help the RNN, and where does it hurt?

**Options compared and how:** the same RNN checkpoint, decoded greedily or with the 4-gram (trained on the train transcripts). Words recovered on the 1,000 test clips.

| Words recovered | Greedy | + word LM |
|---|---:|---:|
| all words | 55% | **69%** |
| rare words (1–4 in train) | 16% | **41%** |
| drug names (60) | 50% | **75%** |
| numbers (720) | 56% | **64%** |
| words never in train (487) | **9%** | 3% |

**Winner and why:** the LM, overall. But its vocabulary is closed: it can only write the 58,846 words in its training text, so it turns unseen names into known words ("Nzubechukwu Dahunsi" → "osita ones"). The greedy RNN at least spells them by sound.

**Limits:** its drug-name score beats fine-tuned Whisper's (75% vs 67%), but there are only 60 drug-name words, and they recur across AfriSpeech's prompts. A hospital's new drugs would be unseen words. A clinical LM would need the hospital's own drug list.

Related: [[m1-a-word-language-model-cuts-rnn-wer-by-a-third]], [[rare-words-separate-fine-tuned-whisper-from-the-rest]]
