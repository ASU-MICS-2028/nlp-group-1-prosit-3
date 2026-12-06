---
title: "Section A draft: the scholarly case (RNNs vs alternatives, recommendation)"
owner: Joseph Etse
issue: "#12"
status: draft for Joseph's review
ai-use: Claude drafted the argument and literature review. The three course readings (Liu et al., 2024; Ghimire et al., 2024; Sharma et al., 2025) were read in full and every number from them was checked against the PDFs. Our own numbers come from eval/results/m3-*. Joseph reviews, rewrites in his own words, and checks the references marked "check" below.
---

# Section A draft: the scholarly case

**Before this is final:**
- All model numbers (M1–M4) are filled from `eval/results/`, on the same 1,000-clip test set.
- **The recommendation in A.3 is the M3 evidence so far.** The team must agree it as a decision record before anyone submits ([[team-agrees-on-one-recommendation]]).
- **One joint report** (the lecturer confirmed it on 2026-12-03, decision 0006), so this is the group's Section A.
- **Length:** about 2,000 words, or about 3 ACL pages with the table and references. Trim A.2.2 first if the page limit bites.

---

## A.1 What recurrent neural networks are, and how they would solve Ayamra's problem

Ayamra's task is automatic speech recognition (ASR): a doctor's recorded voice goes in, and the written note comes out (Jurafsky and Martin, 2026, ch. 16). Speech is a sequence. A 10-second dictation becomes about 1,000 frames of a mel spectrogram, one every 10 ms, and the meaning of each sound depends on the sounds around it.

**The basic idea.** A recurrent neural network (RNN) reads a sequence one step at a time. At each step it combines the current input with a hidden state that summarises everything read so far, using the same weights at every step, so it can handle a clip of any length. Plain RNNs forget over long spans, because the training signal shrinks as it is passed back through many steps. The long short-term memory (LSTM) adds gates that decide what to keep and what to forget, which lets information last across hundreds of frames (Hochreiter and Schmidhuber, 1997). A bidirectional LSTM (BiLSTM) runs one LSTM forwards and one backwards, so each frame sees both what came before and what comes after. That suits dictation, where the whole recording exists before it is transcribed.

**The alignment problem.** A recording has far more frames than its transcript has letters, and no one marks which frame belongs to which letter. Connectionist temporal classification (CTC) solves this (Graves et al., 2006):
- the network outputs, at every frame, a probability for each character plus a special "blank";
- training adds up the probability of every frame-by-frame path that collapses to the correct transcript;
- decoding merges repeated characters and drops the blanks.

Graves et al. (2013) showed that deep bidirectional LSTMs trained this way could recognise speech accurately without hand-built pronunciation models. Attention-based encoder-decoders with RNN encoders and decoders followed (Chan et al., 2016). A third design, the RNN transducer (RNN-T), adds a small recurrent network that acts as a language model over the characters written so far (Graves, 2012). It reads the audio left to right, so it can transcribe while the speaker is still talking; Google used it for streaming recognition on phones (He et al., 2019).

**For Ayamra,** the consultant's design would be:
1. turn each dictation into an 80-band log-mel spectrogram;
2. pass it through a stack of BiLSTM layers;
3. train the network on AfriSpeech-200 (Olatunji et al., 2023) with the CTC loss, so it outputs characters directly.

AfriSpeech-200 fits the problem. It has about 200 hours of African-accented English, read by 2,463 speakers with about 120 accents, and most of its clips are clinical sentences. The training split holds 173 hours. Our M1 model builds exactly this design (Section B.1).

## A.2 Are RNNs the best approach? Strengths and weaknesses against the alternatives

### A.2.1 The alternatives

Two shifts since the RNN era change the answer.

**Transformers replaced recurrence with attention.** A transformer lets every frame attend directly to every other frame, so it has no step-by-step chain to forget along, and all frames are processed in parallel on a GPU (Vaswani et al., 2017). Speech models soon adopted it, often with convolution added for local acoustic detail (Gulati et al., 2020).

**Pre-training made labelled data go further.** Two families matter for us:
- **wav2vec 2.0** learns speech representations from unlabelled audio alone, then needs only a little transcribed speech and a CTC layer to become a recogniser (Baevski et al., 2020).
- **Whisper** is a transformer encoder-decoder trained on 680,000 hours of weakly labelled audio from the web, in many languages (Radford et al., 2023). It transcribes out of the box ("zero-shot") and can be fine-tuned further.

These models arrive already knowing how speech sounds and how English is written. An RNN trained from scratch must learn all of that from Ayamra's data.

**Two things changed at once, and they are separate.** Architecture alone already favours the transformer: Karita et al. (2019) trained transformers and RNNs from scratch on 15 ASR benchmarks, and the transformer won 13. Pre-training is a second, larger gain on top. Our own experiments mix the two. M1 is an RNN trained from scratch, while M2–M4 are pre-trained transformers, so the gap between them measures both effects together. A transformer or Conformer trained from scratch on AfriSpeech would isolate the architecture effect. We did not train one, and rely on Karita et al. for that part of the argument.

### A.2.2 What the low-resource literature shows

The three course readings all test whether fine-tuning a pre-trained Whisper is enough when target-language data is scarce. Each finds that it is.

**Liu, Yang and Qu (2024)** compared five fine-tuning strategies for Whisper-large-v2 on seven low-resource languages from FLEURS, including Afrikaans and Swahili, each with under 10 hours of training speech.
- **Full ("vanilla") fine-tuning** cut the average word error rate (WER) from 40.39% to 17.39%, a 57% relative reduction. Swahili fell from 39.3% to 15.6%.
- **Freezing the bottom 10–20 encoder layers** did slightly better, at 16.30%. Their layer analysis showed that the lower layers encode sounds shared across languages, and only the top layers need to change.
- **Parameter-efficient methods trained under 1% of the weights.** Bottleneck adapters reached 19.02%, and LoRA (Hu et al., 2022) reached 21.40%, while training 5.2 and 5.6 times faster. They also avoid "catastrophic forgetting" of the model's other abilities.
- **Model size matters on its own as well.** In the zero-shot results they report (their Table 3), the smallest Whisper models are far behind the larger ones on these languages: an average WER of 109.5% for Tiny and 68.9% for Small.

**Ghimire, Poudyal and Bal (2024)** fine-tuned Whisper-large-v2 on just 4 hours of Nepali.
- Zero-shot, its output drifted towards Hindi, at a WER of 47.1%.
- Full fine-tuning brought it to 36.2%.
- Three LoRA adapters, trained in stages and then merged, brought it to 27.9%.
- That beat the HMM (29.45%) and CNN-GRU (37.50%) systems published for Nepali, although those were measured on other test sets.

**Sharma, Pandya and Shukla (2025)** fine-tuned the smallest Whisper, Tiny (39M parameters), on 19.7 hours of Swahili.
- WER fell from 82.95% after 5 epochs to 30.62% after 100 epochs.
- The remaining errors were phonetic near-misses, names, and repetition loops on hard audio.
- They conclude that Tiny lacks the capacity for practical use. They recommend Base as the minimum and Small as "the optimal balance of performance and efficiency".

**Three lessons for Ayamra:**
1. A pre-trained transformer adapts well with far less data than AfriSpeech's 173 hours.
2. How much it improves depends on model size.
3. The same failures, wrong-language output and repetition loops, appear across studies, and fine-tuning reduces them.

Our own measurements on AfriSpeech-200 repeat all three (Section B.3).
- **Fine-tuning helps:** fully fine-tuning Whisper-small for 2.8 GPU hours cut test WER from 0.350 to 0.156. That is a 55% relative reduction, close to Liu et al.'s 57%.
- **Size helps:** zero-shot WER falls from 0.571 for Tiny to 0.293 for large-v3-turbo.
- **The same failures appear:** letting Whisper detect the language itself raised WER to 0.464, as accented English was taken for other languages. Fine-tuning cut repetition loops from 45 clips to 10.

### A.2.3 Strengths and weaknesses for this problem

Table A1 weighs a BiLSTM-CTC trained from scratch against the pre-trained alternatives, on what matters to Ayamra.

| Criterion | BiLSTM + CTC from scratch (M1) | wav2vec 2.0 + CTC (M2) | Whisper fine-tuned (M3, M4) |
|---|---|---|---|
| Accuracy on our test set (WER) | 0.496 greedy (better of two runs; 0.612 for the smaller model); 0.342 with a word 4-gram language model at decoding | 0.373 fine-tuned (0.759 zero-shot) | 0.156 full fine-tune; 0.174 LoRA (3.5 million weights trained, 1.5% of the model) |
| Knowledge before seeing our data | None: learns sounds, spelling and accents from 173 h | Sounds, from unlabelled audio | Sounds, language and spelling, from 680,000 h |
| Clinical vocabulary | Learned only from training sentences; CTC has no built-in language model, so words are spelled by sound. An added word 4-gram fixes near-misses (clinical WER 0.445 → 0.298) but not badly heard drug names | Same CTC limitation | The decoder is a language model, which helps with spelling; clinical WER is still 0.200 vs 0.123 for general speech |
| Training cost | Small model, but recurrence is sequential, so it is slow per hour of audio | Moderate | 2.8 h on one free GPU (full fine-tune); LoRA no faster per step on the same GPU (0.40 s each), but 30% less GPU memory and a 14 MB file instead of 967 MB |
| Running cost | Lowest: small, CPU-friendly | Moderate | Higher (244M parameters), but runs on one GPU |
| Live, word-by-word streaming | Possible with a one-directional LSTM or an RNN-T (He et al., 2019) | Possible | Not designed for it: works on 30 s windows |
| Known failure modes | Weak long-range context, spelling errors | Spelling errors | Repetition loops, wrong-language output, dictated punctuation written as words; all reduced by fine-tuning and forcing English |

*Table A1: How the approaches compare for Ayamra's dictation task.*

**Where an RNN would still win:** a cheap, on-device recogniser for a small, fixed vocabulary, or live streaming on weak hardware. Ayamra's need is different:
- the vocabulary is open, and clinical;
- doctors finish a dictation before it is transcribed, so streaming is not required;
- the hardware can be shared hospital servers.

The RNN's advantages do not address Ayamra's hardest problems, which are accents and medical words, and its main weakness does: it starts with no knowledge of speech or English.

### A.2.4 What we did not test

Our four models cover the RNN baseline and the two main pre-trained families. Four other options could do better, and Ayamra should know about them:
- **A transformer or Conformer trained from scratch** would separate architecture from pre-training (A.2.1).
- **Larger multilingual pre-trained encoders.** XLS-R learned from nearly half a million hours of speech in 128 languages (Babu et al., 2022), and MMS recognises 1,107 languages (Pratap et al., 2024). Hearing more languages may make them more robust to African accents than English-only wav2vec 2.0.
- **Newer encoder-decoders.** NVIDIA's Canary, a Conformer-based model, beats Whisper on English while trained on an order of magnitude less data (Puvvada et al., 2024). We kept to Whisper-small and tested the larger Whisper only zero-shot, to stay within free GPU time.
- **Help with clinical words at decoding time.** Whisper can be given a prompt of medical terms. We tried a generic one on our fine-tuned model, and test WER rose slightly, from 0.156 to 0.160: fine-tuning had already taught the clinical words in AfriSpeech, and the prompt made the model write its own words where the doctor had not said them. A prompt built from one hospital's own drug list remains untested. For the RNN we did test a word language model at decoding time (A.3); one built from a hospital's own clinical notes remains untested.

## A.3 Our recommendation

We would not build Ayamra's system as an RNN trained from scratch. We recommend fine-tuning a pre-trained transformer, Whisper-small, on AfriSpeech-200, with English output forced.

**Why:**
1. **Accuracy.** On the same 1,000 test clips, fine-tuned Whisper-small reaches a WER of 0.156, against 0.496 for the BiLSTM-CTC baseline, which is 3.2 times as many errors. Even zero-shot Whisper-small (0.350) beats the RNN as trained. We then gave the RNN its strongest fair set-up: decoding with a word 4-gram language model built from the training transcripts cut its WER by a third, to 0.342 (0.352 on test sentences the language model never saw), without retraining. That edges past zero-shot Whisper-small and greedy-decoded wav2vec 2.0 (0.373, which could take the same language model), but still leaves 2.2 times the errors of fine-tuned Whisper, and the badly heard drug names stay wrong. Fine-tuned Whisper-small also beats every zero-shot model, including one 3.3 times larger (0.293).
2. **Data efficiency.** The literature (Liu et al., 2024; Ghimire et al., 2024) and our results agree: a pre-trained model needs hours, not thousands of hours, of in-domain speech to adapt. AfriSpeech's 173 hours are more than enough to fine-tune, but little for learning speech from nothing.
3. **Cost.** Fine-tuning took 2.8 hours on a free Kaggle GPU. Doubling it to 8,000 steps gained only 0.4 points, so Ayamra would not need large compute. LoRA did not train faster in our trial (0.40 s per step for both on the same GPU), but it used 30% less GPU memory and saves a 14 MB adapter instead of a 967 MB model, so each hospital or accent could get its own small file. The price is accuracy: LoRA reached a WER of 0.174 against 0.156 for full fine-tuning (clinical 0.219 against 0.200).
4. **Choice of size.** Small is the smallest Whisper we would deploy. Tiny and Base lag well behind at zero-shot (0.571 and 0.464), which agrees with Sharma et al. (2025).

**What remains** for Ayamra before clinical use:
- **Clinical words are still the hardest** (WER 0.200 vs 0.123). A doctor should review each note before it enters the record, and Section B.y analyses these errors.
- **A real hospital is noisier** than AfriSpeech's read speech. The system should be tested on recordings from the wards themselves.
- **Licence.** AfriSpeech-200 is licensed for non-commercial use only, so a production system needs Ayamra's own recordings, or a licence agreement, before deployment.

---

## References

Liu et al. (2024), Ghimire et al. (2024), Sharma et al. (2025) and Radford et al. (2023) were checked against the papers themselves. The rest were checked on 2026-12-01 (the six added on 2026-12-03) against Crossref (DOIs), the NeurIPS proceedings, the ICLR 2022 site and arXiv; the record is in `report/drafts/section-a-references-check.md`.

- Alexei Baevski, Yuhao Zhou, Abdelrahman Mohamed, and Michael Auli. 2020. wav2vec 2.0: A framework for self-supervised learning of speech representations. In *Advances in Neural Information Processing Systems 33*, pages 12449–12460. https://proceedings.neurips.cc/paper/2020/hash/92d1e1eb1cd6f9fba3227870bb6d7f07-Abstract.html
- Arun Babu, Changhan Wang, Andros Tjandra, Kushal Lakhotia, Qiantong Xu, Naman Goyal, Kritika Singh, Patrick von Platen, Yatharth Saraf, Juan Pino, Alexei Baevski, Alexis Conneau, and Michael Auli. 2022. XLS-R: Self-supervised cross-lingual speech representation learning at scale. In *Proceedings of Interspeech 2022*, pages 2278–2282. doi:10.21437/Interspeech.2022-143.
- William Chan, Navdeep Jaitly, Quoc Le, and Oriol Vinyals. 2016. Listen, attend and spell: A neural network for large vocabulary conversational speech recognition. In *Proceedings of ICASSP 2016*, pages 4960–4964. doi:10.1109/ICASSP.2016.7472621.
- Rupak Raj Ghimire, Prakash Poudyal, and Bal Krishna Bal. 2024. Improving on the limitations of the ASR model in low-resourced environments using parameter-efficient fine-tuning. In *Proceedings of the 21st International Conference on Natural Language Processing (ICON)*, pages 408–415. https://aclanthology.org/2024.icon-1.47/
- Alex Graves. 2012. Sequence transduction with recurrent neural networks. arXiv:1211.3711.
- Alex Graves, Santiago Fernández, Faustino Gomez, and Jürgen Schmidhuber. 2006. Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks. In *Proceedings of the 23rd International Conference on Machine Learning (ICML 2006)*, pages 369–376. doi:10.1145/1143844.1143891.
- Alex Graves, Abdel-rahman Mohamed, and Geoffrey Hinton. 2013. Speech recognition with deep recurrent neural networks. In *Proceedings of ICASSP 2013*, pages 6645–6649. doi:10.1109/ICASSP.2013.6638947.
- Anmol Gulati, James Qin, Chung-Cheng Chiu, Niki Parmar, Yu Zhang, Jiahui Yu, Wei Han, Shibo Wang, Zhengdong Zhang, Yonghui Wu, and Ruoming Pang. 2020. Conformer: Convolution-augmented transformer for speech recognition. In *Proceedings of Interspeech 2020*, pages 5036–5040. doi:10.21437/Interspeech.2020-3015.
- Yanzhang He, Tara N. Sainath, Rohit Prabhavalkar, Ian McGraw, Raziel Alvarez, Ding Zhao, David Rybach, Anjuli Kannan, Yonghui Wu, Ruoming Pang, Qiao Liang, Deepti Bhatia, Yuan Shangguan, Bo Li, Golan Pundak, Khe Chai Sim, Tom Bagby, Shuo-yiin Chang, Kanishka Rao, and Alexander Gruenstein. 2019. Streaming end-to-end speech recognition for mobile devices. In *Proceedings of ICASSP 2019*, pages 6381–6385. doi:10.1109/ICASSP.2019.8682336.
- Sepp Hochreiter and Jürgen Schmidhuber. 1997. Long short-term memory. *Neural Computation*, 9(8):1735–1780. doi:10.1162/neco.1997.9.8.1735.
- Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. 2022. LoRA: Low-rank adaptation of large language models. In *Proceedings of the Tenth International Conference on Learning Representations (ICLR 2022)*. https://openreview.net/forum?id=nZeVKeeFYf9
- Daniel Jurafsky and James H. Martin. 2026. *Speech and Language Processing*, 3rd edition draft (released August 19, 2026), chapter 16: Automatic speech recognition. https://web.stanford.edu/~jurafsky/slp3
- Shigeki Karita, Nanxin Chen, Tomoki Hayashi, Takaaki Hori, Hirofumi Inaguma, Ziyan Jiang, Masao Someki, Nelson Enrique Yalta Soplin, Ryuichi Yamamoto, Xiaofei Wang, Shinji Watanabe, Takenori Yoshimura, and Wangyou Zhang. 2019. A comparative study on Transformer vs RNN in speech applications. In *Proceedings of the 2019 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU)*, pages 449–456. doi:10.1109/ASRU46091.2019.9003750.
- Yunpeng Liu, Xukui Yang, and Dan Qu. 2024. Exploration of Whisper fine-tuning strategies for low-resource ASR. *EURASIP Journal on Audio, Speech, and Music Processing*, 2024(1):29. doi:10.1186/s13636-024-00349-3.
- Tobi Olatunji, Tejumade Afonja, Aditya Yadavalli, Chris Chinenye Emezue, Sahib Singh, Bonaventure F. P. Dossou, Joanne Osuchukwu, Salomey Osei, Atnafu Lambebo Tonja, Naome Etori, and Clinton Mbataku. 2023. AfriSpeech-200: Pan-African accented speech dataset for clinical and general domain ASR. *Transactions of the Association for Computational Linguistics*, 11:1669–1685. doi:10.1162/tacl_a_00627.
- Vineel Pratap, Andros Tjandra, Bowen Shi, Paden Tomasello, Arun Babu, Sayani Kundu, Ali Elkahky, Zhaoheng Ni, Apoorv Vyas, Maryam Fazel-Zarandi, Alexei Baevski, Yossi Adi, Xiaohui Zhang, Wei-Ning Hsu, Alexis Conneau, and Michael Auli. 2024. Scaling speech technology to 1,000+ languages. *Journal of Machine Learning Research*, 25(97):1–52. https://www.jmlr.org/papers/v25/23-1318.html
- Krishna C. Puvvada, Piotr Żelasko, He Huang, Oleksii Hrinchuk, Nithin Rao Koluguri, Kunal Dhawan, Somshubra Majumdar, Elena Rastorgueva, Zhehuai Chen, Vitaly Lavrukhin, Jagadeesh Balam, and Boris Ginsburg. 2024. Less is more: Accurate speech recognition & translation without web-scale data. In *Proceedings of Interspeech 2024*, pages 3964–3968. doi:10.21437/Interspeech.2024-2294.
- Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey, and Ilya Sutskever. 2023. Robust speech recognition via large-scale weak supervision. In *Proceedings of ICML 2023*, PMLR 202:28492–28518.
- Avinash Kumar Sharma, Manas R. Pandya, and Arpit Shukla. 2025. Fine-tuning Whisper Tiny for Swahili ASR: Challenges and recommendations for low-resource speech recognition. In *Proceedings of the Sixth Workshop on African Natural Language Processing (AfricaNLP 2025)*, pages 74–81. doi:10.18653/v1/2025.africanlp-1.11.
- Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. In *Advances in Neural Information Processing Systems 30*. https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html
