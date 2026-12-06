# Six headline models on the VM, 2026-12-06

- **VM:** the same e2-standard-4 (4 vCPU, 16 GB, CPU only) as `vm-test-2026-12-06.md`, branch `8-demo-all-models`.
- **New models:** M2 `model.safetensors` (377,611,072 bytes) and the M4 adapter (14,176,064 bytes, matching `eval/results/m4-whisper-small-lora-r32/run.md`), downloaded from the team Drive. Zero-shot Whisper-small came from the Hugging Face Hub. `peft` 0.22.0 was installed for the adapter.
- **Test:** the script `load_models()` loaded all six models in 28 s. Each model then transcribed three test-set clips, after a warm-up call, and each output was compared with that run's saved prediction in `eval/results/` after `common.score.normalize`.
- **Result:** 17 of 18 outputs are identical to the saved predictions. The exception is zero-shot Whisper on the 2.1 s clip: temperature fallback samples at random once greedy decoding fails, and on this clip it hallucinates a different sentence each time, both the saved one and this one.
- **Speed:** on CPU, each Whisper model takes about as long as the clip itself (12 to 13 s for a 13.8 s clip). All six take about 42 s for that clip, so the page fills the columns one by one, fine-tuned Whisper first.

Raw output (model-loading progress bars removed):

```
loaded ['m1', 'm1lm', 'm2', 'm3', 'm3zs', 'm4'] on CPU in 28 s
REF (13.8 s): pt Anenechukwu Nwankwo received diuris 333mg iv at 11:22pm and lasix 220mg at 11pm with only fair urine output. Wed 02 Nov, 1988
  m3    12.46 s  same_as_saved=True  Pt Anenechukwu Nwankwo received DVs 333mg IV at 11-22pm and lasix 120mg at 11pm with pulm per urine output. We
  m4    13.49 s  same_as_saved=True  Pt Nenechukwu Nwankwo received the risk 332mg IV at 11-22pm and at 620mg at 11pm with only fearing at would. W
  m3zs  13.40 s  same_as_saved=True  and then I took one who received the risk. I'll be at 11.22 pm and I'll be at 6.20 pm at 11 pm. It's going to 
  m2     1.71 s  same_as_saved=True  PCHANENETRUKUMANKO RECEIVED DERISE PERIA TEPXM IV AT PM AN M AT PM ONLY URIN AT WHENE OV
  m1lm   0.72 s  same_as_saved=True  itinenechukwu mancoreceived discrimiv at 11 22 pro 6 20mg at 11pm with only fair urine apoa when 2no 1998
  m1     0.50 s  same_as_saved=True  hitenenechukwu manco received diris paria33mmg iv at 11 22pr otea 6230mg at 11pm with ory par urine appoat wen
REF (2.1 s): Continue NPO with parenteral nutrition.
  m3     6.59 s  same_as_saved=True  Continue NPO with current tidal nutrition.
  m4     8.01 s  same_as_saved=True  CONTINUED NPO OF TALENTAL INITUATION.
  m3zs  24.72 s  same_as_saved=False  but he never lost contact with the others. So he was in my brother's house,
        saved: We'll have to keep doing that for the future.
  m2     0.29 s  same_as_saved=True  CONTINU MPS ARYNTERAL NTATION
  m1lm   0.16 s  same_as_saved=True  continue npo eventual mutation
  m1     0.19 s  same_as_saved=True  continuer npo od erventel nutration
REF (8.2 s): I use my artwork to inspire African girl child — female artist
  m3     7.05 s  same_as_saved=True  I use my artwork to inspire African girl child-female artists
  m4     7.51 s  same_as_saved=True  I use my artwork to inspire African girl child-femin artist
  m3zs   7.40 s  same_as_saved=True  I use my artwork to inspire African girl's child, dish, female artist.
  m2     1.01 s  same_as_saved=True  I USE MY HARTWORK TO ITS BYA AFRICAN LDCHILD DISPEMI ARTIS
  m1lm   0.47 s  same_as_saved=True  i use my artwork to inspire african child daisy
  m1     0.33 s  same_as_saved=True  i use my adwokd to inspire african ichird depei atist
```
