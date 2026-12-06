"""M1 decoded with beam search and a word 4-gram language model instead of greedy (issue #36). Runs on Modal.

Run from the repo root:
    modal volume put p3-m1-lm <path>/best.pt /ckpt/best.pt          # once: upload Bernard's checkpoint
    modal run models/rnn_ctc/lm_decode_modal.py                      # the experiment (or `modal deploy` it
                                                                     #   and spawn `experiment`)
    modal run models/rnn_ctc/lm_decode_modal.py::export_lm           # gzipped ARPA LM, for the Drive
    modal volume get p3-m1-lm /out <dir>                             # logs, predictions, grid

Reads: /ckpt/best.pt on the Modal volume, the AfriSpeech-200 train transcripts (text column only),
500 dev clips and the 1,000 test clips. Writes to /out on the volume: run.log, lmplz.log,
train_text.txt, predictions.csv (LM), predictions_greedy.csv, summary.json; recorded in
eval/results/m1-bilstm4-h512-lm4/ (test WER 0.496 greedy -> 0.342 with the LM).

Why: greedy CTC picks each character on its own, so it spells by sound ("furter stigiaiation").
A language model knows which word sequences are likely and can pull the output toward real words.
The RNN is not retrained; only the decoding changes.

Beam search (pyctcdecode): instead of one best token per frame, keep the 64 best partial
transcriptions (the "beam") while walking through the frames, merging CTC paths that give the
same text. Each candidate is scored as
    log P_ctc(text | audio) + alpha * log P_lm(words) + beta * (number of words)
alpha = how much to trust the language model; beta = a bonus per word, which offsets the LM's
habit of preferring fewer words. Both are picked on dev, never on test.

Steps, all in one container:
    1. LM text = normalized TRAIN transcripts only; KenLM builds a word 4-gram from it.
    2. One GPU pass of the checkpoint over 500 dev clips and the 1,000 test clips. Greedy decoding
       is kept as a set-up check (test greedy must reproduce 0.496).
    3. Try 5 alphas x 3 betas on dev only; keep the pair with the lowest dev WER.
    4. Decode test once with that pair; also score test sentences that appear in the train
       text separately, to rule out leakage.
"""

import modal

REPO_DIR = "/root/repo"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "cmake", "libboost-program-options-dev", "libboost-system-dev",
                 "libboost-thread-dev", "libboost-test-dev", "zlib1g-dev", "libbz2-dev", "liblzma-dev", "git")
    .pip_install("torch==2.5.1", "librosa", "soundfile", "pyarrow==15.0.2", "huggingface_hub", "jiwer", "numpy<2",
                 "pyctcdecode==0.5.0", "https://github.com/kpu/kenlm/archive/master.zip")
    .run_commands("git clone -q --depth 1 https://github.com/kpu/kenlm /opt/kenlm",
                  "cmake -S /opt/kenlm -B /opt/kenlm/build -DCMAKE_BUILD_TYPE=Release >/dev/null",
                  "cmake --build /opt/kenlm/build --target lmplz build_binary -j 8 >/dev/null")
    .add_local_dir("common", f"{REPO_DIR}/common", ignore=["__pycache__"])
    .add_local_dir("models/rnn_ctc", f"{REPO_DIR}/models/rnn_ctc", ignore=["__pycache__", "*.ipynb"])
    .add_local_file("models/__init__.py", f"{REPO_DIR}/models/__init__.py")
)
vol = modal.Volume.from_name("p3-m1-lm", create_if_missing=True)
app = modal.App("p3-m1-lm", image=image)

ALPHAS = [0.3, 0.5, 0.8, 1.0, 1.5]  # LM weight
BETAS = [0.0, 1.0, 2.0]             # word insertion bonus
N_DEV = 500                         # dev clips used to pick alpha and beta
BEAM = 64                           # beam width


@app.function(gpu="L4", cpu=16, memory=32768, volumes={"/vol": vol}, timeout=3 * 3600)
def experiment() -> dict:
    """Build the 4-gram LM, decode dev and test with it, and save predictions and a summary.

    Returns the summary dict (also written to /vol/out/summary.json): greedy dev/test WER, the
    alpha/beta grid with dev WERs, the chosen pair, LM test WER, and WER split by whether the
    test sentence also appears in the LM's training text. Steps 1-4 are in the module docstring.
    """
    import csv
    import json
    import os
    import subprocess
    import sys
    import time
    from multiprocessing import get_context
    from pathlib import Path

    sys.path.insert(0, REPO_DIR)
    os.chdir(REPO_DIR)
    import jiwer
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import HfFileSystem
    from pyctcdecode import build_ctcdecoder

    from common.data import (
        REPO,
        REVISION,
        fetch_test_audio,
        load_audio,
        load_test_set,
        split_files,
    )
    from common.score import normalize
    from models.rnn_ctc.data import CHARS, decode_audio_bytes, waveform_to_log_mel
    from models.rnn_ctc.model import greedy_decode
    from models.rnn_ctc.predict import load_model

    out = Path("/vol/out")
    out.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        """Print a timestamped line and append it to /vol/out/run.log."""
        line = f"[{time.strftime('%F %T')}] {msg}"
        print(line, flush=True)
        with open(out / "run.log", "a") as f:
            f.write(line + "\n")

    # 1. LM from train transcripts only (text column read over HTTP, no audio download).
    cached = out / "train_text.txt"  # reuse an earlier run's text: Hugging Face reads time out under load
    if cached.exists() and cached.stat().st_size > 0:
        train_text = cached.read_text().splitlines()
        train_files = ["cached"]
    else:
        fs = HfFileSystem()
        train_files = sorted(fs.glob(f"datasets/{REPO}@{REVISION}/data/train-*.parquet"))
        train_text = []
        for f in train_files:
            with fs.open(f) as fh:
                column = pq.read_table(fh, columns=["transcript"]).column(0).to_pylist()
                for t in column:
                    if t:  # skip missing transcripts
                        train_text.append(normalize(t))
        cached.write_text("\n".join(train_text) + "\n")
    kept = []
    for t in train_text:
        if t:  # drop sentences that are empty after normalize
            kept.append(t)
    train_text = kept
    test_rows = load_test_set()
    train_set = set(train_text)
    overlap = 0  # test sentences that appear word for word in the train text
    for r in test_rows:
        if normalize(r["transcript"]) in train_set:
            overlap += 1
    log(f"LM text: {len(train_text)} train sentences from {len(train_files)} files; "
        f"{overlap}/{len(test_rows)} test sentences appear verbatim in train text")
    # lmplz: modified Kneser-Ney 4-gram; --discount_fallback copes with the small corpus.
    with open(out / "lmplz.log", "w") as err:
        subprocess.run(f"/opt/kenlm/build/bin/lmplz -o 4 --discount_fallback < {cached} > /tmp/lm4.arpa",
                       shell=True, check=True, stderr=err)
    # No build_binary: its msync fails in Modal's sandbox, and the model is small enough to load as ARPA.
    lm_path = "/tmp/lm4.arpa"
    words = set()
    for t in train_text:
        for w in t.split():
            words.add(w)
    unigrams = sorted(words)  # every distinct word, in alphabetical order
    log(f"4-gram built, {len(unigrams)} word types")

    # 2. One GPU pass: CTC log-probs (for beam search later) and the greedy text, for dev and test.
    model = load_model(Path("/vol/ckpt/best.pt"), torch.device("cuda"))

    @torch.no_grad()
    def run(audio):
        """Return (log-probs of shape (frames, 39) as numpy, greedy transcription) for one clip."""
        feats = waveform_to_log_mel(audio).unsqueeze(0).cuda()
        lp, lens = model(feats, torch.tensor([feats.shape[1]], device="cuda"))
        return lp[: lens[0], 0].float().cpu().numpy(), greedy_decode(lp, lens)[0]

    dev = []  # (reference, log-probs, greedy text)
    for f in split_files("dev"):
        for row in pq.read_table(f, columns=["audio", "transcript"]).to_pylist():
            ref = normalize(row["transcript"] or "")
            if ref:
                log_probs, greedy = run(decode_audio_bytes(row["audio"]["bytes"]))
                dev.append((ref, log_probs, greedy))
            if len(dev) >= N_DEV:
                break
        if len(dev) >= N_DEV:
            break
    paths = fetch_test_audio(Path("/tmp/test-audio"))
    test = []  # (audio_id, reference, log-probs, greedy text)
    for r in test_rows:
        log_probs, greedy = run(load_audio(paths[r["audio_id"]]))
        test.append((r["audio_id"], normalize(r["transcript"]), log_probs, greedy))
    g_dev = jiwer.wer([d[0] for d in dev], [d[2] for d in dev])
    g_test = jiwer.wer([t[1] for t in test], [normalize(t[3]) for t in test])
    log(f"greedy: dev{N_DEV} WER {g_dev:.4f} | test WER {g_test:.4f} (recorded: 0.496)")

    # 3. alpha/beta grid on dev only.
    labels = [""] + list(CHARS)  # index 0 = CTC blank, then the 38 characters in the checkpoint's order
    grid = []
    # pyctcdecode's workers only see the decoder as it was when they were forked: set params, then fork.
    dec = build_ctcdecoder(labels, kenlm_model_path=lm_path, unigrams=unigrams)

    def pool_of():
        """A fresh pool of 16 forked worker processes for parallel beam search."""
        return get_context("fork").Pool(16)

    for a in ALPHAS:
        for b in BETAS:
            dec.reset_params(alpha=a, beta=b)
            with pool_of() as pool:
                hyps = dec.decode_batch(pool, [d[1] for d in dev], beam_width=BEAM)
            w = jiwer.wer([d[0] for d in dev], [normalize(h) for h in hyps])
            grid.append({"alpha": a, "beta": b, "dev_wer": round(w, 4)})
            log(f"alpha={a} beta={b} dev WER {w:.4f}")
    best = min(grid, key=lambda g: g["dev_wer"])
    log(f"best on dev: {best}")

    # 4. Test, decoded once with the chosen pair.
    dec.reset_params(alpha=best["alpha"], beta=best["beta"])
    with pool_of() as pool:
        hyps = dec.decode_batch(pool, [t[2] for t in test], beam_width=BEAM)
    for name, texts in (("predictions.csv", hyps), ("predictions_greedy.csv", [t[3] for t in test])):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["audio_id", "hypothesis"])
            for t, h in zip(test, texts):
                w.writerow((t[0], h))  # audio_id, hypothesis
    lm_test = jiwer.wer([t[1] for t in test], [normalize(h) for h in hyps])

    # 12% of test sentences are also in the LM text: score them and the unseen ones separately.
    seen = [t[1] in train_set for t in test]
    split = {}
    for name, keep in (("seen_in_train_text", True), ("unseen", False)):
        idx = []  # positions of the test clips in this group
        for i, s in enumerate(seen):
            if s == keep:
                idx.append(i)
        refs = [test[i][1] for i in idx]
        split[name] = {"n": len(idx),
                       "greedy_wer": round(jiwer.wer(refs, [normalize(test[i][3]) for i in idx]), 4),
                       "lm_wer": round(jiwer.wer(refs, [normalize(hyps[i]) for i in idx]), 4)}
    log(f"test split by sentence overlap: {split}")
    summary = {"greedy_dev": round(g_dev, 4), "greedy_test": round(g_test, 4), "best": best,
               "lm_test_wer": round(lm_test, 4), "beam": BEAM, "n_dev": len(dev), "grid": grid,
               "test_sentences_in_train_text": overlap, "test_by_overlap": split,
               "lm": "word 4-gram, KenLM, train transcripts only"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"LM test WER {lm_test:.4f} (greedy {g_test:.4f})")
    vol.commit()
    return summary


@app.local_entrypoint()
def main():
    """`modal run models/rnn_ctc/lm_decode_modal.py`: run `experiment` remotely and print its summary."""
    import json
    print(json.dumps(experiment.remote(), indent=2))


@app.function(cpu=4, memory=16384, volumes={"/vol": vol}, timeout=1800)
def export_lm() -> str:
    """Rebuild the same 4-gram from the saved train text and keep it on the volume as
    /vol/out/lm4.arpa.gz (gzipped ARPA, the file stored in the team Drive and used by demo/app.py).
    Returns the file's size, as a quick check that it was written."""
    import subprocess
    from pathlib import Path
    subprocess.run("/opt/kenlm/build/bin/lmplz -o 4 --discount_fallback -S 8G < /vol/out/train_text.txt "
                   "2>/vol/out/lmplz-export.log | gzip -9 > /vol/out/lm4.arpa.gz", shell=True, check=True)
    vol.commit()
    return f"/vol/out/lm4.arpa.gz: {Path('/vol/out/lm4.arpa.gz').stat().st_size} bytes"
