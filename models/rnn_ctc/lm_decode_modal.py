"""M1 BiLSTM-CTC decoded with a word 4-gram LM instead of greedy (issue #36). Runs on Modal.

    modal volume put p3-m1-lm <path>/best.pt /ckpt/best.pt         # once
    modal deploy models/rnn_ctc/lm_decode_modal.py                  # from the repo root, then spawn `experiment`
    modal run models/rnn_ctc/lm_decode_modal.py::export_lm          # gzipped ARPA for the Drive
    modal volume get p3-m1-lm /out <dir>                            # logs, predictions, grid

Steps, all in one container: (1) LM text = normalized TRAIN transcripts only, 4-gram via KenLM;
(2) one GPU pass of the h512 checkpoint over 500 dev clips and the 1,000 test clips, greedy kept as a
sanity check (test greedy must reproduce 0.496); (3) alpha/beta grid on dev only; (4) the best pair
decodes test once. The RNN is not retrained.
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

ALPHAS = [0.3, 0.5, 0.8, 1.0, 1.5]
BETAS = [0.0, 1.0, 2.0]
N_DEV = 500
BEAM = 64


@app.function(gpu="L4", cpu=16, memory=32768, volumes={"/vol": vol}, timeout=3 * 3600)
def experiment() -> dict:
    import csv, json, os, subprocess, sys, time
    from multiprocessing import get_context
    from pathlib import Path

    sys.path.insert(0, REPO_DIR)
    os.chdir(REPO_DIR)
    import jiwer, numpy as np, pyarrow.parquet as pq, torch
    from huggingface_hub import HfFileSystem
    from pyctcdecode import build_ctcdecoder

    from common.data import REPO, REVISION, fetch_test_audio, load_audio, load_test_set, split_files
    from common.score import normalize
    from models.rnn_ctc.data import CHARS, decode_audio_bytes, waveform_to_log_mel
    from models.rnn_ctc.model import BiLSTMCTC, greedy_decode

    out = Path("/vol/out"); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run.log", "a")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%F %T')}] {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    # 1. LM from train transcripts only (column read over HTTP, no audio download)
    cached = out / "train_text.txt"  # reuse an earlier run's text: HF reads time out under load
    if cached.exists() and cached.stat().st_size > 0:
        train_text = cached.read_text().splitlines(); train_files = ["cached"]
    else:
        fs = HfFileSystem()
        train_files = sorted(fs.glob(f"datasets/{REPO}@{REVISION}/data/train-*.parquet"))
        train_text = []
        for f in train_files:
            with fs.open(f) as fh:
                train_text += [normalize(t) for t in pq.read_table(fh, columns=["transcript"]).column(0).to_pylist() if t]
        cached.write_text("\n".join(train_text) + "\n")
    train_text = [t for t in train_text if t]
    test_rows = load_test_set()
    train_set = set(train_text)
    overlap = sum(normalize(r["transcript"]) in train_set for r in test_rows)
    log(f"LM text: {len(train_text)} train sentences from {len(train_files)} files; "
        f"{overlap}/{len(test_rows)} test sentences appear verbatim in train text")
    subprocess.run(f"/opt/kenlm/build/bin/lmplz -o 4 --discount_fallback < {out}/train_text.txt > /tmp/lm4.arpa",
                   shell=True, check=True, stderr=open(out / "lmplz.log", "w"))
    # no build_binary: its msync fails in Modal's sandbox, and the model is small enough to load as ARPA
    LM = "/tmp/lm4.arpa"
    unigrams = sorted({w for t in train_text for w in t.split()})
    log(f"4-gram built, {len(unigrams)} word types")

    # 2. one GPU pass: log-probs for dev subset and test
    ckpt = torch.load("/vol/ckpt/best.pt", map_location="cuda", weights_only=True)
    cfg = ckpt["config"]
    model = BiLSTMCTC(hidden_size=cfg["hidden_size"], num_layers=cfg["num_layers"],
                      dropout=cfg["dropout"], subsample=cfg["subsample"]).cuda()
    model.load_state_dict(ckpt["model_state"]); model.eval()

    @torch.no_grad()
    def run(audio):
        feats = waveform_to_log_mel(audio).unsqueeze(0).cuda()
        lp, lens = model(feats, torch.tensor([feats.shape[1]], device="cuda"))
        return lp[: lens[0], 0].float().cpu().numpy(), greedy_decode(lp, lens)[0]

    dev = []
    for f in split_files("dev"):
        for row in pq.read_table(f, columns=["audio", "transcript"]).to_pylist():
            ref = normalize(row["transcript"] or "")
            if ref:
                dev.append((ref, *run(decode_audio_bytes(row["audio"]["bytes"]))))
            if len(dev) >= N_DEV:
                break
        if len(dev) >= N_DEV:
            break
    paths = fetch_test_audio(Path("/tmp/test-audio"))
    test = [(r["audio_id"], normalize(r["transcript"]), *run(load_audio(paths[r["audio_id"]]))) for r in test_rows]
    g_dev = jiwer.wer([d[0] for d in dev], [d[2] for d in dev])
    g_test = jiwer.wer([t[1] for t in test], [normalize(t[3]) for t in test])
    log(f"greedy: dev{N_DEV} WER {g_dev:.4f} | test WER {g_test:.4f} (recorded: 0.496)")

    # 3. grid on dev only
    labels = [""] + list(CHARS)  # index 0 = CTC blank, then Bernard's 38 characters in order
    grid = []
    # pyctcdecode's workers only see a decoder that existed when they were forked: set params, then fork
    dec = build_ctcdecoder(labels, kenlm_model_path=LM, unigrams=unigrams)
    pool_of = lambda: get_context("fork").Pool(16)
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

    # 4. test once with the chosen pair
    dec.reset_params(alpha=best["alpha"], beta=best["beta"])
    with pool_of() as pool:
        hyps = dec.decode_batch(pool, [t[2] for t in test], beam_width=BEAM)
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["audio_id", "hypothesis"])
        w.writerows((t[0], h) for t, h in zip(test, hyps))
    with open(out / "predictions_greedy.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["audio_id", "hypothesis"])
        w.writerows((t[0], t[3]) for t in test)
    lm_test = jiwer.wer([t[1] for t in test], [normalize(h) for h in hyps])
    # 12% of test sentences are also in the LM text: score the unseen ones separately
    seen = [t[1] in train_set for t in test]
    split = {}
    for name, keep in (("seen_in_train_text", True), ("unseen", False)):
        idx = [i for i, s_ in enumerate(seen) if s_ == keep]
        refs = [test[i][1] for i in idx]
        split[name] = {"n": len(idx),
                       "greedy_wer": round(jiwer.wer(refs, [normalize(test[i][3]) for i in idx]), 4),
                       "lm_wer": round(jiwer.wer(refs, [normalize(hyps[i]) for i in idx]), 4)}
    log(f"test split by sentence overlap: {split}")
    summary = {"greedy_dev": round(g_dev, 4), "greedy_test": round(g_test, 4), "best": best,
               "lm_test_wer": round(lm_test, 4), "beam": BEAM, "n_dev": len(dev), "grid": grid,
               "test_sentences_in_train_text": overlap, "test_by_overlap": split, "lm": "word 4-gram, KenLM, train transcripts only"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"LM test WER {lm_test:.4f} (greedy {g_test:.4f})")
    vol.commit()
    return summary


@app.local_entrypoint()
def main():
    import json
    print(json.dumps(experiment.remote(), indent=2))


@app.function(cpu=4, memory=16384, volumes={"/vol": vol}, timeout=1800)
def export_lm() -> str:
    """Rebuild the same 4-gram from the saved train text and keep it on the volume (gzipped ARPA) for the Drive."""
    import subprocess
    subprocess.run("/opt/kenlm/build/bin/lmplz -o 4 --discount_fallback -S 8G < /vol/out/train_text.txt "
                   "2>/vol/out/lmplz-export.log | gzip -9 > /vol/out/lm4.arpa.gz", shell=True, check=True)
    vol.commit()
    return subprocess.run(["ls", "-la", "/vol/out/lm4.arpa.gz"], capture_output=True, text=True).stdout
