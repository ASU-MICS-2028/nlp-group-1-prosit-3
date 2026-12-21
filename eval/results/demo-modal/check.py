"""Send test clips to the models on Modal and compare each transcript with that model's saved test prediction (#47).

    MODELS_URL=... MODELS_KEY=... python eval/results/demo-modal/check.py      # from the repo root

The saved predictions (eval/results/<run>/predictions.csv) were decoded the same way, so a model on Modal that
is set up right should give the same words. Reads the clips from data/afrispeech-test (common.data.fetch_test_audio).
Writes check.json here: one row per clip and model, with the seconds it took (the first includes Modal's cold start).
"""
import json
import os
import sys
import time
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.data import load_audio, load_test_set  # noqa: E402
from common.score import normalize  # noqa: E402
from demo.app import MODELS, predictions, remote_models  # noqa: E402

CLIPS = 3  # the three shortest test clips: enough to see every model match, cheap to run

url, key = os.environ["MODELS_URL"], os.environ["MODELS_KEY"]
try:
    remote_models(url, "wrong key")[0]["m3"]([0.0] * 16000)
    print("wrong key: ACCEPTED")
except urllib.error.HTTPError as e:
    print("wrong key: refused with", e.code)
fns, _ = remote_models(url, key)
clips = sorted(load_test_set(), key=lambda r: float(r["duration"]))[:CLIPS]
rows = []
for c in clips:
    audio = load_audio(Path("data/afrispeech-test") / f"{c['audio_id']}.wav")
    for k in MODELS:
        start = time.perf_counter()
        text = fns[k](audio)
        saved = predictions(MODELS[k]["run"]).get(c["audio_id"], "")
        rows.append({"clip": c["audio_id"], "seconds_of_audio": float(c["duration"]), "model": k,
                     "seconds": round(time.perf_counter() - start, 2),
                     "same_as_saved": normalize(text) == normalize(saved), "modal": text, "saved": saved})
        print(k, rows[-1]["seconds"], "s", "same" if rows[-1]["same_as_saved"] else "DIFFERENT", flush=True)
same = sum(r["same_as_saved"] for r in rows)
print(f"{same} of {len(rows)} transcripts match the saved predictions")
Path(__file__).with_name("check.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
