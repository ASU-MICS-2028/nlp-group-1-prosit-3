"""Upload test clips to the live page and time until all six transcripts are back (#47).

    uv run --with playwright python eval/results/demo-modal/live.py https://nlp1-ayamra.asumics.online

Uses the same three shortest test clips as check.py. Run it after the models on Modal have been idle for more than
5 minutes (scaledown_window=300), so the first clip includes Modal's cold start. Writes live.json here.
"""
import json
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.data import load_test_set  # noqa: E402
from common.score import normalize  # noqa: E402
from demo.app import MODELS, predictions  # noqa: E402

url = sys.argv[1]
clips = sorted(load_test_set(), key=lambda r: float(r["duration"]))[:3]
rows = []
with sync_playwright() as p:
    page = p.chromium.launch().new_page()
    start = time.perf_counter()
    page.goto(url)
    page.get_by_role("button", name="Transcribe").wait_for()
    print(f"page open: {time.perf_counter() - start:.1f} s")
    for c in clips:
        page.get_by_label("Upload file").click()  # the audio box opens on the microphone
        page.locator("input[type=file]").first.set_input_files(f"data/afrispeech-test/{c['audio_id']}.wav")
        start = time.perf_counter()
        page.get_by_role("button", name="Transcribing...").wait_for(timeout=60_000)
        page.get_by_role("button", name="Transcribe", exact=True).wait_for(timeout=600_000)
        seconds = round(time.perf_counter() - start, 1)
        boxes = page.get_by_label("Transcript").all()[: len(MODELS)]
        texts = [b.input_value() for b in boxes]
        for k, text in zip(MODELS, texts):
            saved = predictions(MODELS[k]["run"]).get(c["audio_id"], "")
            rows.append({"clip": c["audio_id"], "model": k, "same_as_saved": normalize(text) == normalize(saved),
                         "page": text, "saved": saved})
        same = sum(r["same_as_saved"] for r in rows[-len(MODELS):])
        print(f"{c['audio_id']} ({float(c['duration']):.1f} s of audio): all six back in {seconds} s, "
              f"{same}/{len(MODELS)} same as saved")
        rows[-1]["all_six_seconds"] = seconds
Path(__file__).with_name("live.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
