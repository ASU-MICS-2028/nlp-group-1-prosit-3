"""Ayamra dictation demo (issue #8): the consultant's RNN (M1) against our fine-tuned Whisper (M3), side by side.

    M3_DIR=~/models/m3-whisper-small-afrispeech-4k M1_CKPT=~/models/m1-bilstm4-h512-sub-specaug/best.pt \
    M1_LM=~/models/m1-bilstm4-h512-lm4/lm4.arpa python -m demo.app    # from the repo root; see demo/README.md

Optional: PORT (default 7860), SHARE=1 for a public https link. M1_LM unset hides the language-model column.

Two tabs:
- Live: record or upload a clip, every loaded model transcribes it, with its time.
- Test clips: pick a clip from common/test_set.csv and see each model's saved transcript from
  eval/results/<run>/predictions.csv, its mistakes highlighted. No model runs, so it cannot fail.

Gradio, torch and the models are imported only inside load_models and build_ui, so tests/test_demo.py can
check the helpers without them. Michael's first version is demo/colab_demo.ipynb.
"""

import csv
import json
import os
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import jiwer

from common.data import load_audio, load_test_set
from common.score import normalize

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval" / "results"
CLIP_CACHE = ROOT / "data" / "afrispeech-test"  # where common.data.fetch_test_audio writes the test clips

MODELS = {  # column order on screen; "run" is the eval/results folder its WER and saved predictions come from
    "m3": {"tag": "M3, our recommendation", "name": "Fine-tuned Whisper-small", "params": "242M parameters",
           "run": "m3-whisper-small-afrispeech",
           "about": "Transformer pre-trained on 680,000 hours of speech, then fine-tuned 4,000 steps on AfriSpeech-200."},
    "m1": {"tag": "M1, the consultant's RNN", "name": "BiLSTM + CTC, greedy", "params": "23.7M parameters",
           "run": "m1-bilstm4-h512-sub-specaug",
           "about": "4-layer bidirectional LSTM trained from scratch on AfriSpeech-200, spelling letter by letter."},
    "m1lm": {"tag": "M1 + language model", "name": "BiLSTM + CTC + word 4-gram", "params": "23.7M + 4-gram LM",
             "run": "m1-bilstm4-h512-lm4",
             "about": "The same RNN, decoded by beam search (width 64) with a KenLM 4-gram of the training transcripts."},
}
LM_ALPHA, LM_BETA, LM_BEAM = 0.5, 0.0, 64  # chosen on dev in issue #36 (eval/results/m1-bilstm4-h512-lm4)
STILL_UPLOADING = ("No audio yet. If you just stopped recording, the clip may still be uploading "
                   "(slow on phones): wait a second and press Transcribe.")
TOO_SHORT = "The clip is shorter than half a second. Record a full sentence and try again."
COLORS = {"wrong": "#f87171", "missed": "#fbbf24", "extra": "#a78bfa"}


# ---------- helpers (no models, tested in tests/test_demo.py) ----------

def saved_wer(run: str, results: Path = RESULTS) -> float | None:
    """Overall test WER from eval/results/<run>/scores.json, or None when that run is not on this branch."""
    path = results / run / "scores.json"
    return json.loads(path.read_text())["overall"]["wer"] if path.exists() else None


@lru_cache
def predictions(run: str, results: Path = RESULTS) -> dict[str, str]:
    """audio_id -> saved hypothesis from eval/results/<run>/predictions.csv ({} when missing)."""
    path = results / run / "predictions.csv"
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r["audio_id"]: r["hypothesis"] for r in csv.DictReader(f)}


def word_diff(ref: str, hyp: str) -> tuple[list[tuple[str, str | None]], float]:
    """Hypothesis words labelled against the reference, for gr.HighlightedText, and the clip's WER.

    Uses jiwer's alignment on common.score.normalize text, so the marks agree with how WER is scored:
    "wrong" = substituted word, "extra" = inserted word, "missed" = reference word the model left out.
    """
    ref, hyp = normalize(ref), normalize(hyp or "")
    if not ref:
        return [(hyp, None)], 0.0
    out = jiwer.process_words(ref, hyp)
    r, h = out.references[0], out.hypotheses[0]
    spans = []
    for c in out.alignments[0]:
        if c.type == "delete":
            spans.append((" ".join(r[c.ref_start_idx:c.ref_end_idx]), "missed"))
        else:
            label = {"equal": None, "substitute": "wrong", "insert": "extra"}[c.type]
            spans.append((" ".join(h[c.hyp_start_idx:c.hyp_end_idx]), label))
    return [(text + " ", label) for text, label in spans], out.wer


def clip_choices(rows: list[dict], per_domain: int = 15, max_seconds: float = 15.0) -> list[tuple[str, str]]:
    """(label, audio_id) for the dropdown: the first short clips of each domain, in test-set order."""
    picked, count = [], Counter()
    for r in rows:
        if float(r["duration"]) <= max_seconds and count[r["domain"]] < per_domain:
            count[r["domain"]] += 1
            words = r["transcript"][:50] + ("..." if len(r["transcript"]) > 50 else "")
            picked.append((f"{r['domain']}, {r['accent']}, {float(r['duration']):.0f} s: {words}", r["audio_id"]))
    return picked


def local_clip(audio_id: str, cache: Path = CLIP_CACHE) -> str | None:
    """Path of the clip if fetch_test_audio already saved it here; never downloads."""
    path = cache / f"{audio_id}.wav"
    return str(path) if path.exists() else None


def show_clip(audio_id: str, rows: dict[str, dict], keys: list[str], cache: Path = CLIP_CACHE) -> list:
    """Outputs of the test-clip tab: reference, audio path, audio note, then (diff, WER line) per model."""
    if not audio_id:
        return ["", None, ""] + [[], ""] * len(keys)
    ref = rows[audio_id]["transcript"]
    audio = local_clip(audio_id, cache)
    note = "" if audio else ("Audio is not on this machine. Run `python -c \"from common.data import "
                             "fetch_test_audio; fetch_test_audio()\"` once to play clips.")
    out = [ref, audio, note]
    for k in keys:
        hyp = predictions(MODELS[k]["run"]).get(audio_id)
        if hyp is None:
            out += [[("no saved prediction for this clip", None)], ""]
            continue
        spans, wer = word_diff(ref, hyp)
        out += [spans, f"WER on this clip: **{wer:.0%}**"]
    return out


def make_live_handler(fns: dict, keys: list[str], hardware: str):
    """The Live tab's callback: audio path -> (transcript, time) per model, with a friendly message if no audio."""
    def run(path):
        if not path:  # phones fire the event before the recording has finished uploading
            return [STILL_UPLOADING, ""] * len(keys)
        audio = load_audio(path)  # librosa: any rate, any channels -> mono 16 kHz
        if len(audio) < 8000:
            return [TOO_SHORT, ""] * len(keys)
        out = []
        for k in keys:
            start = time.perf_counter()
            text = fns[k](audio)
            out += [text.strip() or "(no words recognised)", f"{time.perf_counter() - start:.2f} s on {hardware}"]
        return out
    return run


def card(key: str) -> str:
    m, wer = MODELS[key], saved_wer(MODELS[key]["run"])
    score = f"test WER <b>{wer:.1%}</b>" if wer is not None else "test WER not saved on this branch"
    return (f'<div class="card"><div class="tag">{m["tag"]}</div><div class="name">{m["name"]}</div>'
            f'<div class="meta">{m["params"]} &middot; {score}</div><div class="about">{m["about"]}</div></div>')


# ---------- models (loaded once, at startup) ----------

def need(var: str) -> Path:
    value = os.environ.get(var)
    if not value or not Path(value).expanduser().exists():
        raise SystemExit(f"{var} must point to an existing path (got {value!r}). See demo/README.md.")
    return Path(value).expanduser()


def load_models() -> tuple[dict, str]:
    """Load M3 and M1 (and the LM if M1_LM is set and pyctcdecode/kenlm import). Returns ({key: audio -> text}, hardware)."""
    import torch
    from transformers import pipeline

    from models.rnn_ctc.data import CHARS, waveform_to_log_mel
    from models.rnn_ctc.model import greedy_decode
    from models.rnn_ctc.predict import load_model
    from models.whisper_full.zero_shot import generate_kwargs

    m3_dir, m1_ckpt = need("M3_DIR"), need("M1_CKPT")
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")

    # Same decoding as the M3 test run: forced English, temperature fallback (eval/results/m3-whisper-small-afrispeech)
    whisper = pipeline("automatic-speech-recognition", model=str(m3_dir), device=device,
                       dtype=torch.float16 if cuda else torch.float32, chunk_length_s=30)
    gen = generate_kwargs(fallback=True, detect=False)
    rnn = load_model(m1_ckpt, device)

    @torch.no_grad()
    def rnn_log_probs(audio):
        feats = waveform_to_log_mel(audio).unsqueeze(0).to(device)
        return rnn(feats, torch.tensor([feats.shape[1]], device=device))

    fns = {"m3": lambda audio: whisper(audio, generate_kwargs=gen)["text"],
           "m1": lambda audio: greedy_decode(*rnn_log_probs(audio))[0]}

    lm_path = os.environ.get("M1_LM")
    if not lm_path:
        print("M1_LM not set: the language-model column is hidden.")
        return fns, "GPU" if cuda else "CPU"
    try:
        import kenlm  # noqa: F401  (pyctcdecode silently skips the LM without it)
        from pyctcdecode import build_ctcdecoder
    except ImportError as e:
        print(f"{e}: the language-model column is hidden (pip install pyctcdecode and kenlm to show it).")
        return fns, "GPU" if cuda else "CPU"
    decoder = build_ctcdecoder([""] + list(CHARS), kenlm_model_path=str(need("M1_LM")), alpha=LM_ALPHA, beta=LM_BETA)

    def rnn_lm(audio):
        log_probs, lengths = rnn_log_probs(audio)
        return decoder.decode(log_probs[: lengths[0], 0].float().cpu().numpy(), beam_width=LM_BEAM)

    fns["m1lm"] = rnn_lm  # its time includes the shared RNN pass, so it is comparable with greedy
    return fns, "GPU" if cuda else "CPU"


# ---------- interface ----------

# Deck palette (Prosit 2/3 slides): brown, kente gold, cream, near-black, green. Fonts fall back where absent.
SERIF = '"Bookman Old Style", "Bookman", "URW Bookman", Georgia, serif'
SANS = 'Calibri, Carlito, "Segoe UI", system-ui, sans-serif'
KENTE = ("repeating-linear-gradient(90deg, #B3261E 0 14px, #E3A21A 14px 28px, #0E6B45 28px 42px, "
         "#E3A21A 42px 56px, #1A1410 56px 62px)")
CSS = f"""
.gradio-container {{background: #E6D8C1 !important; font-family: {SANS};}}
.header {{background: #1A1410; color: #F4EDE1; border-radius: 14px; overflow: hidden;}}
.header .kente {{height: 10px; background: {KENTE};}}
.header .body {{padding: 18px 22px 16px;}}
.header .eyebrow {{color: #E3A21A; letter-spacing: .18em; font-size: .75rem; font-weight: 700;}}
.header h1 {{font-family: {SERIF}; color: #F4EDE1; margin: .3rem 0 .4rem; font-size: 1.8rem;}}
.header p {{margin: 0; color: #D9CDB8;}}
.header .adinkra {{color: #E3A21A; font-style: italic; font-size: .8rem; margin-top: .6rem;}}
.card {{border: 1px solid #D9CDB8; border-left: 5px solid #E3A21A; border-radius: 10px; padding: 12px 14px;
       background: #FFFDF8; color: #1A1410; min-height: 132px; box-sizing: border-box;}}
.card .tag {{font-size: .72rem; text-transform: uppercase; letter-spacing: .12em; color: #7A4A2A; font-weight: 700;}}
.card .name {{font-family: {SERIF}; font-weight: 700; font-size: 1.1rem; margin: 2px 0;}}
.card .meta {{font-size: .9rem; color: #5E4E40;}}
.card .about {{font-size: .8rem; color: #5E4E40; margin-top: 4px;}}
.footer .kente {{height: 6px; background: {KENTE}; margin-bottom: 8px;}}
.footer {{color: #5E4E40; font-size: .9rem;}}
"""
HEADER = """<div class="header"><div class="kente"></div><div class="body">
<div class="eyebrow">ICS554 NLP &middot; GROUP 1 &middot; PROSIT 3</div>
<h1>Ayamra dictation: RNN vs fine-tuned Whisper</h1>
<p>African-accented clinical English, transcribed by the consultant's RNN and by our fine-tuned Whisper.
Test WER = share of words wrong on our 1,000 AfriSpeech-200 test clips (lower is better).</p>
<div class="adinkra">Hwemudua &middot; the measuring stick</div></div></div>"""
# Gradio follows the phone's dark mode; the deck colours are light-only, so pin the light theme.
FORCE_LIGHT = """() => { const u = new URL(location.href);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); location.replace(u); } }"""


def theme():
    import gradio as gr
    return gr.themes.Base(
        primary_hue=gr.themes.colors.amber, neutral_hue=gr.themes.colors.stone,
        font=[gr.themes.Font("Calibri"), gr.themes.Font("Carlito"), "system-ui", "sans-serif"],
    ).set(
        body_background_fill="#E6D8C1", body_text_color="#1A1410",
        block_background_fill="#FFFDF8", block_border_color="#D9CDB8", block_label_text_color="#5E4E40",
        input_background_fill="#FFFFFF", color_accent="#E3A21A", color_accent_soft="#F6E3B8",
        button_primary_background_fill="#7A4A2A", button_primary_background_fill_hover="#5E3A20",
        button_primary_text_color="#F4EDE1",
    )


def build_ui(fns: dict, hardware: str):
    import gradio as gr

    live_keys = [k for k in MODELS if k in fns]
    clip_keys = [k for k in MODELS if predictions(MODELS[k]["run"])]
    rows = load_test_set()
    by_id = {r["audio_id"]: r for r in rows}
    choices = clip_choices(rows)

    with gr.Blocks(title="Ayamra dictation demo") as demo:
        gr.HTML(HEADER)
        with gr.Tab("Live: speak or upload"):
            audio = gr.Audio(sources=["microphone", "upload"], type="filepath",
                             label="Dictate a sentence, or upload a clip (any format)")
            button = gr.Button("Transcribe", variant="primary")
            live_out = []
            with gr.Row(equal_height=False):
                for k in live_keys:
                    with gr.Column(min_width=260):
                        gr.HTML(card(k))
                        live_out += [gr.Textbox(label="Transcript", lines=5), gr.Markdown()]
            run = make_live_handler(fns, live_keys, hardware)
            button.click(run, audio, live_out)
            # Transcribe when the clip has actually arrived on the server. stop_recording fires before a phone
            # finishes uploading, which gave "no audio yet"; change fires once the file is in place.
            auto = lambda path: run(path) if path else [gr.update()] * len(live_out)  # noqa: E731  (cleared: keep text)
            audio.change(auto, audio, live_out)

        with gr.Tab("Test clips: saved results"):
            gr.Markdown("Each model's transcript of a test clip, saved when it was scored. Nothing runs here. "
                        "Marks: **wrong** word, **missed** word (was said, not written), **extra** word.")
            pick = gr.Dropdown(choices=choices, value=choices[0][1] if choices else None, label="Test clip")
            ref = gr.Textbox(label="Reference: what the speaker read", lines=3)
            clip_audio = gr.Audio(label="Clip", type="filepath", interactive=False)
            note = gr.Markdown()
            clip_out = []
            with gr.Row(equal_height=False):
                for k in clip_keys:
                    with gr.Column(min_width=260):
                        gr.HTML(card(k))
                        clip_out += [gr.HighlightedText(label="Saved transcript", color_map=COLORS,
                                                        show_legend=True, combine_adjacent=True),
                                     gr.Markdown()]
            show = lambda audio_id: show_clip(audio_id, by_id, clip_keys)  # noqa: E731
            pick.change(show, pick, [ref, clip_audio, note, *clip_out])
            demo.load(show, pick, [ref, clip_audio, note, *clip_out])

        gr.HTML('<div class="footer"><div class="kente"></div>ICS554 NLP, Ashesi University, group 1, Prosit 3. '
                'First version by Michael Boadi (<code>demo/colab_demo.ipynb</code>). Code: <code>demo/app.py</code>.</div>')
    return demo


def main() -> None:
    fns, hardware = load_models()
    import numpy as np
    for fn in fns.values():  # warm-up: the first Whisper call on CPU is several times slower than the rest
        fn(np.zeros(16000, dtype=np.float32))
    build_ui(fns, hardware).queue().launch(
        server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)),
        share=os.environ.get("SHARE") == "1",  # https gradio.live link: phone browsers only allow the mic over https
        theme=theme(), css=CSS, js=FORCE_LIGHT)


if __name__ == "__main__":
    main()
