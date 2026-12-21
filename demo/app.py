"""Ayamra dictation demo (issue #8): one web page that transcribes the same clip with our six headline models.

The project compares speech recognisers on African-accented clinical English (AfriSpeech-200), from the
consultant's RNN (M1) to our fine-tuned Whisper (M3). The tables in eval/results/ give the numbers; this page
lets a listener hear and see the difference on their own voice.

Run it from the repo root (see demo/README.md for downloading the models and the VM setup):

    M3_DIR=~/models/m3-whisper-small-afrispeech-4k M1_CKPT=~/models/m1-bilstm4-h512-sub-specaug/best.pt \
    M1_LM=~/models/m1-bilstm4-h512-lm4/lm4.arpa python -m demo.app

Environment variables:
- M3_DIR, M1_CKPT (required): the fine-tuned Whisper folder and the BiLSTM checkpoint.
- M1_LM, M2_DIR, M4_DIR, M3_ZEROSHOT (optional; unset hides that column): the KenLM 4-gram file,
  the wav2vec 2.0 folder, the LoRA adapter folder, a Hub Whisper name such as openai/whisper-small.
- PORT (default 7860), SHARE=1 for a public https gradio.live link (phones only allow the mic over https).

Two tabs:
- Live: speak or upload. Once the clip has uploaded, every loaded model transcribes it in turn and its column
  fills in with the transcript and the time taken. The button label shows the state:
  Recording... -> Uploading audio... -> Transcribing... -> Transcribe.
- Test clips: saved results. Pick a clip from common/test_set.csv and see each model's saved transcript from
  eval/results/<run>/predictions.csv, its mistakes highlighted, and that clip's WER. No model runs here,
  so this tab still works if the live models fail.

Gradio, torch and the models are imported only inside the functions that need them, so tests/test_demo.py can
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

MODELS = {  # screen order (two rows of three); "run" is the eval/results folder its WER and saved predictions come from
    "m3": {"tag": "M3, our recommendation", "name": "Fine-tuned Whisper-small", "params": "242M parameters",
           "run": "m3-whisper-small-afrispeech",
           "about": "Transformer pre-trained on 680,000 hours of speech, then fine-tuned 4,000 steps on AfriSpeech-200."},
    "m4": {"tag": "M4, the light alternative", "name": "Whisper-small + LoRA r32", "params": "242M + 3.5M adapter",
           "run": "m4-whisper-small-lora-r32",
           "about": "The same pre-trained Whisper, frozen, with small rank-32 adapters trained on AfriSpeech-200 (1.5% of the weights)."},
    "m3zs": {"tag": "M3, day one", "name": "Whisper-small, zero-shot", "params": "242M parameters",
             "run": "m3-whisper-small-zeroshot-fallback",
             "about": "Pre-trained Whisper as downloaded, never trained on AfriSpeech. Forced English, temperature fallback."},
    "m2": {"tag": "M2, self-supervised encoder", "name": "wav2vec 2.0 base, fine-tuned", "params": "95M parameters",
           "run": "m2-wav2vec2-base-960h-keephead-nounk",
           "about": "Pre-trained on unlabelled speech, fine-tuned on AfriSpeech-200 with its letter layer. Cannot write digits."},
    "m1lm": {"tag": "M1 + language model", "name": "BiLSTM + CTC + word 4-gram", "params": "23.7M + 4-gram LM",
             "run": "m1-bilstm4-h512-lm4",
             "about": "The consultant's RNN, decoded by beam search (width 64) with a KenLM 4-gram of the training transcripts."},
    "m1": {"tag": "M1, the consultant's RNN", "name": "BiLSTM + CTC, greedy", "params": "23.7M parameters",
           "run": "m1-bilstm4-h512-sub-specaug",
           "about": "4-layer bidirectional LSTM trained from scratch on AfriSpeech-200, spelling letter by letter."},
}
LM_ALPHA, LM_BETA, LM_BEAM = 0.5, 0.0, 64  # chosen on dev in issue #36 (eval/results/m1-bilstm4-h512-lm4)
STILL_UPLOADING = ("No audio yet. Record or upload a clip; it is transcribed by itself as soon as it has "
                   "finished uploading.")
WAITING = "Waiting for its turn..."
TOO_SHORT = "The clip is shorter than half a second. Record a full sentence and try again."
COLORS = {"wrong": "#f87171", "missed": "#fbbf24", "extra": "#a78bfa"}


# ---------- helpers (no models, tested in tests/test_demo.py) ----------

def saved_wer(run: str, results: Path = RESULTS) -> float | None:
    """Return a model's overall test WER, read from eval/results/<run>/scores.json.

    Args: run, the results folder name (MODELS[key]["run"]); results, the folder that holds the runs.
    Returns the WER as a fraction (0.25 = 25% of words wrong), or None when that run is not on this branch,
    so the card can say "not saved" instead of crashing. The number is read, never typed in, so the page
    always agrees with the scored results.
    """
    path = results / run / "scores.json"
    return json.loads(path.read_text())["overall"]["wer"] if path.exists() else None


@lru_cache
def predictions(run: str, results: Path = RESULTS) -> dict[str, str]:
    """Return {audio_id: saved transcript} from eval/results/<run>/predictions.csv, or {} when it is missing.

    These are the transcripts each model wrote for the test set when it was scored. lru_cache reads each CSV
    once per process, so switching clips in the Test clips tab does not re-read the file.
    "utf-8-sig" drops the byte-order mark some tools write at the start of a CSV.
    """
    path = results / run / "predictions.csv"
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r["audio_id"]: r["hypothesis"] for r in csv.DictReader(f)}


def word_diff(ref: str, hyp: str) -> tuple[list[tuple[str, str | None]], float]:
    """Label each word of a model's transcript against the reference, for gr.HighlightedText.

    Args: ref, what the speaker read; hyp, what the model wrote (None or "" counts as no words).
    Returns (spans, wer): spans is a list of (text, label) where label is None (correct), "wrong"
    (substituted), "extra" (inserted) or "missed" (a reference word the model left out, shown so the
    listener sees what was dropped); wer is this clip's word error rate.

    Steps: both texts go through common.score.normalize (lower case, no punctuation), the same cleaning
    used for scoring. jiwer.process_words then aligns the two word lists (minimum edit distance), the same
    alignment that computes WER, so the colours always add up to the WER shown. Each aligned chunk becomes
    one span; a trailing space keeps the words apart on screen.
    """
    ref, hyp = normalize(ref), normalize(hyp or "")
    if not ref:  # nothing to compare against
        return [(hyp, None)], 0.0
    out = jiwer.process_words(ref, hyp)
    r, h = out.references[0], out.hypotheses[0]
    spans = []
    for c in out.alignments[0]:
        if c.type == "delete":  # the words exist only in the reference, so take them from there
            spans.append((" ".join(r[c.ref_start_idx:c.ref_end_idx]), "missed"))
        else:
            label = {"equal": None, "substitute": "wrong", "insert": "extra"}[c.type]
            spans.append((" ".join(h[c.hyp_start_idx:c.hyp_end_idx]), label))
    return [(text + " ", label) for text, label in spans], out.wer


def clip_choices(rows: list[dict], per_domain: int = 15, max_seconds: float = 15.0) -> list[tuple[str, str]]:
    """Pick the clips offered in the Test clips dropdown.

    Args: rows, the test set (common.data.load_test_set); per_domain, how many clips per domain (clinical,
    general); max_seconds, the longest clip allowed, so the demo stays quick to listen to.
    Returns (label, audio_id) pairs in test-set order: the first short clips of each domain. The label
    shows domain, accent, length and the start of the transcript; Gradio returns the audio_id when picked.
    """
    picked, count = [], Counter()
    for r in rows:
        if float(r["duration"]) <= max_seconds and count[r["domain"]] < per_domain:
            count[r["domain"]] += 1
            words = r["transcript"][:50] + ("..." if len(r["transcript"]) > 50 else "")
            picked.append((f"{r['domain']}, {r['accent']}, {float(r['duration']):.0f} s: {words}", r["audio_id"]))
    return picked


def local_clip(audio_id: str, cache: Path = CLIP_CACHE) -> str | None:
    """Return the path of a test clip's .wav if fetch_test_audio already saved it in cache, else None.

    The page never downloads audio: the tab must work offline and instantly, so a missing clip just
    shows a note instead of a player.
    """
    path = cache / f"{audio_id}.wav"
    return str(path) if path.exists() else None


def show_clip(audio_id: str, rows: dict[str, dict], keys: list[str], cache: Path = CLIP_CACHE) -> list:
    """Build everything the Test clips tab shows for one clip.

    Args: audio_id, the picked clip ("" or None when nothing is picked); rows, {audio_id: test-set row};
    keys, the MODELS keys that have saved predictions (one column each); cache, where clips may be saved.
    Returns a flat list in the order of the tab's output components: reference text, audio path (or None),
    a note on how to get the audio, then two values per model: the word_diff spans and a "WER on this clip"
    line. A model with no saved transcript for this clip says so instead of showing a diff.
    """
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
    """Build the Live tab's transcription function.

    Args: fns, {model key: function that takes 16 kHz mono audio and returns text} (from load_models);
    keys, the models to show, in screen order; hardware, "CPU" or "GPU", printed next to each time.
    Returns run(path), a generator. Each value it yields is a flat list with two entries per model
    (transcript, time line), matching the output boxes on the page.

    Why a generator: Gradio updates the page every time a handler yields, so the columns fill in one model
    at a time instead of all appearing only after the slowest model finishes.
    """
    def run(path):
        """Transcribe the clip at path with every model in turn, yielding the page's text after each one.

        Steps: no path -> yield the STILL_UPLOADING message and stop. Load the audio (any format, rate or
        channels become mono 16 kHz). Under 8,000 samples (half a second) -> yield TOO_SHORT and stop.
        Otherwise yield WAITING in every column, then for each model: time it, put its transcript
        (or "(no words recognised)" if empty) and "x.xx s on CPU" in its two slots, and yield.
        A copy of the list is yielded each time so Gradio never sees a list that changes later.
        """
        if not path:  # phones fire the event before the recording has finished uploading
            yield [STILL_UPLOADING, ""] * len(keys)
            return
        audio = load_audio(path)
        if len(audio) < 8000:
            yield [TOO_SHORT, ""] * len(keys)
            return
        out = [WAITING, ""] * len(keys)
        yield list(out)
        for i, k in enumerate(keys):
            start = time.perf_counter()
            text = fns[k](audio)
            out[2 * i: 2 * i + 2] = [text.strip() or "(no words recognised)",
                                     f"{time.perf_counter() - start:.2f} s on {hardware}"]
            yield list(out)
    return run


def card(key: str) -> str:
    """Return the HTML card above a model's column: tag, name, size, saved test WER and a one-line description."""
    m, wer = MODELS[key], saved_wer(MODELS[key]["run"])
    score = f"test WER <b>{wer:.1%}</b>" if wer is not None else "test WER not saved on this branch"
    return (f'<div class="card"><div class="tag">{m["tag"]}</div><div class="name">{m["name"]}</div>'
            f'<div class="meta">{m["params"]} &middot; {score}</div><div class="about">{m["about"]}</div></div>')


# ---------- models (loaded once, at startup) ----------

def need(var: str) -> Path:
    """Return the path in environment variable var, or stop the app with a clear message if unset or missing.

    Failing at start with the variable's name is easier to fix than a crash deep inside a model loader.
    """
    value = os.environ.get(var)
    if not value or not Path(value).expanduser().exists():
        raise SystemExit(f"{var} must point to an existing path (got {value!r}). See demo/README.md.")
    return Path(value).expanduser()


def load_models() -> tuple[dict, str]:
    """Load every model the environment variables point to, once, at startup.

    Returns (fns, hardware): fns maps a MODELS key to a function audio -> text (audio is a mono 16 kHz
    float array); hardware is "GPU" if CUDA is available, else "CPU".

    Steps: M3 (fine-tuned Whisper) and M1 (BiLSTM + CTC, greedy) are required. M3 zero-shot, M4 (LoRA) and
    M2 (wav2vec 2.0) are added when their variables are set. M1 + LM is added when M1_LM is set and
    pyctcdecode and kenlm import; otherwise the reason is printed and the column is hidden. Each model is
    decoded exactly as in its scored test run, so the live page matches the WER on its card.
    torch and transformers are imported here, not at the top, so the tests can import this file without them.
    """
    import torch
    from transformers import pipeline

    from models.rnn_ctc.data import CHARS, waveform_to_log_mel
    from models.rnn_ctc.model import greedy_decode
    from models.rnn_ctc.predict import load_model
    from models.whisper_full.zero_shot import generate_kwargs

    m3_dir, m1_ckpt = need("M3_DIR"), need("M1_CKPT")
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    hardware = "GPU" if cuda else "CPU"
    gen = generate_kwargs(fallback=True, detect=False)  # forced English, temperature fallback, like the M3 test run

    def whisper_fn(name):
        """Load a Whisper model (local folder, LoRA adapter folder or Hub name) and return audio -> text.

        All Whisper columns decode like the M3 test run (gen above). chunk_length_s=30 lets clips longer than
        Whisper's 30 s window be split and joined. Half precision on GPU only, since CPUs are slow at it.
        A LoRA folder loads its base model plus the adapter (needs peft installed).
        """
        asr = pipeline("automatic-speech-recognition", model=name, device=device,
                       dtype=torch.float16 if cuda else torch.float32, chunk_length_s=30)

        def transcribe(audio):
            """Return the text this Whisper model hears in audio."""
            return asr(audio, generate_kwargs=gen)["text"]

        return transcribe

    rnn = load_model(m1_ckpt, device)

    @torch.no_grad()
    def rnn_log_probs(audio):
        """Run the BiLSTM on one clip: audio -> log-mel features -> (per-frame letter log-probabilities, lengths).

        Shared by the greedy and LM columns. no_grad skips gradient bookkeeping: faster, less memory.
        """
        feats = waveform_to_log_mel(audio).unsqueeze(0).to(device)  # add a batch dimension of 1
        return rnn(feats, torch.tensor([feats.shape[1]], device=device))

    def rnn_greedy(audio):
        """M1 greedy CTC decoding: take the likeliest letter per frame, merge repeats, drop blanks."""
        log_probs, lengths = rnn_log_probs(audio)
        texts = greedy_decode(log_probs, lengths)  # one text per clip in the batch
        return texts[0]  # the batch holds only this clip

    fns = {"m3": whisper_fn(str(m3_dir)), "m1": rnn_greedy}

    # Optional columns: each env var unset hides its column.
    if os.environ.get("M3_ZEROSHOT"):  # e.g. openai/whisper-small (downloaded from the Hugging Face Hub)
        fns["m3zs"] = whisper_fn(os.environ["M3_ZEROSHOT"])
    if os.environ.get("M4_DIR"):
        fns["m4"] = whisper_fn(str(need("M4_DIR")))
    if os.environ.get("M2_DIR"):
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        from models.wav2vec2.predict import transcribe

        m2_dir = str(need("M2_DIR"))
        w2v_proc = Wav2Vec2Processor.from_pretrained(m2_dir)
        w2v = Wav2Vec2ForCTC.from_pretrained(m2_dir).to(device).eval()

        def wav2vec2(audio):
            """M2 greedy decoding, as in its test run. transcribe turns <unk> (a symbol the model cannot
            write, mostly digits) into a space, not "", so the words on either side are not glued together."""
            return transcribe(audio, w2v, w2v_proc, device)

        fns["m2"] = wav2vec2

    lm_path = os.environ.get("M1_LM")
    if not lm_path:
        print("M1_LM not set: the language-model column is hidden.")
        return fns, hardware
    try:
        import kenlm  # noqa: F401  (pyctcdecode silently skips the LM without it)
        from pyctcdecode import build_ctcdecoder
    except ImportError as e:
        print(f"{e}: the language-model column is hidden (pip install pyctcdecode and kenlm to show it).")
        return fns, hardware
    # The decoder's labels must match the RNN's outputs: index 0 is the CTC blank (""), then the letters.
    decoder = build_ctcdecoder([""] + list(CHARS), kenlm_model_path=str(need("M1_LM")), alpha=LM_ALPHA, beta=LM_BETA)

    def rnn_lm(audio):
        """M1 + LM: beam search over the RNN's letter probabilities, scored with the word 4-gram.

        alpha weights the LM, beta rewards each word, beam is how many partial transcripts are kept (issue #36).
        Its time includes the shared RNN pass, so it is comparable with the greedy column.
        """
        log_probs, lengths = rnn_log_probs(audio)
        return decoder.decode(log_probs[: lengths[0], 0].float().cpu().numpy(), beam_width=LM_BEAM)

    fns["m1lm"] = rnn_lm
    return fns, hardware


def remote_models(url: str, key: str) -> tuple[dict, str]:
    """The six models on Modal (demo/modal_models.py) instead of on this machine, for a server without them.

    Returns (fns, hardware) like load_models. Each function sends one clip to url and returns the transcript.
    The time on the page then includes the network; the first request after Modal has been idle also waits
    while the models load (about a minute).

    Args:
        url: the endpoint modal deploy printed (MODELS_URL).
        key: the shared secret (MODELS_KEY), sent as a bearer token so only this page can use the models.
    """
    import base64
    import urllib.request

    import numpy as np

    def call(model):
        """Return a function audio -> text that asks Modal to run model."""
        def transcribe(audio):
            """Send the 16 kHz samples to Modal as float32 bytes and return the text it heard."""
            body = json.dumps({"model": model,
                               "audio": base64.b64encode(np.asarray(audio, dtype=np.float32).tobytes()).decode()})
            req = urllib.request.Request(url, data=body.encode(), method="POST", headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=300) as r:  # a cold start loads all six models first
                return json.loads(r.read())["text"]
        return transcribe

    return {k: call(k) for k in MODELS}, "CPU (Modal)"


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
    """Return the Gradio theme in the deck's colours (brown buttons, gold accents, cream background)."""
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
    """Lay out the page and connect its events. Returns the gr.Blocks app (not yet launched).

    Args: fns and hardware from load_models. Live columns are the MODELS that loaded; Test clips columns
    are the MODELS with saved predictions on this branch. Both keep the MODELS order, in rows of three.
    """
    import gradio as gr

    live_keys = []  # the models that loaded, in MODELS order
    clip_keys = []  # the models with saved test predictions, in MODELS order
    for k in MODELS:
        if k in fns:
            live_keys.append(k)
        if predictions(MODELS[k]["run"]):
            clip_keys.append(k)
    rows = load_test_set()
    by_id = {r["audio_id"]: r for r in rows}
    choices = clip_choices(rows)

    with gr.Blocks(title="Ayamra dictation demo") as demo:
        gr.HTML(HEADER)
        with gr.Tab("Live: speak or upload"):
            audio = gr.Audio(sources=["microphone", "upload"], type="filepath",
                             label="Dictate a sentence, or upload a clip (any format)")
            button = gr.Button("Transcribe", variant="primary")
            live_out = []  # (transcript box, time line) per model, in live_keys order
            for row in (live_keys[:3], live_keys[3:]):
                with gr.Row(equal_height=False):
                    for k in row:
                        with gr.Column(min_width=260):
                            gr.HTML(card(k))
                            live_out += [gr.Textbox(label="Transcript", lines=4), gr.Markdown()]
            run = make_live_handler(fns, live_keys, hardware)

            def idle():
                """Return a fresh button update that unlocks it as "Transcribe" (Gradio may consume an update dict once used)."""
                return gr.update(value="Transcribe", interactive=True)

            def busy(label):
                """Return a button update that shows label and locks the button so it cannot be pressed."""
                return gr.update(value=label, interactive=False)

            def transcribe(path):
                """Run every model on the clip, streaming the button state plus all columns to the page.

                The button's label is the status: it reads "Transcribing..." (locked) while models run and
                goes back to "Transcribe" when done. Without audio, it shows the STILL_UPLOADING message.
                """
                if not path:
                    yield [idle(), *next(run(None))]
                    return
                for out in run(path):
                    yield [busy("Transcribing..."), *out]
                yield [idle(), *out]

            def on_new_audio(path):
                """Start transcribing by itself when a clip arrives; a cleared clip (new recording, X) changes nothing."""
                if path:
                    yield from transcribe(path)
                else:
                    yield [gr.update()] * (1 + len(live_out))

            # Phones fire stop_recording before the clip has reached the server, so pressing Transcribe then
            # would find no audio. The button is therefore locked until change fires, which happens once the
            # file is in place, and transcription then starts by itself. queue=False: label changes are instant.
            audio.start_recording(lambda: busy("Recording..."), None, button, queue=False)
            audio.stop_recording(lambda: busy("Uploading audio..."), None, button, queue=False)
            audio.clear(idle, None, button, queue=False)
            audio.change(on_new_audio, audio, [button, *live_out], show_progress="minimal")
            button.click(transcribe, audio, [button, *live_out], show_progress="minimal")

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

            def show(audio_id):
                """Fill the tab for the picked clip (show_clip with this page's test set and columns)."""
                return show_clip(audio_id, by_id, clip_keys)

            pick.change(show, pick, [ref, clip_audio, note, *clip_out])
            demo.load(show, pick, [ref, clip_audio, note, *clip_out])  # fill the first clip when the page opens

        gr.HTML('<div class="footer"><div class="kente"></div>ICS554 NLP, Ashesi University, group 1, Prosit 3. '
                'First version by Michael Boadi (<code>demo/colab_demo.ipynb</code>). Code: <code>demo/app.py</code>.</div>')
    return demo


def main() -> None:
    """Load the models (or, with MODELS_URL set, use them on Modal), warm them up, then serve the page on
    0.0.0.0:PORT (all network interfaces).

    Warm-up: each model transcribes one second of silence first, because the first call (especially Whisper
    on CPU) is several times slower than the rest; without it the first visitor would see a misleading time.
    .queue() lets generator handlers stream their updates to the page.
    """
    if os.environ.get("MODELS_URL"):  # the models run on Modal (demo/modal_models.py), which warms them itself
        fns, hardware = remote_models(os.environ["MODELS_URL"], os.environ["MODELS_KEY"])
    else:
        fns, hardware = load_models()
        import numpy as np
        for fn in fns.values():
            fn(np.zeros(16000, dtype=np.float32))
    build_ui(fns, hardware).queue().launch(
        server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")),
        share=os.environ.get("SHARE") == "1",  # https gradio.live link: phone browsers only allow the mic over https
        theme=theme(), css=CSS, js=FORCE_LIGHT)


if __name__ == "__main__":
    main()
