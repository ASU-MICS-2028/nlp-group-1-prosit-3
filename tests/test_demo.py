"""Helpers of demo/app.py. No model is loaded and gradio is not needed."""

import numpy as np
import soundfile as sf

from demo.app import (MODELS, STILL_UPLOADING, TOO_SHORT, WAITING, clip_choices, local_clip, make_live_handler,
                      predictions, saved_wer, show_clip, word_diff)


def test_saved_wer_reads_scores_json_and_tolerates_missing_runs(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "scores.json").write_text('{"overall": {"wer": 0.25, "cer": 0.1, "n": 4}}')
    assert saved_wer("run", tmp_path) == 0.25
    assert saved_wer("absent", tmp_path) is None


def test_every_demo_run_has_its_wer_on_main_except_the_lm_branch():
    assert saved_wer(MODELS["m3"]["run"]) == 0.1557
    assert saved_wer(MODELS["m1"]["run"]) == 0.4958


def test_word_diff_marks_wrong_extra_and_missed_words():
    spans, wer = word_diff("The patient has fever", "the patient has a feaver")
    assert spans == [("the patient has ", None), ("a ", "extra"), ("feaver ", "wrong")]
    assert wer == 0.5
    spans, _ = word_diff("blood pressure normal", "blood normal")
    assert ("pressure ", "missed") in spans


def test_word_diff_of_an_empty_hypothesis_is_all_missed():
    spans, wer = word_diff("two words", "")
    assert spans == [("two words ", "missed")] and wer == 1.0


def test_clip_choices_takes_short_clips_from_each_domain():
    rows = [{"audio_id": str(i), "domain": d, "accent": "twi", "duration": dur, "transcript": "x" * 60}
            for i, (d, dur) in enumerate([("clinical", "5"), ("clinical", "30"), ("general", "4"), ("clinical", "6")])]
    picked = clip_choices(rows, per_domain=1)
    assert [i for _, i in picked] == ["0", "2"]
    assert picked[0][0].startswith("clinical, twi, 5 s: ") and picked[0][0].endswith("...")


def test_local_clip_only_returns_files_already_cached(tmp_path):
    (tmp_path / "spk").mkdir()
    (tmp_path / "spk" / "clip.wav").write_bytes(b"")
    assert local_clip("spk/clip", tmp_path) == str(tmp_path / "spk" / "clip.wav")
    assert local_clip("spk/other", tmp_path) is None


def test_show_clip_uses_saved_predictions_without_audio(tmp_path):
    audio_id = next(iter(predictions(MODELS["m3"]["run"])))
    rows = {audio_id: {"transcript": "anything"}}
    out = show_clip(audio_id, rows, ["m3", "m1"], cache=tmp_path)
    assert out[0] == "anything" and out[1] is None and "fetch_test_audio" in out[2]
    assert len(out) == 3 + 2 * 2 and out[4].startswith("WER on this clip")


def test_live_handler_streams_one_model_at_a_time_and_is_friendly_without_audio(tmp_path):
    fake = {"a": lambda audio: " hello ", "b": lambda audio: ""}
    run = make_live_handler(fake, ["a", "b"], "CPU")
    assert list(run(None)) == [[STILL_UPLOADING, ""] * 2]
    short, long = tmp_path / "short.wav", tmp_path / "long.wav"
    sf.write(short, np.zeros(1000, dtype=np.float32), 16000)
    sf.write(long, np.zeros(44100, dtype=np.float32), 44100)  # another sample rate is resampled
    assert list(run(str(short))) == [[TOO_SHORT, ""] * 2]
    steps = list(run(str(long)))
    assert steps[0] == [WAITING, ""] * 2  # every column says it is queued before the first model runs
    assert steps[1][0] == "hello" and steps[1][1].endswith("s on CPU") and steps[1][2] == WAITING
    assert steps[-1][2] == "(no words recognised)" and len(steps) == 3


def test_every_headline_model_has_a_saved_score():
    assert list(MODELS) == ["m3", "m4", "m3zs", "m2", "m1lm", "m1"]
    assert all(saved_wer(m["run"]) is not None for m in MODELS.values())
