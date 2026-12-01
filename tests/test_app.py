import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from silentspeech import cleanup  # noqa: E402
from silentspeech.engine import resample, limit_size  # noqa: E402
from silentspeech import app  # noqa: E402


def test_basic_cleanup():
    assert cleanup.basic("IT'S SUNNY TODAY") == "It's sunny today."
    assert cleanup.basic("WHAT TIME IS IT") == "What time is it?"
    assert cleanup.basic("I THINK I'M FINE") == "I think I'm fine."
    assert cleanup.basic("   ") == ""


def test_llm_cleanup_falls_back_without_ollama(monkeypatch):
    import ollama

    class Boom:
        def __init__(self, *a, **k):
            raise ConnectionError("no server")
    monkeypatch.setattr(ollama, "Client", Boom)
    assert cleanup.llm("HELLO THERE") == "Hello there."


def test_resample_keeps_duration():
    frames = np.zeros((60, 4, 4, 3), np.uint8)     # 2 s at 30 fps
    assert len(resample(frames, 30)) == 50          # 2 s at 25 fps
    assert len(resample(np.zeros((32, 4, 4, 3), np.uint8), 16)) == 50
    assert len(resample(frames, 25.2)) == 60        # already ~25: untouched


def test_limit_size():
    big = np.zeros((2, 2560, 1440, 3), np.uint8)
    assert max(limit_size(big).shape[1:3]) == 960
    small = np.zeros((2, 480, 640, 3), np.uint8)
    assert limit_size(small) is small


def test_segment_by_motion_cuts_at_still_moment():
    rng = np.random.default_rng(0)
    crops = rng.integers(0, 255, (400, 8, 8)).astype(np.uint8)  # 16 s of "talking"
    crops[120:130] = 0                                         # mouth still at 4.8-5.2 s
    segs = app.segment_by_motion(crops, target=5.0, slack=1.5)
    assert segs[0][0] == 0 and segs[-1][1] == 400
    assert all(a < b for a, b in segs)
    assert 118 <= segs[0][1] <= 131
    assert app.segment_by_motion(crops[:100]) == [(0, 100)]


def test_parse_script_and_srt():
    assert app.parse_script("1-2.5,4-6") == [(1.0, 2.5), (4.0, 6.0)]
    assert app.srt_time(3723.456) == "01:02:03,456"


def test_overlay_draws_without_changing_size():
    f = np.zeros((480, 640, 3), np.uint8)
    out = app.draw_overlay(f, "ready", "hello there " * 20, True, 1.2, mouth=np.zeros((96, 96), np.uint8))
    assert out.shape == f.shape and out.any()
    assert not f.any()  # input untouched


def test_push_to_talk_hold_and_toggle():
    from pynput import keyboard
    events = []
    ptt = app.PushToTalk("right_option", False, events.append)
    ptt._press(keyboard.Key.alt_r); ptt._press(keyboard.Key.alt_r)   # key repeat ignored
    ptt._press(keyboard.Key.shift)                                    # other keys ignored
    ptt._release(keyboard.Key.alt_r)
    assert events == [True, False]
    events.clear()
    t = app.PushToTalk("right_option", True, events.append)
    t._press(keyboard.Key.alt_r); t._release(keyboard.Key.alt_r)
    assert events == [None]


def test_short_hold_is_ignored_and_long_hold_queues_job(monkeypatch):
    args = SimpleNamespace(type=False, key="right_option")
    live = app.Live(args)
    live.set_recording(True)
    live.set_recording(False)
    assert live.jobs.empty() and "too short" in live.status
    live.set_recording(True)
    live.frames = [np.zeros((4, 4, 3), np.uint8)] * 40
    live.t_start -= 1.6
    live.set_recording(False)
    frames, fps = live.jobs.get_nowait()
    assert len(frames) == 40 and 20 < fps < 30


def test_typist_types_with_trailing_space():
    t = app.Typist(False)
    typed = []
    t.enabled, t.ctrl = True, SimpleNamespace(type=typed.append)
    t.type("Hello.")
    t.type("")
    assert typed == ["Hello. "]


CLIP = os.path.join(ROOT, "work", "testset", "clips", "VgOm8nqPlD4_02.mp4")
WEIGHTS = os.path.join(ROOT, "chaplin", "benchmarks", "LRS3", "models", "LRS3_V_WER19.1", "model.pth")


@pytest.mark.skipif(not (os.path.exists(CLIP) and os.path.exists(WEIGHTS)), reason="needs weights + test clip")
def test_engine_reads_lips_on_real_clip():
    from silentspeech.engine import LipReader
    r = LipReader(beam_size=5).transcribe_file(CLIP)
    assert r.face_ratio > 0.95
    words = set(r.text.lower().split())
    # reference: "why do some asks succeed when other asks fail"
    assert len(words & {"why", "some", "succeed", "when", "fail"}) >= 3, r.text


def test_worker_counts_pending_until_decode_finishes():
    """Regression: the app used to report idle while the last queued phrase was still decoding."""
    args = SimpleNamespace(type=False, key="right_option", llm=None)
    live = app.Live(args)

    class FakeReader:
        def transcribe_frames(self, frames, fps):
            assert not live.idle()  # still busy while decoding
            return SimpleNamespace(text="HELLO THERE", seconds=0.1, frames=len(frames), face_frames=len(frames),
                                   face_ratio=1.0)
    live.reader = FakeReader()
    live.ready.set()
    for _ in range(2):
        live.set_recording(True)
        live.frames = [np.zeros((4, 4, 3), np.uint8)] * 30
        live.t_start -= 1.2
        live.set_recording(False)
    assert live.pending == 2 and not live.idle()
    # drain the queue the way Live.worker does, minus the model load
    for _ in range(2):
        try:
            live.handle(*live.jobs.get_nowait())
        finally:
            live.pending -= 1
    assert live.idle() and live.text == "Hello there." and len(live.history) == 2


def test_question_words_get_question_marks():
    assert cleanup.basic("WHAT'S THE SECRET TO CHANGE") == "What's the secret to change?"
    assert cleanup.basic("SHOULD WE GO") == "Should we go?"


def test_commands_are_not_questions():
    assert cleanup.basic("DO NOT SEND THAT") == "Do not send that."
    assert cleanup.basic("CAN YOU HEAR ME") == "Can you hear me?"


def test_typist_never_sends_newlines():
    t = app.Typist(False)
    typed = []
    t.enabled, t.ctrl = True, SimpleNamespace(type=typed.append)
    t.type("line one\nline two\t")
    assert typed == ["line one line two "]


def test_low_face_ratio_is_shown_not_typed():
    args = SimpleNamespace(type=False, key="right_option", llm=None)
    live = app.Live(args)
    typed = []
    live.typist = SimpleNamespace(type=typed.append)
    live.reader = SimpleNamespace(transcribe_frames=lambda f, fps: SimpleNamespace(
        text="IT'S GOING TO BE A LOT OF FUN", seconds=0.1, frames=50, face_frames=20, face_ratio=0.4))
    live.handle(np.zeros((50, 4, 4, 3), np.uint8), 25.0)
    assert typed == [] and "not used" in live.text


def test_model_load_failure_exits_instead_of_hanging(monkeypatch, tmp_path):
    import cv2
    clip = str(tmp_path / "black.mp4")
    vw = cv2.VideoWriter(clip, cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    for _ in range(10):
        vw.write(np.zeros((48, 64, 3), np.uint8))
    vw.release()

    def boom(*a, **k):
        raise FileNotFoundError("missing weights")
    monkeypatch.setattr(app, "LipReader", boom)
    with pytest.raises(SystemExit) as e:
        app.main(["live", "--camera", clip, "--script", "0-0.2", "--no-preview", "--no-type"])
    assert "missing weights" in str(e.value)


def test_bad_script_is_a_clean_error():
    with pytest.raises(SystemExit):
        app.parse_script("abc,5-")


def test_long_recording_is_decoded_in_pieces():
    args = SimpleNamespace(type=False, key="right_option", llm=None)
    live = app.Live(args)
    rng = np.random.default_rng(1)
    crops = rng.integers(0, 255, (400, 8, 8)).astype(np.uint8)  # 16 s at 25 fps
    decoded = []
    live.reader = SimpleNamespace(
        mouth_crops=lambda frames, fps: (crops, 400, 400),
        decode_crops=lambda c: decoded.append(len(c)) or f"PIECE{len(decoded)}")
    res = live.transcribe(np.zeros((480, 4, 4, 3), np.uint8), 30.0)
    assert len(decoded) >= 3 and sum(decoded) == 400
    assert res.text.startswith("PIECE1 PIECE2") and res.face_ratio == 1.0
