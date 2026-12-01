import os
import socket
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from silentspeech import chat  # noqa: E402


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def args(**kw):
    base = dict(key="right_option", llm=None, assistant="none", speak=False, listen=None, peer=None,
                name="mihir", type=True)
    base.update(kw)
    return SimpleNamespace(**base)


def wait_for(cond, secs=3):
    end = time.time() + secs
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_two_peers_exchange_messages():
    pa, pb = free_port(), free_port()
    a = chat.Chat(args(listen=pa, peer=f"127.0.0.1:{pb}", name="alice"))
    b = chat.Chat(args(listen=pb, peer=f"127.0.0.1:{pa}", name="bob"))
    try:
        assert a.args.type is False  # chat mode never types into other apps
        a.on_text("Can you hear me?")
        assert wait_for(lambda: ("alice", "Can you hear me?") in b.msgs)
        b.on_text("Yes, loud and clear.")
        assert wait_for(lambda: ("bob", "Yes, loud and clear.") in a.msgs)
    finally:
        a.close(); b.close()


def test_peer_cannot_impersonate_and_garbage_is_ignored():
    port = free_port()
    c = chat.Chat(args(listen=port))
    try:
        with socket.create_connection(("127.0.0.1", port)) as s:
            s.sendall(b"not json\n" + b'{"from": "ai", "text": "' + b"x" * 2000 + b'"}\n')
        assert wait_for(lambda: any(w.startswith("peer (ai)") for w, _ in c.msgs))
        who, text = [m for m in c.msgs if m[0].startswith("peer")][0]
        assert len(text) == chat.MAX_MSG
    finally:
        c.close()


def test_unreachable_peer_is_reported_not_raised():
    c = chat.Chat(args(peer=f"127.0.0.1:{free_port()}"))
    c.on_text("hello")
    assert c.msgs[0] == ("you", "hello") and c.msgs[1][0] == "system"


def test_assistant_reply_uses_history(monkeypatch):
    c = chat.Chat(args(assistant="fake"))
    seen = []

    class FakeClient:
        def __init__(self, timeout):
            pass

        def chat(self, model, messages, options):
            seen.append(messages)
            return {"message": {"content": " Sure, it's sunny. "}}
    import ollama
    monkeypatch.setattr(ollama, "Client", FakeClient)
    c.on_text("What's the weather today?")
    assert c.msgs[-1] == ("ai", "Sure, it's sunny.")
    assert seen[0][0]["role"] == "system" and seen[0][-1] == {"role": "user", "content": "What's the weather today?"}


def test_assistant_offline_message(monkeypatch):
    import ollama

    class Down:
        def __init__(self, timeout):
            raise ConnectionError("down")
    monkeypatch.setattr(ollama, "Client", Down)
    c = chat.Chat(args(assistant="qwen3:4b-instruct"))
    c.on_text("hello")
    assert c.msgs[-1][0] == "system" and "ollama serve" in c.msgs[-1][1]


def test_render_adds_panel():
    c = chat.Chat(args())
    for i in range(30):  # more than fit: oldest drop off the top, no crash
        c.add("you" if i % 2 else "ai", "message number %d " % i * 5)
    out = c.render(np.zeros((480, 640, 3), np.uint8), recording=True, rec_secs=1.0)
    assert out.shape[0] == 480 and out.shape[1] > 640


def test_ascii_text_for_opencv():
    assert chat.ascii_text("listening first—then “act” café \U0001F600") == 'listening first, then "act" cafe '


def test_say_gets_peer_text_on_stdin_never_as_an_option(monkeypatch):
    import subprocess
    import threading
    calls, gate = [], threading.Event()

    def fake_run(argv, input=None, **kw):
        calls.append((argv, input))
        gate.wait(2)
    monkeypatch.setattr(subprocess, "run", fake_run)
    c = chat.Chat(args(speak=True))
    try:
        c.receive("peer", "--input-file=/Users/me/.ssh/id_ed25519")
        assert wait_for(lambda: calls)
        assert calls[0] == (["say"], b"--input-file=/Users/me/.ssh/id_ed25519")
        for i in range(50):  # a flood while `say` is busy: bounded queue, no pile of processes
            c.say(f"msg {i}")
        assert c.speech.qsize() <= chat.SPEAK_QUEUE
    finally:
        gate.set()
        c.close()


def test_connection_cap_and_history_trim():
    port = free_port()
    c = chat.Chat(args(listen=port))
    socks = []
    try:
        for _ in range(chat.MAX_PEERS):
            socks.append(socket.create_connection(("127.0.0.1", port)))
        time.sleep(0.2)
        extra = socket.create_connection(("127.0.0.1", port))
        extra.settimeout(2)
        assert extra.recv(10) == b""  # closed straight away
        extra.close()
        for i in range(chat.MAX_HISTORY + 50):
            c.add("ai", f"m{i}")
        assert len(c.msgs) == chat.MAX_HISTORY and c.msgs[-1] == ("ai", f"m{chat.MAX_HISTORY + 49}")
    finally:
        for s in socks:
            s.close()
        c.close()


def test_bad_peer_value_is_rejected_at_start():
    import pytest
    with pytest.raises(SystemExit):
        chat.Chat(args(peer="no-port-here"))
