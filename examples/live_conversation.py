#!/usr/bin/env python3
"""Talk with MiniCPM-o 5.5 through ocakd: it listens and speaks at the same time.

    pip install websockets sounddevice numpy
    python examples/live_conversation.py                      # microphone and speakers; use headphones
    python examples/live_conversation.py --file question.wav  # a 16-bit WAV file; the answer goes to answer.wav

Without headphones the model hears itself and answers that. The messages are described in docs/SERVER.md.
"""
import argparse
import base64
import json
import queue
import threading
import time
import wave

import numpy as np
from websockets.sync.client import connect

HEARS, SPEAKS = 16000, 24000  # samples per second


def microphone():
    import sounddevice as sd

    pieces = queue.Queue()
    with sd.InputStream(HEARS, HEARS, channels=1, dtype="float32", callback=lambda x, *_: pieces.put(x[:, 0].copy())):
        while True:
            yield pieces.get()


def file(path):
    """The file, second by second as a microphone would give it, and ten seconds of silence for the answer."""
    with wave.open(path) as w:
        assert w.getsampwidth() == 2, "only 16-bit WAV files"
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels()).mean(1) / 32768
        x = np.interp(np.arange(0, len(x), w.getframerate() / HEARS), np.arange(len(x)), x)
    x = np.pad(x, (0, 10 * HEARS))
    start = time.monotonic()
    for i in range(len(x) // HEARS):
        time.sleep(max(0, start + i + 1 - time.monotonic()))
        yield x[i * HEARS : (i + 1) * HEARS]


def send(ws, seconds):
    for i, x in enumerate(seconds):
        sound = base64.b64encode(np.asarray(x, "<f4").tobytes()).decode()
        ws.send(json.dumps({"type": "input.append", "input": {"input_id": str(i), "audio": sound}}))
    ws.send(json.dumps({"type": "session.close"}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="ws://127.0.0.1:8090/v1/realtime")
    p.add_argument("--api-key")
    p.add_argument("--file", help="a WAV file instead of the microphone")
    p.add_argument("--fast", action="store_true", help="the faster voice, for slower CPUs")
    p.add_argument("--system", help="another system prompt than the server's")
    a = p.parse_args()

    headers = {"Authorization": f"Bearer {a.api_key}"} if a.api_key else {}
    spoken, speaker, fresh = [], None, True
    if not a.file:
        import sounddevice as sd

        speaker = sd.RawOutputStream(SPEAKS, channels=1, dtype="float32")
        speaker.start()
    # Playing takes as long as the sound: it must not keep the messages waiting.
    to_play = queue.Queue()
    threading.Thread(target=lambda: [speaker.write(b) for b in iter(to_play.get, None)], daemon=True).start()

    with connect(a.url, additional_headers=headers, max_size=None) as ws:
        ws.send(json.dumps({
            "type": "session.init",
            "payload": {**({"system_prompt": a.system} if a.system else {}), "voice": "fast" if a.fast else "normal"},
        }))
        for message in ws:
            m = json.loads(message)
            if m["type"] == "session.created":
                print("Go ahead and talk. Ctrl+C ends the conversation.")
                seconds = file(a.file) if a.file else microphone()
                threading.Thread(target=send, args=(ws, seconds), daemon=True).start()
            elif m["type"] == "error":
                print("Error:", m["error"]["message"])
            elif m["type"] == "session.closed":
                break
            elif m.get("kind") == "text":
                print(m["text"], end="", flush=True)
            elif m.get("kind") == "audio":
                sound = base64.b64decode(m["audio"])
                spoken.append(sound)
                if speaker:
                    # The next piece comes in a second: a short first one waits for it, or there would be a gap.
                    if fresh:
                        to_play.put(bytes(4 * int(SPEAKS * max(0, 1.2 - len(sound) / 4 / SPEAKS))))
                    to_play.put(sound)
                fresh = m["end_of_turn"]
                if fresh:
                    print()
    if a.file and spoken:
        with wave.open("answer.wav", "wb") as w:
            w.setparams((1, 2, SPEAKS, 0, "NONE", ""))
            w.writeframes((np.frombuffer(b"".join(spoken), "<f4").clip(-1, 1) * 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
