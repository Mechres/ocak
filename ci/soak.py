#!/usr/bin/env python3
"""Server soak test: sustained mixed load against a running ocakd, watching for errors, wrong answers, hangs, leaks.

    ci/soak.sh [hours]          starts ocakd on port 18110 and runs this (see ci/soak.sh)
    ci/soak.py --url http://127.0.0.1:8090 --hours 8 --pid <ocakd pid>

What it does (standard library only):
  * N worker threads pick scenarios at random for the whole run: short and long chats (streaming and not), images,
    audio, documents (text PDF, scanned PDF), speech-to-text, attachments, estimates, admin endpoints, and clients that
    hang up mid-stream. The scenarios use several models, so the server swaps models all the time.
  * Answers are checked for a keyword that any correct answer contains (exact text can differ between batch sizes).
  * Every `--sample` seconds: server RSS, open file descriptors, threads, VRAM / GTT used, GPU temperature; a 2 s thread integrates GPU board power into energy.
  * Every `--probe` seconds: a fixed decode-speed probe (tokens per second must not drift down over hours).
  * At the end (or Ctrl-C): counts, latency percentiles, and the memory / fd / speed trends. Exit status 1 if there
    were failures, a server restart or a leak-looking trend.
"""
import argparse, base64, json, os, random, struct, sys, threading, time, urllib.request, urllib.error, zlib, statistics, collections

HOME = os.path.expanduser("~")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "crates/ocak-server/tests/fixtures/pdf")
JFK = os.path.join(HOME, "whisper.cpp/samples/jfk.wav")

TEXT_A = "gemma-3-1b-it-Q4_K_M"
TEXT_B = "Qwen3.5-4B-Q4_K_M"
MULTI = "gemma-4-E4B-it-Q4_K_M"
ASR = "Qwen3-ASR-1.7B"


def png(w, h, fn):
    """A tiny RGB PNG whose pixels are fn(x, y) -> (r, g, b)."""
    raw = b"".join(b"\x00" + b"".join(bytes(fn(x, y)) for x in range(w)) for y in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def red_disc():
    return png(224, 192, lambda x, y: (220, 30, 30) if (x - 100) ** 2 + (y - 90) ** 2 < 3600 else (240, 240, 240))


def blue_square():
    return png(224, 192, lambda x, y: (20, 60, 200) if 60 <= x < 160 and 40 <= y < 140 else (240, 240, 240))


def data_url(mime, b):
    return f"data:{mime};base64," + base64.b64encode(b).decode()


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.ok = collections.Counter()
        self.fail = collections.Counter()
        self.lat = collections.defaultdict(list)
        self.failures = []  # (time, scenario, message)

    def record(self, name, ok, secs, msg=""):
        with self.lock:
            (self.ok if ok else self.fail)[name] += 1
            self.lat[name].append(secs)
            if not ok:
                self.failures.append((time.strftime("%H:%M:%S"), name, msg[:300]))


class Client:
    def __init__(self, url, timeout):
        self.url, self.timeout = url.rstrip("/"), timeout

    def req(self, method, path, body=None, raw=None, headers=None, timeout=None):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        h = dict(headers or {})
        if body is not None:
            h.setdefault("Content-Type", "application/json")
        r = urllib.request.Request(self.url + path, data=data, method=method, headers=h)
        return urllib.request.urlopen(r, timeout=timeout or self.timeout)

    def json(self, method, path, body=None, **kw):
        with self.req(method, path, body, **kw) as resp:
            return json.loads(resp.read())

    def chat(self, model, content, max_tokens=48, stream=False, **extra):
        body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
                "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}, "stream": stream, **extra}
        if not stream:
            d = self.json("POST", "/v1/chat/completions", body)
            LAST.d = d
            return d["choices"][0]["message"]["content"] or "", d
        text, done = "", False
        with self.req("POST", "/v1/chat/completions", body) as resp:
            for line in resp:
                line = line.decode().strip()
                if not line.startswith("data:"):
                    continue
                p = line[5:].strip()
                if p == "[DONE]":
                    done = True
                    break
                j = json.loads(p)
                if j.get("error"):
                    raise RuntimeError(j["error"])
                for c in j.get("choices", []):
                    text += (c.get("delta") or {}).get("content") or ""
        if not done:
            raise RuntimeError("stream ended without [DONE]")
        return text, {}


class Check(Exception):
    pass


LAST = threading.local()  # the last non-streaming chat response of this thread, for failure messages


def need(text, *words):
    t = text.lower()
    if not any(w in t for w in words):
        d = getattr(LAST, "d", None) or {}
        ch = (d.get("choices") or [{}])[0]
        info = f" [finish={ch.get('finish_reason')} usage={d.get('usage')} reasoning={str(ch.get('message', {}).get('reasoning_content'))[:60]!r} timings={ {k: v for k, v in (d.get('timings') or {}).items() if k in ('prompt_n', 'cache_n', 'predicted_n')} }]"
        raise Check(f"expected one of {words} in {text[:120]!r}{info}")


def build_scenarios(c):
    facts = "".join(f"Item {i} costs {i * 7 % 50 + 3} coins. " for i in range(1, 121))
    jfk = open(JFK, "rb").read() if os.path.exists(JFK) else None
    pdf_note = open(os.path.join(FIX, "short-note.pdf"), "rb").read()
    pdf_scan = open(os.path.join(FIX, "scan-jpeg.pdf"), "rb").read()
    imgs = [(red_disc(), "red"), (blue_square(), "blue")]

    def chat_a():
        t, _ = c.chat(TEXT_A, "What is the capital of France? Answer in one word.", 16)
        need(t, "paris")

    def chat_b():
        t, _ = c.chat(TEXT_B, "What is 17 + 25? Answer with the number only.", 24)
        need(t, "42")

    def stream_a():
        t, _ = c.chat(TEXT_A, "Name the largest planet of the solar system in one word.", 24, stream=True)
        need(t, "jupiter")

    def long_prompt():
        t, _ = c.chat(MULTI, facts + "\nQuestion: how much does item 17 cost? Answer with the number only.", 16)
        need(t, "22")

    def image():
        b, word = random.choice(imgs)
        t, _ = c.chat(MULTI, [{"type": "image_url", "image_url": {"url": data_url("image/png", b)}},
                              {"type": "text", "text": "What colour is the shape in this picture? One word."}], 16)
        need(t, word)

    def doc_text():
        t, _ = c.chat(MULTI, [{"type": "file", "file": {"filename": "note.pdf", "file_data": data_url("application/pdf", pdf_note)}},
                              {"type": "text", "text": "How many euros must be paid? Answer with the number only."}], 16)
        need(t, "40")

    def doc_scan():
        t, _ = c.chat(MULTI, [{"type": "file", "file": {"filename": "scan.pdf", "file_data": data_url("application/pdf", pdf_scan)}},
                              {"type": "text", "text": "What is the invoice number on page 2? Answer with the number only."}], 24)
        need(t, "472")

    def audio_chat():
        if jfk is None:
            raise Check("no jfk.wav on this machine")
        t, _ = c.chat(MULTI, [{"type": "input_audio", "input_audio": {"data": base64.b64encode(jfk).decode(), "format": "wav"}},
                              {"type": "text", "text": "Transcribe this audio."}], 64)
        need(t, "country")

    def asr():
        if jfk is None:
            raise Check("no jfk.wav on this machine")
        boundary = "----soak" + str(random.randrange(10**9))
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{ASR}\r\n"
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"jfk.wav\"\r\nContent-Type: audio/wav\r\n\r\n").encode() \
               + jfk + f"\r\n--{boundary}--\r\n".encode()
        with c.req("POST", "/v1/audio/transcriptions", raw=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}) as r:
            need(json.loads(r.read()).get("text", ""), "country")

    def cancel():
        # Hang up after the first chunks of a long stream: the server must free the slot.
        body = {"model": TEXT_A, "messages": [{"role": "user", "content": "Write a long story about a dragon."}],
                "max_tokens": 600, "temperature": 0.7, "stream": True}
        with c.req("POST", "/v1/chat/completions", body) as resp:
            n = 0
            for line in resp:
                if line.startswith(b"data:"):
                    n += 1
                if n >= 3:
                    break

    def attachments():
        blob = os.urandom(random.randrange(1000, 200000)).hex().encode()
        d = c.json("PUT", "/v1/ocak/attachments", raw=blob, headers={"Content-Type": "text/plain"})
        with c.req("GET", "/v1/ocak/attachments/" + d["id"]) as r:
            if r.read() != blob:
                raise Check("attachment came back different")
        c.json("DELETE", "/v1/ocak/attachments/" + d["id"])

    def estimate():
        d = c.json("POST", "/v1/ocak/documents/estimate",
                   {"model": MULTI, "filename": "n.pdf", "file_data": data_url("application/pdf", pdf_note)})
        if not d.get("tokens"):
            raise Check(f"estimate without tokens: {d}")

    def admin():
        c.json("GET", "/v1/models")
        c.json("GET", "/v1/ocak/status")
        c.json("GET", "/v1/ocak/hf/downloads")
        with c.req("GET", "/metrics") as r:
            r.read()

    # (name, function, weight)
    return [("chat-gemma3-1b", chat_a, 14), ("chat-qwen35-4b", chat_b, 8), ("stream-gemma3-1b", stream_a, 10),
            ("long-prompt-gemma4", long_prompt, 5), ("image-gemma4", image, 9), ("doc-text-gemma4", doc_text, 5),
            ("doc-scan-gemma4", doc_scan, 4), ("audio-chat-gemma4", audio_chat, 4), ("asr-qwen3", asr, 3),
            ("cancel-stream", cancel, 8), ("attachments", attachments, 8), ("estimate", estimate, 4), ("admin", admin, 10)]


def proc_info(pid):
    out = {}
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    out["rss_mb"] = int(line.split()[1]) / 1024
                elif line.startswith("Threads:"):
                    out["threads"] = int(line.split()[1])
        out["fds"] = len(os.listdir(f"/proc/{pid}/fd"))
    except OSError:
        return None
    return out


def gpu_info():
    out = {}
    for card in sorted(os.listdir("/sys/class/drm")):
        d = f"/sys/class/drm/{card}/device"
        if not os.path.exists(d + "/mem_info_vram_used"):
            continue
        try:
            out["vram_mb"] = int(open(d + "/mem_info_vram_used").read()) / 1048576
            out["gtt_mb"] = int(open(d + "/mem_info_gtt_used").read()) / 1048576
            for h in os.listdir(d + "/hwmon"):
                p = f"{d}/hwmon/{h}/temp1_input"
                if os.path.exists(p):
                    out["temp_c"] = int(open(p).read()) / 1000
        except (OSError, ValueError):
            pass
        break
    return out


def gpu_power_path():
    """hwmon power1_average (microwatts) of the first GPU with memory counters, or None."""
    for card in sorted(os.listdir("/sys/class/drm")):
        d = f"/sys/class/drm/{card}/device"
        if not os.path.exists(d + "/mem_info_vram_used") or not os.path.isdir(d + "/hwmon"):
            continue
        for h in sorted(os.listdir(d + "/hwmon")):
            p = f"{d}/hwmon/{h}/power1_average"
            if os.path.exists(p):
                return p
    return None


class PowerMeter:
    """Integrates GPU board power (every `period` s) into energy. Covers the GPU only, not CPU / RAM / fans."""

    def __init__(self, path, period=2.0):
        self.path, self.period = path, period
        self.joules = 0.0
        self.seconds = 0.0
        self.peak = 0.0
        self.last = 0.0
        self._win = []  # (time, watts) of the last minute, for the status line
        self.lock = threading.Lock()

    def run(self, stop):
        prev = time.time()
        while not stop.wait(self.period):
            now = time.time()
            try:
                w = int(open(self.path).read()) / 1e6
            except (OSError, ValueError):
                continue
            with self.lock:
                self.joules += w * (now - prev)
                self.seconds += now - prev
                self.peak = max(self.peak, w)
                self.last = w
                self._win = [(t, v) for t, v in self._win if now - t < 60] + [(now, w)]
            prev = now

    def recent_avg(self):
        with self.lock:
            return statistics.fmean(v for _, v in self._win) if self._win else 0.0

    def summary(self):
        with self.lock:
            if self.seconds <= 0:
                return None
            return {"avg_w": self.joules / self.seconds, "peak_w": self.peak, "kwh": self.joules / 3.6e6,
                    "seconds": self.seconds}


def slope_per_hour(points):
    """Least-squares slope of (seconds, value) points, per hour."""
    if len(points) < 4:
        return 0.0
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return 0.0 if den == 0 else 3600 * sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--pid", type=int, help="ocakd pid, for memory / fd / thread sampling")
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=420.0, help="per request, seconds (model swaps queue behind each other)")
    ap.add_argument("--sample", type=float, default=30.0)
    ap.add_argument("--probe", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--only", help="comma-separated scenario names to run (default: all)")
    ap.add_argument("--json", help="write the summary here")
    a = ap.parse_args()
    random.seed(a.seed)
    c = Client(a.url, a.timeout)
    st = Stats()
    scen = build_scenarios(c)
    if a.only:
        keep = set(a.only.split(","))
        unknown = keep - {s[0] for s in scen}
        if unknown:
            sys.exit(f"unknown scenarios: {sorted(unknown)}; known: {[s[0] for s in scen]}")
        scen = [s for s in scen if s[0] in keep]
    names, fns, weights = [s[0] for s in scen], {s[0]: s[1] for s in scen}, [s[2] for s in scen]
    t0 = time.time()
    deadline = t0 + a.hours * 3600
    stop = threading.Event()
    log_lock = threading.Lock()

    def log(msg):
        with log_lock:
            print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - t0) / 60:6.1f}m] {msg}", flush=True)

    def worker(i):
        rng = random.Random(a.seed * 100 + i)
        while not stop.is_set() and time.time() < deadline:
            name = rng.choices(names, weights)[0]
            s = time.time()
            try:
                fns[name]()
                st.record(name, True, time.time() - s)
            except Check as e:
                st.record(name, False, time.time() - s, f"WRONG: {e}")
                log(f"FAIL {name}: WRONG: {e}")
            except Exception as e:  # HTTP errors, timeouts, resets, bad JSON
                detail = ""
                if isinstance(e, urllib.error.HTTPError):
                    try:
                        detail = e.read().decode()[:200]
                    except Exception:
                        pass
                st.record(name, False, time.time() - s, f"{type(e).__name__}: {e} {detail}")
                log(f"FAIL {name}: {type(e).__name__}: {e} {detail}")
                time.sleep(2)
            time.sleep(rng.uniform(0.0, 1.5))

    series = {"rss_mb": [], "fds": [], "threads": [], "vram_mb": [], "gtt_mb": [], "temp_c": [], "probe_tps": []}
    server_gone = []

    power = None
    pw_path = gpu_power_path()
    if pw_path:
        power = PowerMeter(pw_path)
        threading.Thread(target=power.run, args=(stop,), daemon=True).start()

    def sampler():
        next_probe = time.time() + 20
        while not stop.is_set() and time.time() < deadline:
            now = time.time() - t0
            line = []
            if a.pid:
                p = proc_info(a.pid)
                if p is None:
                    server_gone.append(now)
                    log("SERVER PROCESS IS GONE")
                    stop.set()
                    return
                for k in ("rss_mb", "fds", "threads"):
                    series[k].append((now, p[k]))
                line.append(f"rss {p['rss_mb']:.0f} MB, {p['fds']} fds, {p['threads']} threads")
            g = gpu_info()
            for k in ("vram_mb", "gtt_mb", "temp_c"):
                if k in g:
                    series[k].append((now, g[k]))
            if g:
                line.append(f"vram {g.get('vram_mb', 0):.0f} MB, gtt {g.get('gtt_mb', 0):.0f} MB, {g.get('temp_c', 0):.0f} C")
            if power:
                line.append(f"gpu {power.recent_avg():.0f} W (1 min avg)")
            with st.lock:
                n_ok, n_fail = sum(st.ok.values()), sum(st.fail.values())
            log(f"ok {n_ok} fail {n_fail} | " + " | ".join(line))
            if time.time() >= next_probe:
                next_probe = time.time() + a.probe
                try:
                    _, d = c.chat(TEXT_A, "Count from one to forty in words, separated by commas.", 120)
                    tps = (d.get("timings") or {}).get("predicted_per_second")
                    if tps:
                        series["probe_tps"].append((now, tps))
                        log(f"probe: {tps:.1f} tok/s decode ({TEXT_A})")
                except Exception as e:
                    log(f"probe failed: {type(e).__name__}: {e}")
            stop.wait(a.sample)

    log(f"soak: {a.hours} h, {a.workers} workers, server {a.url}, pid {a.pid}")
    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(a.workers)]
    sthread = threading.Thread(target=sampler, daemon=True)
    for t in threads + [sthread]:
        t.start()
    try:
        while time.time() < deadline and not stop.is_set():
            time.sleep(1)
    except KeyboardInterrupt:
        log("interrupted")
    stop.set()
    for t in threads:
        t.join(timeout=a.timeout + 10)
    sthread.join(timeout=5)

    # ---- summary
    log("=" * 70)
    total_ok, total_fail = sum(st.ok.values()), sum(st.fail.values())
    problems = []
    log(f"{'scenario':22} {'ok':>6} {'fail':>5} {'p50 s':>7} {'p95 s':>7} {'max s':>7}")
    for n in names:
        l = sorted(st.lat[n])
        if not l:
            continue
        log(f"{n:22} {st.ok[n]:6d} {st.fail[n]:5d} {l[len(l) // 2]:7.2f} {l[int(len(l) * 0.95)]:7.2f} {l[-1]:7.2f}")
    log(f"total: {total_ok} ok, {total_fail} failed")
    if total_fail:
        problems.append(f"{total_fail} failed requests")
        for f in st.failures[:25]:
            log(f"  fail {f[0]} {f[1]}: {f[2]}")
    if server_gone:
        problems.append("the server process died")
    trends = {}
    for k, label, limit in (("rss_mb", "RSS MB/h", 300.0), ("fds", "fds/h", 20.0), ("threads", "threads/h", 10.0)):
        pts = series[k][len(series[k]) // 5:]  # skip the warm-up fifth
        if len(pts) >= 4:
            sl = slope_per_hour(pts)
            trends[k] = {"start": series[k][0][1], "end": series[k][-1][1], "per_hour": sl}
            log(f"{label:10} start {series[k][0][1]:.0f} end {series[k][-1][1]:.0f} trend {sl:+.1f}/h (limit {limit:.0f})")
            if sl > limit and (a.hours >= 1.0):
                problems.append(f"{label} grows {sl:+.1f}/h")
    if len(series["probe_tps"]) >= 4:
        v = [p[1] for p in series["probe_tps"]]
        first, last = statistics.fmean(v[: len(v) // 3 or 1]), statistics.fmean(v[-(len(v) // 3 or 1):])
        trends["probe_tps"] = {"first_third": first, "last_third": last}
        log(f"decode probe: first third {first:.1f} tok/s, last third {last:.1f} tok/s")
        if last < 0.85 * first:
            problems.append(f"decode speed fell {100 * (1 - last / first):.0f}%")
    energy = power.summary() if power else None
    if energy:
        log(f"GPU power: avg {energy['avg_w']:.0f} W, peak {energy['peak_w']:.0f} W, {energy['kwh']:.3f} kWh over "
            f"{energy['seconds'] / 60:.0f} min (GPU board only; CPU, RAM and fans are extra)")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"ok": total_ok, "failed": total_fail, "problems": problems, "trends": trends, "gpu_power": energy,
                       "failures": st.failures[:100]}, f, indent=1)
    log("RESULT: " + ("FAIL: " + "; ".join(problems) if problems else "PASS"))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
