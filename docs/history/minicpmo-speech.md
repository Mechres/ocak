# Speech output of MiniCPM-o 5.5

State of 2026-12-31: the whole way from text tokens with hidden states to 24 kHz audio works on
the CPU and matches the reference in numbers, and `ocakd` speaks chat replies with it (`modalities`, see [SERVER.md](../SERVER.md)). On a laptop (Ryzen 5
5500U) `SpeechOutput::load_fast` makes **1.5 s of speech per second of computing**, with the first audio after 0.75 s. It uses
8-bit matrices, which are less exact. `SpeechOutput::load`, with the matrices of the files, makes 0.85 s.

## What works

| File in `crates/ocak-engine/src/audio/minicpmo/` | |
| :--- | :--- |
| `tts.rs` | text tokens + hidden states -> speech codes (20 Llama layers on `CpuExec`, drawing of the codes) |
| `encoder.rs`, `flow.rs` | codes -> mel frames (conformer layers, then flow matching in 5 steps with guidance) |
| `vocoder.rs` | mel frames -> audio (causal HiFT) |
| `token2wav.rs` | the last three as a stream: codes in, audio out |
| `speech.rs` | the interface: `SpeechOutput::load(dir)`, `start(sampling)`, then `text(tokens, hidden, last)` and `next_audio()` |
| `flow8.rs`, `int8.rs` | the layers of the flow matching with 8-bit matrices, and their products (`load_fast`) |
| `ops.rs` | convolutions with a memory, attention over remembered keys and values |

- Files: `token2wav-gguf/` and `tts/MiniCPM-o-5_5-tts-F16.gguf` of `openbmb/MiniCPM-o-5_5-gguf`. The separate projector file
  is not needed: the TTS file contains the same matrices.
- The voice is the ready-made one of `prompt_cache.gguf`.
- Audio comes in pieces of about a second. Nothing is computed twice: every stage keeps what the next piece needs.
- Several speeches can share the models. The same seed gives the same speech.
- Missing, renamed, wrongly sized, cut-off and non-GGUF files, impossible settings, and input that does not fit give errors.

## Compared with the reference

Reference: OpenBMB's PyTorch code (`modeling_minicpmo.py`, `utils.py`, package `minicpmo-utils` 2.0.7), 32-bit, with the same
noise. "Relative" is the size of the difference divided by the size of the signal. Codes for the second half come from
`ref_audio_zh.wav` (150 codes) and `ref_audio_en.wav` (125 codes) through the reference's speech tokenizer.

| Stage | Difference |
| :--- | :--- |
| What the TTS model reads (embedding + projected hidden state) | 2.5e-8 relative |
| TTS hidden states / scores, 78 steps in 3 pieces of text | 3.9e-4 / 2.7e-4 relative; the same best code in 78 of 78 steps |
| the same with a 32-bit KV cache (`OCAK_CPU_KV_F32=1`) | 1.8e-6 / 1.2e-6 relative |
| Probabilities that codes are drawn from | at most 7.0e-4 (2.7e-6 with a 32-bit cache) |
| Encoder | 4 to 7e-7 relative |
| Mel frames, with the reference's encoder output | 3 to 5e-7 relative |
| Pitch, with the reference's mel frames | at most 0.002 Hz |
| Audio, with the reference's mel frames and pitch | 8e-6 and 1e-5 relative (102 and 100 dB) |
| Audio, codes to samples | 1e-3 and 5e-3 relative (58 and 46 dB) |

The last line is larger because the reference computes the pitch in 64 bits: the tiny difference in Hz adds up in the phase
of the source signal. It cannot be heard.

The numbers of the TTS model come from random hidden states. With those the model often stops before the last sentence, and
the reference's own codes do that too. With hidden states of zeros, Whisper base.en wrote down the whole text ("Hello, this
is a short test of the speech output. The weather is nice today.") for 5 of 5 seeds. MiniCPM-o 5.5 itself,
with its audio input, writes down a longer text without a mistake too. Nobody has listened to the audio yet.

To repeat it: `scripts/minicpmo_token2wav_reference.py` and `scripts/minicpmo_tts_reference.py` write the fixtures, then

```bash
OCAK_TEST_MINICPMO_SPEECH=<folder with tts/ and token2wav-gguf/> OCAK_TEST_MINICPMO_T2W=<fixture> \
  OCAK_TEST_MINICPMO_TTS=<fixture> OCAK_TEST_MINICPMO_WAV=out.wav \
  cargo test --release -p ocak-engine --lib -- --include-ignored --nocapture --test-threads 1 minicpmo
```

## 8-bit matrices

`SpeechOutput::load_fast(dir)` changes two things. Without it nothing is in 8 bits, and the audio is bit for bit that of before.

- **Flow matching**: made from `flow_matching.gguf` while loading, so no other file is needed.
- **TTS model**: `tts/*-tts-Q8_0.gguf`, when it is there; otherwise the F16 file is used. llama.cpp's quantizer makes it as it is, in
  2 s (838 -> 445 MB; tested with commit 15dd768):
  `llama-quantize MiniCPM-o-5_5-tts-F16.gguf MiniCPM-o-5_5-tts-Q8_0.gguf Q8_0`

| Against the reference | F16 | 8 bits |
| :--- | ---: | ---: |
| What the TTS model reads | 2.5e-8 | 5.4e-3 |
| TTS hidden states / scores, worst of 78 steps | 3.9e-4 / 2.7e-4 | 6.7e-2 / 6.0e-2 |
| The same best code | 78 of 78 | 73 of 78 |
| Probabilities of the codes: largest difference | 7.0e-4 | 6.2e-2 |
| Share of the codes that would be drawn differently, on average | 0.02% | 4.0% |
| Mel frames, worst piece (zh / en) | 5e-7 / 4e-7 | 4.7e-3 / 4.5e-3 |
| Spectrogram of the audio (zh / en), average distance | 0.007 / 0.013 dB | 1.16 / 1.16 dB |
| The same for other random noise in the flow, which is just as good | 3.1 / 3.7 dB | |

So the errors are clearly larger than those of the F16 path, which is why the fast way has to be asked for. The samples themselves
cannot be compared any more (SNR below 0 dB): a pitch that is off by a tiny part shifts the wave against the reference's.

Words: three texts of 40 to 46 words, 5 seeds each, hidden states of zeros, written down by Whisper base.en. Wrong words: F16 9 of
655, 8 bits 6 of 655; the same kind of slips ("lift"/"list", "a"/"the"). Nobody has compared the two by ear yet.

To repeat it, with `minicpmo_speech_check.py` from `scripts/`:

```bash
python minicpmo_speech_check.py tokens tokenizer.json texts.txt
OCAK_TEST_MINICPMO_INT8=1 OCAK_TEST_MINICPMO_TTS_FILE=<Q8_0 file> OCAK_TEST_MINICPMO_TEXTS=texts.txt OCAK_TEST_MINICPMO_OUT=<folder> \
  OCAK_TEST_MINICPMO_SPEECH=<folder> cargo test --release -p ocak-engine --lib -- --ignored --nocapture reads_longer_texts
python minicpmo_speech_check.py words <folder>
```

`OCAK_TEST_MINICPMO_INT8=1` and `OCAK_TEST_MINICPMO_TTS_FILE` also switch the tests above to 8 bits.

## Speed

Seconds of audio per second of computing, Ryzen 5 5500U (6 cores, 12 threads, 15 W, mains power), warm, 3 runs each of 3 to 6 s
of audio. The laptop's clock moves the results by about 15%; the first column was measured on the same day.

| | before | F16 now | 8 bits |
| :--- | ---: | ---: | ---: |
| Codes to audio | 0.96, 1.18, 1.31 | 1.37 to 1.42 | 2.21, 2.23, 2.37 |
| TTS model | 1.30, 1.44, 1.45 | 2.3 | 4.35, 4.55, 4.69 |
| Text to audio | 0.62, 0.70, 0.72 | 0.86 | 1.51, 1.51, 1.53 |
| Text to audio, 160 s of speech in a row | | 0.78 | 1.48 |
| First audio after the text | 1.5 to 1.7 s | 1.25 s | 0.73 to 0.76 s |
| Loading, files in the disk cache | 0.8 s | 0.8 to 0.9 s | 0.7 s |
| Peak memory, two speeches at once, with mapped files | | 2.1 GB | 1.8 GB |

The 160 s were measured before the last 2 to 3% of the F16 path. A desktop Ryzen 5 5600 made 1.3 with the first audio after 1.0 s
before these changes; it was not measured again.

What helped:

- **Text read in one batch** instead of token by token, and **one thread per core** for the TTS model, which mostly waits for the memory:
  36 -> 58 codes/s with F16, the same bits. With Q8_0 109 to 117.
- **Own 8-bit products** (`int8.rs`): weights in the order in which the kernel needs them, no sums across registers, four weights
  added up in 16 bits. The layers (`flow8.rs`) keep the values of a step together and wait for all threads 6 times instead of
  about 25 times: codes to audio 1.3 -> 2.2.
- **The vocoder's residual blocks side by side**: 2 to 3%, the same bits.

What did not help:

- **Ocak's Q8_0 kernel for the flow matching**: with 100 steps at once it multiplies as fast as the float kernel (best of 200 runs 148
  to 187 against 140 to 177 GMAC/s). This CPU has one unit for 8-bit products and two for floats; Q8_0 wins for single vectors, where the
  memory is the limit.
- Eight instead of four weights in a 16-bit sum: the same speed, and the largest error four times as large.
- Tasks of 3, 6 or 9 steps instead of 5: within 3%. 6 threads for codes to audio: 10 to 15% slower.
- `OCAK_CPU_SPIN=1` with 12 threads: the TTS model gets 20% slower. With 6 threads it is 14% faster, but it is a setting of the whole
  program, and slow when other programs are busy.
- Earlier: glibc's `mmap` and `trim` thresholds.

What takes the time now: 8-bit products about 39% of codes to audio, float convolutions (vocoder and encoder) 15%, attention of the
flow 15%. The 8-bit kernel would also fit the encoder's layers, about 35 ms per second of audio.

A normal model on the CPU, whose code got one new function (`CpuExec::forward_embds`) and no other change: Qwen3 1.7B Q4_K_M, three
pairs, decode 18.9, 19.4, 19.7 before and 20.1, 19.9, 20.0 tokens/s after; prefill 109 to 111 and 106 to 111 (without the very first,
cold run).

## Choices to know about

- 5 flow steps, because `prompt_cache.gguf` holds the state of 5. `config.json` names 10 (`s3_stream_n_timesteps`).
- The noise of the flow and of the source signal is random in the reference and not part of the files. Ours is fixed, so the
  same codes always give the same audio.
- Three codes of silence come before the first word (0.12 s), as in OpenBMB's apps. The eight silent mel frames that the
  PyTorch vocoder puts in front are left out.
- A piece of text gets at most 30 codes per token (75 to 500), as in the reference. When that limit ends a piece, its last code
  is still read; the reference skips it and leaves a gap in the positions.
- When the 4096 positions are full (about 2.5 minutes), the TTS model goes on without what was said before. The reference has no
  rule for this. A test covers the change of context, not how it sounds.

## With the main model

MiniCPM-o 5.5 (mix_q3gud_im) on an RX 6700 XT, voice on a Ryzen 5 5600 with the F16 files. The model's own audio input wrote
down replies of 11 to 61 s in English and Chinese without a wrong word, and 514 of 523 words of a reply of 193 s the same (some
of the others are only spelled differently, one short passage was garbled). First sound 0.9 to 1.0 s after the request.

The attention of the TTS model ran on one thread, because `CpuExec` saw itself inside a thread pool: a second of speech took 0.33 s
for its codes at first and 0.90 s after a minute. With `ocak_cpu::pool::install` it is 0.30 and 0.42 s, with the same bits: a reply of
61 s went from 1.05 to 1.42 times real time, one of 193 s makes 1.33.

## Live conversation

`engine/live.rs` holds the protocol of the model (one unit per second, as in OpenBMB's `cap_duplex.py`), `ocak-server/src/routes/realtime.rs`
the WebSocket. A step runs between the tokens of other replies (`BatchCoordinator::submit_step`), on the conversation's own pages and
recurrent state.

- The published GGUF files name the tokens of the slots `[PAD248146]` and so on; they are found by their place after `<|turn_eos|>`.
- The model speaks when it finds that at least 30 % likely, as in the reference. Sampling as there: temperature 0.7, top-k 100, top-p 0.8,
  and the end of a second's words is drawn before all that.
- The encoder gets the last 8 s of sound for each new second. With 28 s the answers were the same and a step took a quarter longer.
- A picture comes before the sound in a slot of its own, without slices, with the positions of a picture in a chat (`Canvas`). It takes about
  70 tokens. When the context is full, pictures older than 8 s go first.
- 26 speech codes per second, one more than a second needs, so that the sound does not run out.

Measured with questions as recordings, sent in real time (RX 6700 XT, Ryzen 5 5600): steps 0.2 s on average and 0.29 s at most, also after 15 minutes;
gaps between pieces of sound up to 0.36 s, most of them near the start of an answer. It waited for the end of each question, and an
interruption ("Stop, stop! What is two plus three?") ended a story. With one or two chats next to it a step took 0.32 s at most, and
the chats wrote the same text as alone. Forgetting the oldest part of a full context (16384 tokens) took 2.5 s.

With a picture per second a step took 0.66 s (0.17 s for the picture). The model described each new scene, and after "Please tell me when the
picture changes" it was silent until the picture changed. After 5 minutes and a full context it still did.

**With tools** (`Live` with `Hands`, after `cap_fc_duplex.py` and `fc_protocol.py`) every unit has a second, silent slot for thoughts and calls,
at most 45 tokens while the model listens and 25 while it speaks. The server asks for 8 at a time (`live_silent`), so that chats go on in
between, and gives the spoken words to the voice before. After 0.9 s it stops early, but only if the next second is waiting already. In these conversations
the likeliest token is taken everywhere, as in the reference. `routes/realtime/tell.rs` writes the messages of all three dialects, `openai.rs` reads
OpenAI's.

The example of the model's repository (30 s of video, "tell me how many spectators are there whenever the camera view flips to show the
audience") went as expected: a `count` call right after each of the two flips (9 s and 21 s), none of the other tools, and the number spoken each time.
A step took 0.74 s on average with the camera, 0.25 to 0.3 s without. With the system prompt "You are a friendly assistant in a hotel."
alone the model answered users who were not there and repeated its calls without end, so its own prompt goes before such a text.

## What is missing

1. **A faster normal voice** for slower CPUs: by ear, both forms are easy to understand, but the normal one sounds clearly better, so it is
   the default and 8 bits a choice (`"voice": "fast"`).
2. **Other voices**: needs the speaker model, the speech tokenizer and the state after a recording.
3. **More than one reply at a time**: a spoken reply's text runs alone (`needs_solo`), as slots do not give hidden states.
4. **Live conversation**: the reference voice in the system prompt (`audio` segments are left out), a transcript of the user.
