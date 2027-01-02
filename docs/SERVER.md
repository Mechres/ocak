# The Ocak server (`ocakd`)

`ocakd` loads GGUF models on demand from a models directory and serves them over HTTP with
OpenAI- and Anthropic-compatible APIs. One native model is resident at a time; requests for
another model unload the current one (or, if it is idle, the power governor already did).

Split models (`name-00001-of-0000N.gguf`, as `llama-gguf-split` and many Hugging Face repositories make them) are
loaded like any other: keep all parts in one folder; the catalog lists the model once, under `name`, and reads the
parts as one file. Opening a later part, or a model with a part missing, is refused naming the part.

```bash
./target/release/ocakd --models-dir ~/models --port 8090
```

All options and environment variables are listed in [CONFIGURATION.md](CONFIGURATION.md).

## Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/v1/models` | Models found in the models directory; `aliases` are the other names from the [preset file](CONFIGURATION.md#aliases); `ocak.max_ctx` is the context the resident model is actually served with (clamped to free VRAM at load), `null` for the others; `ocak.modalities` lists the inputs it takes (`text`, `image`, `audio`, `video`; `voice` for a chat model that can speak its replies, `speech` for a text-to-speech model, `embedding` and `rerank` for text encoders, `decisions` for decision models) |
| `GET` | `/v1/models/{id}` | One entry of that list, by id or alias |
| `GET` | `/models` | The same list, at the path of llama.cpp's router. `status.value` is `unloaded`, `loading` or `loaded` |
| `POST` | `/models/load` | `{"model": NAME}`: load a model, as in llama.cpp's router. Takes the exact id or an alias. Answers `{"success": true}` once the model is loaded (llama.cpp answers at once), 404 for an unknown model, 400 if it is already loaded |
| `POST` | `/models/unload` | `{"model": NAME}`: unload a model and release the GPU, after a reply that is still being written. 400 if it is unknown or not loaded |
| `POST` | `/v1/chat/completions` | OpenAI chat (streaming, tools, JSON mode, reasoning) |
| `POST` | `/v1/responses` | OpenAI Responses API (streaming, function tools, `text.format`, reasoning as summaries), see [below](#request-features) |
| `POST` | `/v1/completions` | OpenAI legacy completions (raw prompts, streaming, fill-in-the-middle), see [below](#request-features) |
| `POST` | `/infill` | Fill-in-the-middle as in llama.cpp, for its editor plugins (llama.vim, llama.vscode), see [below](#request-features) |
| `POST` | `/tokenize`, `/detokenize` | As in llama.cpp: `{"content"}` (with `add_special`, `parse_special`, `with_pieces`) to `{"tokens"}`, and back. `model` is the loaded one when missing; the model need not be loaded |
| `POST` | `/v1/embeddings` | L2-normalised embeddings, pooled as the model file says (Qwen3-Embedding: the last token; chat models: the mean over the text). `input` is a text, a list of the model's own token ids, or an array of up to 256 of them, each cut to the model's context. Token ids are read as they are, without added BOS, EOS or other marks; `dimensions` and `encoding_format` (`float`, `base64`) work as in the OpenAI API |
| `POST` | `/v1/rerank` | Scores documents for a query, best first (also at `/rerank` and `/v2/rerank`), as in the Jina and Cohere APIs: `query`, `documents` (up to 1000 texts, or objects with a `text`), `top_n`, `return_documents`; without `model` the first reranker is used. Scores go from 0 to 1; `raw_scores: true` gives the number a `bert` model makes itself. With `texts` in place of `documents` the reply is that of text-embeddings-inference (`[{index, score}]`, `return_text`) |
| `POST` | `/v1/systemone` | Typed answers of a [decision model](#decisions) about a text: a choice, a score or yes/no, with probabilities |
| `POST` | `/v1/audio/transcriptions` | Speech to text with Whisper, Parakeet, Cohere Transcribe or Qwen3-ASR (multipart `file` or a raw body of up to 64 MB and 2 hours; WAV, MP3, FLAC, Ogg Vorbis / Opus, M4A / AAC, ALAC, WebM). Fields: `model` (`whisper-1` picks an installed Whisper), `language` (two-letter code, Whisper and Cohere Transcribe; detected when missing) and `response_format`: `json`, `text`, `verbose_json`, `srt` or `vtt`. Gemma 4 takes audio in chat messages instead |
| `POST` | `/v1/audio/speech` | Text to speech with Kokoro, as in the OpenAI API: `input` (up to 100,000 characters), `voice` (`af_heart` when missing; `heart` and OpenAI's names work too), `speed` (0.25 to 4), `response_format` `wav` (default), `mp3` (96 kbit/s) or `pcm` (16-bit mono, 24 kHz). There is no Opus, AAC or FLAC encoder: requests for those get WAV, with `Content-Type: audio/wav`. `pcm` and `mp3` are sent while they are made (first sound after about 0.5 s), WAV with `"stream": true`. `model` can be `tts-1` |
| `GET` | `/v1/realtime` | WebSocket: a [live conversation](#live-conversation) with MiniCPM-o 5.5, which listens and speaks at the same time |
| `GET` | `/v1/audio/voices` | Voices of the text-to-speech model, the default first |
| `POST` | `/v1/messages` | Anthropic Messages API (streaming, tools, thinking) |
| `POST` | `/v1/messages/count_tokens` | Anthropic token counting |
| `GET` | `/v1/ocak/status` | Loaded model, context size, KV format and pages, GPU / host telemetry |
| `GET` | `/v1/ocak/events` | The same status as a server-sent event stream |
| `POST` | `/v1/ocak/models/{id}/load` | Load a model now |
| `POST` | `/v1/ocak/models/{id}/sleep` | Unload a model and release the GPU |
| `DELETE` | `/v1/ocak/models/{id}` | Delete the model's `.gguf` file from disk (every part of a split model; exact id only; unloads it first; a projector or MTP head is a separate file). Only files inside a models folder |
| `POST` | `/v1/ocak/documents/estimate` | `{"model", "filename", "file_data"}`: the tokens an attached document adds, counted with the model's tokenizer (`tokens` is the text; a scanned PDF's page images are `images`, and `image_tokens` bounds what they cost from above), and the context it has to fit in (loaded model: the served context; otherwise an upper bound) |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/health` | Liveness check |
| `GET` | `/ui`, `/` | Web dashboard |
| `POST` | `/v1/ocak/settings` | Change settings while the server runs: `sleep_idle_seconds` (at most a day) and `gpu` (as `--gpu`; a loaded model is unloaded). Answers with the current values and the list of GPUs |
| `GET` | `/v1/ocak/hf/search?q=&sort=` | Hugging Face GGUF repositories (`sort`: `downloads`, `likes`, `trendingScore`, `lastModified`) |
| `GET` | `/v1/ocak/hf/files?repo=owner/name` | A repository's GGUF files: size, quantization, kind (`model`, `mmproj`, `dflash`, `split`), already downloaded |
| `GET` | `/v1/ocak/starter` | Two or three tested models chosen for this PC (`best`, `middle`, `light`) with repository, files, size and fit report; what the web page and `ocak chat` offer when there is no model. Counts the memory the PC normally has free, not what a game holds right now (`vram_busy_bytes`). Needs no network |
| `GET` | `/v1/ocak/hf/fit?repo=owner/name` | How each model file would load here (VRAM/RAM split, KV cache, context; `&ctx=N`, default `--max-ctx`, else `ctx-size` from `[*]` in the preset file). Reads one file's header, not the weights; the other quantizations are estimated from it (`exact: false`). `drafter` is the repository's DFlash drafter when it can be used here |
| `POST` | `/v1/ocak/hf/download` | `{"repo", "files": [paths]}`: queue a download into the models folder |
| `GET` | `/v1/ocak/hf/downloads` | Download jobs with progress; `POST .../downloads/{id}/cancel`, `POST .../downloads/{id}/resume` (a failed, cancelled or interrupted job again, from its partial files), `POST .../downloads/clear`. The list is kept in `.ocak-downloads.json` in the models folder: after a restart, jobs that were going show as `interrupted` and wait for Resume |
| `PUT` | `/v1/ocak/attachments` | Store the request body; returns `{"id", "size"}` with the SHA-256 of the body as id. `GET` / `DELETE /v1/ocak/attachments/{id}` read and remove it. Used by the web UI to keep chat attachments |
| `PUT` | `/v1/ocak/chats/{id}` | Store a chat of the web UI (a JSON object of up to 4 MB whose `id` is the id in the URL, otherwise 400). `GET /v1/ocak/chats` lists the stored chats, `DELETE /v1/ocak/chats/{id}` removes one. The newest 200 are kept |

`--compat-port N` serves the same routes on a second port (handy for clients that expect a fixed
port; Ocak does not implement Ollama's `/api/*` endpoints).

## Using it from clients

- **OpenAI SDKs, Open WebUI, Continue, aider, …**: base URL `http://127.0.0.1:8090/v1`, any API
  key (or the one set with `--api-key`).
- **Code completion in editors**: load a code model (Qwen2.5-Coder, Mellum, StarCoder 2). llama.vim and llama.vscode take the
  endpoint `http://127.0.0.1:8090/infill`; Continue and others that send `suffix` use `http://127.0.0.1:8090/v1`.
- **Claude Code, OpenCode, Pi**: `ocak connect claude|opencode|pi` (v0.15.0 and newer) writes their settings from the
  running server's models (`--model`, `--addr`, `--api-key`, `--context`, `--global`, `--dry-run`,
  `--remove`; see `ocak connect --help`). For Claude Code it sets `ANTHROPIC_BASE_URL`,
  `ANTHROPIC_AUTH_TOKEN`, the model and its aliases, and `CLAUDE_CODE_MAX_CONTEXT_TOKENS` (without
  it Claude Code assumes a 1M context for unknown models). By hand:
  ```bash
  ANTHROPIC_BASE_URL=http://127.0.0.1:8090 ANTHROPIC_AUTH_TOKEN=local \
    CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768 claude --model Qwen3.5-4B-Q4_K_M
  ```
  Claude Code sends long system prompts and many tool definitions, so start `ocakd` with a
  context large enough for them (`--max-ctx 32768` or more if VRAM allows). If a prompt does
  not fit, `/v1/messages` returns the standard `prompt is too long` error, which makes Claude Code
  compact the conversation. Its `x-anthropic-billing-header` line, which changes with the
  conversation, is left out of the prompt, so that a new conversation can reuse the evaluated instructions.

## Request features

**Chat templates.** ChatML (Qwen, LFM), Llama 3 and the native Xing and Inkling-2-Mini formats use
built-in renderers. For every other model (Gemma, Phi, DeepSeek, GLM, Mistral, ...) the chat
template stored in the GGUF is rendered with minijinja (`raise_exception`, `strftime_now` and
Python string methods are available). If the template rejects a system message (Gemma 2), the
system text is merged into the first user turn; a template that does not compile or fails a
sample render falls back to a plain layout. Tool definitions are handed to the template when it has a place for them. The BOS token is left out of the rendered text when the
tokenizer adds it itself. Message content never becomes control tokens: special-token text typed
by a user (`<|im_end|>`, `</s>`, …) stays plain text.

**Responses API.** `/v1/responses` turns the request into a chat request, so the rest of this section applies to
it too, except `n` and `logprobs`. Nothing is stored: send the whole conversation in `input`;
`previous_response_id`, `conversation`, `prompt` and `background` get a 400. `reasoning: {"effort": "none"}` turns
thinking off. Function tools work, tools that OpenAI runs itself (`web_search`, ...) are ignored.
`usage.output_tokens_details.reasoning_tokens` is always 0: reasoning is counted in `output_tokens` only.

**Structured output.** `response_format: {"type": "json_object"}` forces a JSON object. With
`{"type": "json_schema", "json_schema": {"schema": {...}}}` the reply is constrained to the schema
(properties are emitted in declared order, only declared properties, `required` honoured). Supported:
`type` (also as a list), `enum`, `const`, `anyOf` / `oneOf`, `properties` / `required`, `items` with
`minItems` / `maxItems` (up to 64), local `$ref` (bounded depth), `nullable`, `allOf` with one schema in it, and

- for strings: `pattern`, `format` (`date`, `time`, `date-time`, `email`, `ipv4`, `uuid`), or `minLength` / `maxLength` (up to
  256). A pattern with look-around, back-references or `\b` is ignored, and so are other formats.
- for numbers: `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`. For the type `number`, bounds are taken to the next
  whole number outside (0.5 to 2.5 allows 0 to 3), and a number with bounds has no exponent.

Other keywords are ignored. An object schema without `properties` accepts any JSON object, or one whose values are as
`additionalProperties` says (any values where that schema is recursive). A schema using something else (`allOf` with several schemas, an
unknown `type`, a `$ref` that recurses too deeply, ...) is rejected with a 400 naming the construct.

**Log-probabilities.** `logprobs: true` with `top_logprobs` (0-20) returns, per generated token, its
log-probability under the model's own distribution (before penalties and grammar masks) and the most likely
alternatives, in the OpenAI `choices[].logprobs.content` shape. With `stream: true` they arrive in separate chunks with an
empty `delta` and `logprobs.content`, sent as tokens are decoded (slightly ahead of the text a stop filter may
hold back). Drafts stay on. The values come from the verify pass, so where drafts change the rounding (Inkling), they can
differ slightly from a run without drafts.

**`logit_bias`** (chat and text completions): `{"TOKEN_ID": NUMBER}` with numbers from -100 (the token never comes) to 100, for up to
1024 tokens. Drafts that need the plain best token are checked the slower way then. Diffusion models ignore it.

**Fields.** A field of `null` counts as missing. `max_tokens: -1` means no limit, and `top_k` of 0 or -1 turns it off. A body that
cannot be read is a 400 with the usual error object.

**Text completions.** `/v1/completions` takes a string, a list of token ids, or a list of them as `prompt`, and answers each (with `n`, each several
times; up to 128 replies). Token ids are turned back into text first. `echo` puts the prompt before the reply, `logprobs` (0-20)
returns the legacy `tokens` / `token_logprobs` / `top_logprobs` / `text_offset` lists for the reply; both together are a 400,
as there are none for the prompt. Without `temperature`, the replies are greedy.

With `suffix`, the model writes what belongs between `prompt` and `suffix`. This needs a model with fill-in-the-middle tokens that was
trained for it, such as Qwen2.5-Coder, Mellum or StarCoder 2; others get a 400, or write something else when they only have the
tokens (Qwen3). `/infill` does the same with llama.cpp's fields: `input_prefix`, `input_suffix`, `input_extra` (other files, `filename` and
`text`), `prompt` (the beginning of the line), `n_predict`. Without `model` it uses the loaded one. It does not stream.

**Bridged models** (llama.cpp): `stream: true` is relayed live from llama-server's own SSE, token by token.

**Seed, `n`, images.** `seed` (chat and completions) makes sampled replies reproducible. `n` (1-16,
non-streaming only) returns several choices, run as concurrent requests with seeds `seed`, `seed + 1`,
...; `n > 1` with `stream` is rejected. Image parts in messages (`image_url`, `input_image`, Anthropic
`image`) get a 400 on native models instead of being dropped silently, except vision models (below); bridged models
still receive them.

**Images (Qwen2.5-VL, Qwen3-VL, Qwen3.5 and its family (Qwen3.8, Ornith, Qwopus), Qwen4, Gemma 3, Gemma 4, Muse Glimmer, Inkling-2-Mini, Neutrino-2; native).** A decoder that has its vision `mmproj-*.gguf` in the same
directory is served by the native engine with image input (on by default; `--native-vision false` / `OCAK_NATIVE_VISION=0`
keeps such models on the llama-server bridge). The decoder runs on Vulkan, HIP (not the Qwen3.5 family, Inkling-2-Mini and Neutrino-2) or the CPU (`--backend`); the vision encoder runs
on Vulkan whichever decoder is chosen (0.2 s for 200 tokens, 0.7 s for 576, falls back to the CPU encoder when the GPU one cannot be set up; Muse Glimmer's
1.9B-parameter encoder takes ~1.1 s for a 286-token image and ~2.6 s for 512, ~1.5 s / ~3.6 s when the decoder has filled
VRAM and its weights stay in host memory, versus ~25 s / ~47 s on 12 CPU threads; Inkling-2's ~0.2 s for 256 tokens) and
its output is cached per image (the most recent ones, up to 512 MB of RAM); the KV pages of a prompt with an image are cached as well (keyed by the picture's
content), so a conversation that keeps sending the same picture pays once. Images must be base64: OpenAI `image_url` / `input_image` with a `data:` URL, Anthropic `image` with a
`base64` source; remote URLs are refused (400) rather than fetched. PNG and JPEG, up to 32 images per request.
Each image is scaled (aspect ratio kept, sides multiples of 32; 48 for Gemma 4, 28 for Muse Glimmer; Inkling-2-Mini and Neutrino-2 keep the picture's size,
padded to multiples of 40) to at most `--vision-max-tokens` decoder tokens (default 512), so latency is bounded; streaming, `n`, sampling and stop sequences work as for text. MTP
heads draft for image requests too. Output matches `llama-mtmd-cli` for greedy decoding on the same image.

The projector has to belong to the model's family (`qwen2.5vl_merger` for Qwen2.5-VL, `qwen3vl_merger` for Qwen3-VL / Qwen3.5 / Qwen4, `gemma4v` / `gemma4uv`
for Gemma 4, `gemma3` for Gemma 3, `muse-glimmer` / `muse-glimmer-1.5` for Muse Glimmer, `inkling2v` for Inkling-2-Mini / Neutrino-2, `minicpmo5_5` for MiniCPM-o 5.5) and end in its embedding width, so several projectors can share a folder. One in
the model's own folder wins; otherwise a matching projector anywhere in the models folders is used (e.g. a shared
`gemma-mmproj/`), the one with the closest file name first. `mtp-<model>.gguf` heads are companion files too: they
are not listed as models.
Gemma 4 images keep their aspect ratio in 48-pixel blocks, between 70 tokens and `--vision-max-tokens`; Gemma 3
always uses 896 x 896 (256 tokens): a non-square image is scaled to fit and centred on a black canvas, as llama.cpp does
(the transformers processor stretches it instead).
On Gemma 3 and on Gemma 4 12B and larger the tokens of one image attend to each other in both directions, so an
image is prefilled as one batch and is capped at 256 tokens there. The Gemma 4 E2B / E4B and Gemma 3 encoders
run on Vulkan (Gemma 3: about 2 s per image, 55 s on the CPU); the Gemma 4 12B+ embedder has no transformer and runs
on the CPU in well under 0.1 s. When the GPU has no memory left for a picture, that picture is encoded on the
CPU, which takes much longer; the next one tries the GPU again.

**Audio (Gemma 4 E2B, E4B, 12B; native).** The same `mmproj` carries an audio encoder: send OpenAI `input_audio`
parts (`{"type": "input_audio", "input_audio": {"data": <base64 file>, "format": "wav"}}`) in chat messages, in any
order with text and images. WAV (16-bit PCM or 32-bit float), MP3, FLAC, Ogg Vorbis, Opus (Ogg `.opus` or WebM:
voice notes, browser recordings; mono or stereo), AAC-LC (M4A / MP4 or raw ADTS), ALAC and WebM / MKV with Vorbis
(`format` `wav`, `mp3`, `flac`, `ogg`, `opus`, `aac`, `m4a`, `alac`, `webm`, ...; the container is recognised from the
content), any rate from 8 to 192 kHz, mono or multi-channel, resampled to 16 kHz with a band-limited sinc filter; up
to 300 s per clip. HE-AAC (SBR), multichannel Opus and other formats are a 400. Each 40 ms of
audio becomes one decoder token (11 s = 275 tokens), attending causally. E2B / E4B run a 12-block conformer on Vulkan
(about 0.3 s per 30 s of audio, 3.3 s on the CPU encoder, which is the fallback and what `--backend cpu` uses; clips
past 30 s are encoded in independent 30 s segments, as llama.cpp does); the 12B projects raw 40 ms frames on the CPU
(well under 0.1 s). Embeddings match llama.cpp (worst token cosine 0.9999 on a speech
clip) and greedy replies match llama-server. E4B transcribes speech word for word with a prompt like "Transcribe
this audio."; the 12B tends to comment on what it hears instead (llama-server does the same). The 26B-A4B and 31B
have no audio encoder (400).

**Audio (MiniCPM-o 5.5; native).** The same `input_audio` parts, formats and 300 s limit. The encoder is a file of its own,
`audio/MiniCPM-o-5_5-audio-F16.gguf` in OpenBMB's repository: put it next to the model (or anywhere in the models folders, with its
name unchanged). `vision/MiniCPM-o-5_5-vision-F16.gguf` is only needed for pictures. One second of audio becomes 10 decoder tokens. The encoder,
Whisper medium's with a view of one second ahead, takes about 0.4 s per 30 s of audio on Vulkan (RX 6700 XT) and 7 s on the CPU
(Ryzen 5 5600). A clip goes to the CPU when the GPU has no memory left for it. Clips and pictures can be mixed in any order.

**Spoken replies (MiniCPM-o 5.5; native).** The model can answer with its own voice, as in OpenAI's API:

```bash
curl http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "MiniCPM-o-5_5-Q4_K_M", "messages": [{"role": "user", "content": "Tell me a joke."}],
  "modalities": ["text", "audio"], "audio": {"voice": "normal", "format": "wav"}}' \
  | jq -r '.choices[0].message.audio.data' | base64 -d > joke.wav
```

- **Files**: the folders `tts` and `token2wav-gguf` of OpenBMB's repository, with their names, next to the model (1.8 GB; the web
  page downloads them with the model). `ocak.modalities` of the model then lists `voice`.
- **The reply** has `audio: {"id", "data", "transcript", "expires_at"}` and `content: null`: the text is the `transcript`. With
  `stream: true` the pieces of both come as `delta.audio.transcript` and `delta.audio.data` (base64, about one second each);
  the text is far ahead of the sound, and `finish_reason` comes after the last sound.
- **Formats**: `wav` (default without `stream`), `mp3` and `pcm16` (24 kHz, one channel; default with `stream`). 
- **Voice**: there is one, which speaks English and Chinese, in two forms: `"voice": "normal"` sounds best, `"fast"` is made 1.6 to 2 times
  as fast and sounds a little less natural. Any other name gets the default, `normal` unless `OCAK_VOICE_FAST=1` is set. Only one
  form is in memory; changing it loads the other one, which takes about a second. On the web page it is a setting.
- **The next turn** can send the text as `content`, or only `"audio": {"id": ...}`: the server remembers the text of its last 512
  spoken replies until it is restarted.
- **Speed**: the voice runs on the CPU, next to the text model. On a Ryzen 5 5600 the first sound comes after about 1 s, and
  the rest 1.3 to 1.5 times as fast as it is spoken. On a slower CPU try the `fast` voice. It takes up to 2 GB of RAM while the model is loaded. Two replies are spoken at the same
  time, both slower; more wait for their turn.
- **Limits**: a spoken reply does not think first, takes no `n` above 1 and no `response_format`, and its text is written without drafts
  and not next to other replies. A tool call is not spoken, only the text before it. `/v1/responses` and `/v1/messages` have no spoken
  replies.

<a id="live-conversation"></a>
**Live conversation (MiniCPM-o 5.5; native).** Over a WebSocket at `/v1/realtime` the model hears the microphone all the time and
decides every second whether it listens or speaks. With a camera it also sees a picture per second. It waits until a question is finished, and stops when it is interrupted.
It can use tools while it speaks. [`examples/live_conversation.py`](../examples/live_conversation.py) is a complete client for microphone and speakers,
[`examples/live_openai.py`](../examples/live_openai.py) one with a tool, on OpenAI's Python SDK.

Two kinds of messages are understood: OpenBMB's, the ones of the model's own server, and those of [OpenAI's Realtime API](#live-openai).
A client that offers the subprotocol `map.realtime`, connects with `?mode=` or sends `session.init` at once gets the first kind.

It needs the files for audio input and for spoken replies (above). OpenBMB's messages, JSON text:

| From | Message | |
| :--- | :--- | :--- |
| server | `session.queue_done` | Ready. |
| client | `session.init` | `payload`: `system_prompt` (default: `Streaming Omni Conversation.`, as in training, and that the model sees the user while pictures come; put your own after the same sentences, or it denies that it can see), `generate_audio` (default true; false: text only, no voice files needed), `voice` (`normal` or `fast`), `tools` and `fc_duplex` (below). |
| server | `session.created` | `model`, `session_config` with the sample rates. Loading the model comes before it. |
| client | `input.append` | `input`: `audio` (base64 of 32-bit float samples, 16 kHz, one channel; or a WAV file), `input_id` (comes back in the answers), `video_frames` (what the camera sees: up to 4 PNG or JPEG pictures as base64 or `data:` URLs, one is usual), `force_listen` (true: do not start to speak). Send sound all the time, also silence, best a second at a time. |
| server | `response.output.delta` | What the model did in a second. `kind` `listen`; `text` with `text`; or `audio` with `audio` (base64 of 32-bit float samples, 24 kHz; can come more than once in a second). `end_of_turn` is true with the last sound of what it had to say (with the last text without a voice). `metrics`: `wall_clock_ms`, `audio_encode_ms`, `vision_encode_ms`, `p_speak`, `kv_cache_length`. |
| client | `session.close` | |
| server | `error` | `error`: `code`, `message`, `type`. The conversation is over. |
| server | `session.closed` | `reason`. |

**With tools** (`tools` in `session.init`, a list as in chat completions, or `"fc_duplex": true`) the model thinks and makes calls in a silent
part of every second, while it speaks or listens. A call that does not fit into a second goes on in the next one. The server then sends these
messages instead of `response.output.delta`, all with `unit_index` (the second) and `input_id`:

| From | Message | |
| :--- | :--- | :--- |
| server | `response.unit.started` | `tool_events` and `standalone_events`: what the model was told in this second. |
| server | `response.spoken.delta` | `steps` (a list with `text`), `audio` with `sample_rate`. |
| server | `response.spoken.end` | `reason`: `listen`, `slot_eos` (it goes on in the next second), `tts_pad` (the same, without a new word) or `turn_eos`; `full_text` of the turn. |
| server | `response.tool_call.begin`, `.delta`, `.done` | `tool_call_id`; at the end `call` with `name` and `arguments` (an object), or `error`. The model is told about an error by itself. |
| server | `response.think.begin`, `.delta`, `.end` | Its thoughts, if it has any. |
| server | `response.non_spoken.end`, `response.unit.committed` | The silent part is over (`eos`, `no_action` or `budget_reached`); everything of this second was sent, `metrics`. |
| client | `input.tool_result` | `tool_call_id`, `content` (text or JSON). At any time; also in pieces, `input.tool_result.delta` (`delta`) and `input.tool_result.done`. |
| client | `input.standalone_event` | `content`: news that nobody asked for, such as "The doorbell rang". The model decides whether it says something. |

- **System prompt**: with tools the model needs its protocol explained. A prompt that does not do that (it mentions no `..._slot`) is put behind
  the model's own one.
- **Results**: up to 2048 tokens each; the rest is cut off, and the model is told so.
- **Speed**: 0.25 s for a second of conversation on an RX 6700 XT, up to 0.6 s while it makes a call; with the camera 0.75 s, up to 1 s.

<a id="live-openai"></a>
**With OpenAI's Realtime API** (`gpt-realtime`'s messages; also the names from before it was final with the header `OpenAI-Beta: realtime=v1`):

```python
async with AsyncOpenAI(base_url="http://127.0.0.1:8090/v1", api_key="none").realtime.connect(model="MiniCPM-o-5.5") as live:
    await live.session.update(session={"type": "realtime", "instructions": "You are a friendly assistant.", "tools": [...]})
```

- **Session**: `instructions`, `tools`, `output_modalities` (`["text"]`: no voice), `audio.output.voice` (`normal`, `fast`; other names are the normal
  one). Send `session.update` before the first sound: a conversation keeps what it began with. `session.created` comes when the model is loaded.
- **Sound**: 16-bit samples at 24 kHz in both directions, `audio/pcm`. `speed` and other formats are not supported.
- **Turns**: the model decides by itself when to speak and when to stop. `turn_detection` changes nothing, `input_audio_buffer.commit` and
  `response.create` are not needed. A client that sends no sound for 1.5 s, as with push to talk, gets seconds of silence so that the
  model can answer.
- **Text and pictures**: `conversation.item.create` with `input_text` or `input_image` (a `data:` URL) reaches the model as an event;
  `response.create` with `instructions` too.
- **Calls** come as `response.function_call_arguments.done`, `response.output_item.done` and in `response.done`; the result goes back as a
  `function_call_output`. Speaking goes on meanwhile.
- **Interrupting**: `response.cancel` stops the sound of the current reply. There is no `input_audio_buffer.speech_started` and no
  transcript of what the user says.

For all clients:

- **Web page**: the sound-wave button below the input (models whose `ocak.modalities` has `live`). What the model said stays in the chat as
  text, and can be played again until the page is closed. "Camera" shows the model what the camera sees. A page that does not run on the same computer needs https for the microphone and the camera.
- **Camera**: needs `MiniCPM-o-5_5-vision-F16.gguf`. `?mode=omni` loads it at the start, without `mode` it is loaded with the first picture,
  and `?mode=audio` takes no pictures. A picture is seen at about 448x448 pixels, too few for small text. Of several `input.append` in a
  second only the last pictures count, and they are left out while more than two seconds of sound are waiting.
- **Playing the sound**: pieces of about a second come about once a second, sometimes two close together and several at the end of an
  answer, and the first one of an answer can be much shorter. Start it so that it ends about 1.2 s after it came; otherwise there is a gap
  after it.
- **Model**: `?model=NAME`; an unknown name or none takes the loaded MiniCPM-o, else the first one in the models folders.
- **API key**: the usual headers, or from a browser the subprotocols `["map.realtime", "map-api-key.KEY"]`. As for all routes, a web page
  that `ocakd` does not serve itself can only connect when `--host` is not a loopback address; set an API key then.
- **Speed**: on an RX 6700 XT with a Ryzen 5 5600 a second of conversation takes 0.2 to 0.3 s, and the first sound comes about 1.7 s after the
  model decided to speak. The voice runs on the CPU (0.65 s for a second of sound, `fast` 0.4 s). With a picture a second takes 0.5 to 0.7 s. With the audio encoder on the CPU it does
  not keep up. When more than a minute of sound is waiting, the conversation ends with `too_slow`. Keep the graphics card free for it: on Windows
  Ocak cannot see how much VRAM other programs use, and with 1.3 GB of 16 taken by them, pictures were encoded on the CPU (about 2.3 s instead of 0.3).
- **Memory**: up to 16384 tokens of context, about 15 minutes, or 4 with the camera; then the oldest part is forgotten, which takes up to 3 s.
- **Together with other requests**: chats with the same model go on at the same time. A request for another model ends the conversation
  (`model_unloaded`).
- **Limits**: one conversation at a time; only on the Vulkan backend. Use headphones, or a
  client that removes the echo: otherwise the model hears itself.

**Video (MiniCPM-o 5.5; native).** A video is one picture per second, each followed by its second of sound. Send either

- the file: `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}` with an MP4, MOV, WebM, Matroska or AVI
  file of up to 32 MiB. This needs `ffmpeg` on the computer that runs `ocakd`: in the `PATH`, or named by `OCAK_FFMPEG`. Or
- the pictures: `{"type": "video", "video": ["data:image/jpeg;base64,...", ...], "fps": 1, "audio": "<base64 audio file>"}`, with 1 to
  64 PNG or JPEG pictures, how many of them make a second (default 1) and, if there is any, the sound from the first picture on.
  This needs no `ffmpeg`; the web page does it this way.

A video can be 300 s long and has at most 64 pictures: longer than 64 s, they are spread evenly, and the sound stays complete.
A picture takes about 70 decoder tokens and a second of sound 12, so 12 s are about 1000 tokens and 3 minutes about 6300. The
pictures get no slices, so small text is hard to read: send a still picture for that. Without
`MiniCPM-o-5_5-audio-F16.gguf` the model only sees the pictures. On an RX 6700 XT, 12 s of video take about 2 s to prepare
and 3 minutes about 12 s; the last few videos, pictures and clips are remembered for the next turn. Pictures, clips and videos
share the limit of 32 per request. The server never fetches a URL.

**Documents (every model).** Chat messages can carry documents: OpenAI `file` parts
(`{"type": "file", "file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64,..."}}`), Responses-style
`input_file` parts, and Anthropic `document` blocks (`base64` or `text` sources). The server extracts their text and puts
it in the message as `<document name="...">...</document>`, so native and bridged models read it like typed text. PDF
(the text layer, with `[page N]` markers; a scanned PDF, which has none, is sent to a vision model as the image of each page: the first 8, or as many as fit in a quarter of the context, up to 32 per request (apart from the 32 images). JPEG scans pass through, Flate / LZW pixel data in gray, RGB, CMYK or indexed colour is re-encoded as PNG; CCITT fax, JBIG2 and JPEG 2000 scans are a 400 naming the format, and a model without image input is a 400 saying so); Word / Excel / PowerPoint (DOCX with
tables, XLSX as `[sheet NAME]` blocks of tab-separated rows with stored values, PPTX as `[slide N]` blocks with speaker
notes) and the OpenDocument equivalents (ODT, ODS, ODP); EPUB (chapters in reading order); RTF (code pages, Unicode);
HTML (converted to readable text); UTF-8 / UTF-16 text files (plain text, Markdown, CSV, JSON, source code...). Legacy
binary Office files (Word / Excel / PowerPoint 97-2003: `.doc` text with fields resolved and tables as tab-separated
rows, `.xls` as `[sheet NAME]` blocks, `.ppt` as `[slide N]` blocks with notes) are read too; Word 6 / Excel 5 files
and password-protected ones are a 400 saying so. Up to 32 MiB and 2 million characters per document, 16 per request;
uploaded file ids and URLs are refused. A 250-page PDF extracts in under a second; extracted text is cached per file, so
a conversation that resends it pays once. The document still has to fit the context window.

**Downloading models (web UI Download page).** Search GGUF repositories on Hugging Face, pick a quantization (the
page marks what fits the GPU and recommends Q4_K_M) and download it, with the repository's vision projector when it has
one. Files go to `<first models dir>/<owner>_<repo>/` (projectors renamed `mmproj-<model>-<quant>.gguf`), one download at
a time, resumable (`.part` files: Cancel then Resume continues where it stopped), checked against the SHA-256 Hugging
Face publishes, after a free-space check. A finished download rescans the models folders, so the model is in the menu
without a restart. A split GGUF (`-00001-of-0000N`) is one entry, and all its parts are downloaded. The server contacts huggingface.co
only for these requests; gated or private repositories need `HF_TOKEN` (or `~/.cache/huggingface/token`).

**Length.** Without `max_tokens`, generation runs until the model stops or the context is full.
A conversation longer than the context window is trimmed on the OpenAI routes: the system
message and as many recent whole turns as fit are kept, and room is left for the reply. The
Anthropic route rejects it instead (see above).

**Sampling.** `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `presence_penalty` and
`frequency_penalty` are supported; anything not set in the request comes from the model's preset
(see [CONFIGURATION.md](CONFIGURATION.md#model-presets)). `temperature: 0` is greedy decoding.

**Stop sequences.** `stop` (OpenAI) and `stop_sequences` (Anthropic) are matched anywhere in the
output, even inside a token, and are never included in the reply or the stream. Anthropic
responses report `stop_reason: "stop_sequence"` with the matched string. At most 16 stop sequences
of up to 256 bytes each (they are checked at every token); more is a 400.

**Reasoning models.** Thinking output is returned separately: `reasoning_content` on OpenAI
routes, `thinking` blocks on `/v1/messages`.
- OpenAI: `chat_template_kwargs: {"enable_thinking": true|false}` switches thinking on templates
  that support it; `reasoning_max_tokens: N` caps the reasoning length.
- Anthropic: `thinking: {"type": "enabled", "budget_tokens": N}` or `{"type": "disabled"}`.
- gpt-oss ignores the limit in requests with tools: cut short, it often answers instead of calling one.

**Tool calling.** OpenAI `tools` / `tool_calls` and Anthropic `tools` / `tool_use` are supported
in both streaming and non-streaming mode. While a reply is streamed, text is sent as it is
generated; tool calls follow when the model emits them. With Gemma 4, Qwen4, LFM3 and Nemotron 3 a call has to start with the
model's own tool token: an example of a call that the model only quotes stays text. With most other models (Qwen3,
Qwen3.5, GLM, Spark, Xing, LFM2, Granite, MiniCPM5) an example stays text in backticks or in a code block. `tool_choice`:
- `"auto"` (default): the model decides.
- `"none"`: tools are left out of the prompt.
- `"required"` / `{"type": "any"}`: the reply is started as a tool call, the model picks the tool.
- a named function / tool: the reply is started as a call to that tool, so the model only writes
the arguments. The name must match one of the declared `tools`; otherwise the request is rejected
with `400 invalid_request_error`.

Any other value, or a named choice without a name, is rejected with the same error.

Forcing works by pre-filling the start of the reply where it begins with the
answer; when the template opens a reasoning block first, or the model's call format has no
pre-fill (Gemma 4, gpt-oss, LFM2 and others), the model may reason, and decoding is then constrained to
the opening of a call to one of the tools (not on DiffusionGemma, which only gets a "must call" instruction).
The arguments are the model's own, and `max_tokens` can still end the reply before the call. A call that it cuts stays text. Templates that open `<think>` only on request (Qwen3.5 family) are rendered in
non-thinking mode for a forced call so the pre-fill applies, and a forced reply ends after its
first call (`</tool_call>`), which keeps thinking models from continuing into an answer. The
pre-fill stops at a token boundary of the model's own call text (for example `<tool_call>\n`, not
`<tool_call>\n<function=`), since cutting a token in half made models misspell the tool name.

**JSON mode.** `response_format: {"type": "json_object"}` (or `json_schema`) constrains decoding to
a valid JSON *object*; with `json_schema` the reply is constrained to the schema (see Structured output). ChatML models that can
switch their reasoning off (Qwen, Ornith, MiniCPM, LFM3) answer directly; with other reasoning models the constraint starts after the reasoning block. Whitespace between JSON tokens and after the document is limited, so it cannot fill the reply up to `max_tokens`.
gpt-oss and the Inkling models reason first (as set with `reasoning_effort`), and the constraint starts with the final answer. With tools in the
request, thinking off means a short reasoning on gpt-oss, Muse Glimmer and Neutrino-2: they cannot call a tool from inside the answer.

**Cancellation.** Closing the connection cancels the generation (also when tools are in use); Qwen4 on Vulkan with one
card also stops reading the text prompt of a lone request, after the current chunk (up to 3072 tokens), and keeps what it has read.

**Concurrency.** Up to 8 requests for the same dense or mixture-of-experts model are
batched into one forward pass per step (continuous batching). The same holds for the hybrid
models (LFM, Qwen3.5 / 3.8, Qwen4, and on Vulkan Nemotron-H, NemoChonk, Dory, ZAYA1, GigaChat 4, Raon-1, Ling 3.0, Granite 4.0-H, Inkling-2-Mini and Neutrino-2), each sequence needing extra VRAM for its
recurrent state (~150 MiB on a 27B model; on Qwen4 its own KV and indexer caches too, about 100 MiB at 2k tokens; on Inkling-2-Mini and Neutrino-2 about 130 MiB per 1k tokens, less after the first few thousand); a lone request keeps speculative decoding and prefix
reuse, and requests that queue up behind a running one are then decoded together (image requests on these models
always run alone, after the running batch, except on Inkling-2-Mini and Neutrino-2). Xing, GLM-4.7-Flash and the other
`deepseek2` models run one request at a time; further requests queue.

**Errors.** OpenAI routes return `{"error": {"message", "type", "code"}}`, the Anthropic route
returns `{"type": "error", "error": {"type", "message"}}`. Request bodies may be up to 64 MB.

### Decisions

Decision models answer typed questions about a text by reading the probabilities of a few label tokens. They write nothing,
so an answer takes one pass over the prompt: about 30 ms per question for a short text with a 2B model on an RX 6700 XT.
`/v1/systemone` follows TypeSafe's System One API, as llama.cpp's server does:

```bash
curl http://127.0.0.1:8090/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "The app crashed while paying and I was charged twice. I want my money back!",
  "questions": {
    "team": { "type": "choice", "instructions": "Which team should handle this?",
              "criteria": { "billing": "Payments and refunds", "tech": "Bugs and logins", "sales": null } },
    "urgency": { "type": "score", "instructions": "How urgent is it?",
                 "criteria": ["not urgent", "can wait a day", "right now"] },
    "refund": { "type": "noul", "instructions": "Does the customer want a refund?" }
  }
}'
```

- `state` is a text, or any JSON object or array.
- `choice` picks one option (up to 52 to 255, by model), `score` gives a level (2 to 10 levels, lowest first), and `noul` the
  probability of yes; its `criteria` may describe `true` and `false`.
- `answers` has `choice` or `score` with `probabilities` and a `confidence` from 0 to 1, or `noul`.
- Without `model` the first decision model is used. `score_readout` (`median`, `mean`, `argmax`) works for d1.
- Every question is read on its own. d1 models were trained with up to 16 questions in one pass, so llama.cpp's answers for
  several questions differ a little unless it is sent `"set_size": 1`.
- Models that read their prompt in both directions (d1, T-Decision, pplx-decider, Nemotron Decision) take it in one
  piece: up to 4096 tokens per question, fewer when VRAM is short. They cannot chat, and do not run on HIP.
- Not supported: images and audio, and d1's `number`, `box`, `boxes`, `multiple` and `abstain_below`.

## Security

By default `ocakd` listens on `127.0.0.1` and only accepts requests whose `Host` header is a
loopback address (protection against DNS rebinding); cross-origin browser requests are refused.

- `--api-key KEY` (or `OCAK_API_KEY`) requires `Authorization: Bearer KEY` or `x-api-key: KEY` on
  every route except the web page (`/`, `/ui`) and `/health`.
- Binding a non-loopback address (`--host 0.0.0.0`) or setting `OCAK_ALLOW_REMOTE_HOST=1`
  accepts other `Host` headers. Use an API key when the server is reachable from other machines.

## Monitoring

- `GET /v1/ocak/status`: the loaded model with its effective `max_ctx`, KV page count, KV format
  (`q8`, `q8-gtt`, `mla-f16`, …), prefix-cache counters, VRAM / GTT use, GPU power and
  temperature. While a reply is being generated it answers immediately with the last snapshot and
  `"generating": true`.
- `GET /metrics`: Prometheus counters (requests, generated tokens, prefix-cache hits) and GPU
  gauges.
- `/ui`: a chat and dashboard page (dark and light themes follow the system setting; chats grouped by day, starter
  prompts, live GPU state, model load / sleep). The model is picked from the menu in the header (loaded model first, then
  grouped by family and sorted by size, with a search box for long lists, and an Unload button), which shows each
  model's state, size and inputs; the audio buttons are disabled for models without audio input. The settings panel
  (gear button) holds the system prompt, reply length, thinking, the API key, and sampling overrides saved per model
  (temperature, top-p, top-k, min-p, repeat / presence / frequency penalties, seed); fields left blank are not sent,
  so the model's preset applies. 🔊 below the input lets a model with a voice (MiniCPM-o) speak its answers. Audio for Gemma 4 and MiniCPM-o: 📎 attaches audio files (anything the browser can
  decode, including Opus / WebM / M4A, or drop them on the input) and 🎤 records from the microphone (needs localhost or
  https); clips are converted in the browser to 16 kHz mono WAV and sent as `input_audio` parts. They stay in memory for
  the page's lifetime and are resent with later turns.
  Videos for MiniCPM-o: 📎 or drop. The browser takes a picture per second (at most 64) and the sound out of the file; one it
  cannot play (up to 24 MB) goes to the server as it is, which needs `ffmpeg` there.
  Images for vision models: 📎, drop, or paste (screenshots) attaches PNG / JPEG / WebP / GIF / BMP / AVIF; the browser
  scales each to at most 1568 px on the long side and sends it as a JPEG `image_url` part (transparency becomes
  white). Models without image input refuse them. Attachments (documents, audio, images, videos) are also uploaded to the
  server, into `.ocak-attachments/` next to the models, so a chat keeps them across page reloads: the browser saves
  only names, sizes and ids, and fetches the files again when the chat is opened or sent. Deleting a chat deletes
  its attachments; the store keeps at most 4 GiB (least recently used go first, and a missing one shows as "no longer
  on the server").
- `ocak top --addr 127.0.0.1:8090`: the same telemetry in the terminal as a full-screen dashboard (bars for VRAM, GTT,
  GPU load and RAM, a GPU-load history, the tokens per second of the last request, the loaded model's backend, KV format
  and allocated context, and every model with whether it is on the GPU, asleep in RAM or only on disk). `NO_COLOR`
  turns colours off; piped output prints plain frames. For an MoE model whose experts partly live in host memory it shows the VRAM expert cache: hit
  rate since load, MiB copied in from host memory (over PCIe on a discrete GPU), and MiB per generated token of the
  last request seen while watching. `/v1/ocak/status` has the same counters under `active.expert_cache` (`hits`,
  `misses`, `fill_bytes`; refreshed between requests). Qwen4 IQ4_XS on a 12 GB RX 6700 XT, short chat, warm cache:
  93% hits, ~25-35 MiB per token.

## Power management

After `--sleep-idle-seconds` (default 120; 30 on an AMD APU running on battery, unless you set it) without requests the model is unloaded and the Vulkan
device destroyed, which lets the RX 6700 XT return to ~29 W idle instead of staying clocked up
(about 54 W). The next request reloads the model, mostly from the page cache (a few hundred
milliseconds for small models). A model that is still generating is never unloaded.

## Other model sources

- **llama.cpp bridge.** Models whose architecture Ocak does not implement natively are served by
  a `llama-server` child process started on demand (from `$LLAMA_CPP_DIR/build/bin`, default
  `~/llama.cpp`), configured from the preset file. Requests are forwarded with all their fields.
- **Fleet.** Requests with the header `x-ocak-tier: fleet` or a model name starting with `fleet:`
  are forwarded to a mergen fleet server (`MERGEN_SERVER_URL`,
  default `127.0.0.1:8088`).

Both bridges relay streaming requests live from the upstream server's own SSE stream, token by token.

## Running as a service

```bash
mkdir -p ~/.config/systemd/user
cp packaging/ocakd.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now ocakd.service
```

The unit runs `~/.local/bin/ocakd` on port 8090 (plus `--compat-port 11434`) and uses
`OCAK_MODELS_DIR` / the default models directory; edit its `ExecStart` line for other options.

## Failure handling

- **Lost GPU device.** If a request fails with a device-lost error (Vulkan `ERROR_DEVICE_LOST`, HIP
  launch failure / illegal address) after a driver reset, the running requests get the error, the model
  is unloaded and the next request reloads it on a fresh device, instead of every request failing until
  `ocakd` restarts.
- **NaN output.** If no logit is a number, on any backend, the request fails with "the model's output is not a
  number (NaN)". When several requests run together, only the broken reply ends early, with finish reason
  `length` and a line on stderr. Its KV pages are not reused.
- **Sleep / unload.** Persisting the disk prefix cache (`OCAK_KV_CACHE_FILE`) and releasing the device
  run on a blocking thread, so other requests are served meanwhile; no model loads until the old one has
  released its VRAM.
