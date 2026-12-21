![slidegeist_logo](https://github.com/user-attachments/assets/97a1e482-d90c-41a0-a27c-a503043accad)

Slidegeist turns a lecture recording into a Markdown deck: one image per
slide state, the transcript spoken while it was shown, OCR text, and a
description precise enough to reconstruct the slide. It is a single Go binary
without library dependencies. It calls `ffmpeg`/`ffprobe` and, if installed,
`tesseract` and `yt-dlp`, and talks to one speech-to-text and one multimodal
chat service over HTTP.

## Installation

```bash
go install github.com/krystophny/slidegeist/cmd/slidegeist@latest
```

or, in a checkout, `go build -o slidegeist ./cmd/slidegeist`. Go 1.26 or later.

| Program | Needed for |
|---|---|
| `ffmpeg`, `ffprobe` (6.1 or later) | always |
| `tesseract` with `eng` and `deu` data | OCR; skipped when absent |
| `yt-dlp` | downloads from sites other than Opencast |

| Service | Default | Purpose |
|---|---|---|
| OpenAI-compatible multimodal chat (llama.cpp) | `http://127.0.0.1:8081` | slide classification and description |
| OpenAI-compatible transcription (whisper.cpp `whisper-server`) | `http://127.0.0.1:8427` | transcript |
| Mistral Voxtral, OpenRouter | opt-in with `--cloud` | remote transcript and descriptions |

## Usage

```bash
slidegeist lecture.mp4                         # everything local
slidegeist lecture.mp4 --out result/           # choose the output directory
slidegeist lecture.mp4 --cloud                 # Voxtral audio, OpenRouter descriptions
slidegeist slides lecture.mp4                  # no transcription
slidegeist https://tube.tugraz.at/portal/watch/<event-id>
```

`slidegeist --help` lists every option. Each stage leaves a checkpoint, so
running the same command again resumes an interrupted run; `--retry-failed`
retries a stage that failed and `--force-redo-ai` regenerates every
description.

Output:

```
result/
├── slides.md                  # deck: time range, image, transcript, OCR, description per slide
├── slides/slide_001.jpg ...   # retained slide states; rejected ones end in .non-slide
├── transcript.json            # timed segments (schema slidegeist-transcript-v2)
└── transition_detection.json  # detector evidence, thresholds and the classification filter
```

`--split` writes `index.md` and one `slide_NNN.md` with YAML front matter per
slide instead of `slides.md`.

## Pipeline

1. **Transition detection** samples the video every 0.5 s and fuses six
   evidence channels with per-video robust thresholds. It never targets a slide
   count or assumes a cadence ([docs/transition-detection.md](docs/transition-detection.md)).
2. **Slide extraction** takes each state's frame at 80 % of its duration.
3. **Transcription** sends the audio to the transcription service.
4. **OCR** runs Tesseract on every frame.
5. **Description** asks the multimodal model to classify each frame as `SLIDE`
   or `NON-SLIDE` and to describe slides in five sections. Non-slide states
   (desktop, dialogs, recording controls) are removed reversibly and their
   time joins the neighbouring slide.

## Transcription

The local Whisper server is the default. Long audio is sent in 2-minute
chunks whose offsets are measured from the PCM sample count. Voxtral
(`--transcriber voxtral` or `--cloud`) receives 16 kbit/s Opus in requests of
at most 20 minutes and returns speaker labels, renumbered `SPEAKER_00`,
`SPEAKER_01`, ... by first appearance. `--no-diarize` asks it for word timing
instead. Voxtral cannot return word timing and speaker labels together.

There is no automatic fallback between providers: a missing API key stops the
run before any download, so audio meant to stay local is never uploaded.

| Variable | Default | Purpose |
|---|---|---|
| `SLIDEGEIST_TRANSCRIBER` | `whisper` | default backend |
| `SLIDEGEIST_WHISPER_URL` | `http://127.0.0.1:8427` | Whisper server |
| `MISTRAL_API_KEY`, `SLIDEGEIST_MISTRAL_API_KEY` | – | Voxtral key; the second wins |
| `SLIDEGEIST_MISTRAL_URL` | `https://api.mistral.ai` | gateway override |
| `SLIDEGEIST_VOXTRAL_MODEL` | `voxtral-mini-latest` | model id |
| `SLIDEGEIST_VOXTRAL_MAX_CHUNK_S` | `1200` | longest request in seconds |
| `SLIDEGEIST_VOXTRAL_BUSY_WAIT` | `1800` | seconds per request to wait out HTTP 429/503 before error retries |
| `SLIDEGEIST_DIARIZE` | `auto` | `off` disables speaker labels for every run |

Mistral refused 38-minute requests with `429 backend_out_of_capacity` for
over half an hour on 2026-11-16 while 20-minute requests passed within
seconds, hence the chunk limit.

## Slide descriptions

The local llama.cpp server is the default. Frames larger than
`SLIDEGEIST_LLAMACPP_MAX_IMAGE_DIMENSION` are downscaled only in the copy sent
to the service. An answer that breaks the frame-type contract is retried once
with the image and the partial answer; the image is kept because a text-only
retry invents formulas on handwritten pages. The local server has one slot and
is never sent concurrent requests.

| Variable | Default | Purpose |
|---|---|---|
| `SLIDEGEIST_DESCRIBER` | `local` | default backend |
| `SLIDEGEIST_LLAMACPP_URL` | `http://127.0.0.1:8081` | multimodal server |
| `SLIDEGEIST_LLAMACPP_API_KEY` | – | bearer key for an authenticated gateway |
| `SLIDEGEIST_LLAMACPP_MODEL` | first advertised model | model id |
| `SLIDEGEIST_LLAMACPP_FALLBACK_MODEL` | – | non-speculative alias after repeated failures |
| `SLIDEGEIST_LLAMACPP_ATTEMPTS` | `3` | attempts before the fallback |
| `SLIDEGEIST_LLAMACPP_BUSY_WAIT` | `600` | seconds per frame to wait out HTTP 429/503, following `Retry-After` within 1–60 s |
| `SLIDEGEIST_LLAMACPP_MAX_IMAGE_DIMENSION` | `1024` | longest image edge sent |
| `SLIDEGEIST_LLAMACPP_MAX_TOKENS` | `1024` | response limit (at least 256) |
| `OPENROUTER_API_KEY`, `SLIDEGEIST_OPENROUTER_API_KEY` | – | OpenRouter key; the second wins |
| `SLIDEGEIST_OPENROUTER_URL` | `https://openrouter.ai/api` | gateway override |
| `SLIDEGEIST_OPENROUTER_MODEL` | `google/gemma-4-26b-a4b-it` | vision model |
| `SLIDEGEIST_DESCRIBE_CONCURRENCY` | `8` | parallel remote requests |

Measurements behind the defaults, on handwritten physics lectures:

| Observation | Gemma 4 26B (OpenRouter) | Qwen 3.6 27B (local) |
|---|---|---|
| teaching pages of a 40-frame lecture classified `NON-SLIDE` | 36–38 | 0 |
| tokens to encode a 1024 px slide | about 320 | about 5,770 |

Gemma reads handwritten notation well, but the frames are Goodnotes
screenshots with a macOS menu bar and a sharing banner, and a `NON-SLIDE`
verdict removes the frame. Gemma is therefore opt-in. Cheaper models (Ministral
3B, Mistral Small, Qwen3-VL-8B, Gemini 2.5 Flash-Lite, GPT-5-mini) misread `r₉₀`
as `Γ₉₀`. On audio, Voxtral turned "Boltzmann" into another word in 5 of 10
occurrences where local Whisper was right in all 10.

## Downloads

Opencast URLs (`/play/<id>`, `/portal/watch/<id>`, `/paella/ui/watch.html?id=<id>`)
are fetched directly with ffmpeg, without re-encoding, from the progressive MP4
listed by the events or the search API. An SSO session is read from
`SLIDEGEIST_OPENCAST_SESSION` (default `~/.config/helpy/tube_session.json`,
`{"cookies": {"<host>": [{"name": ..., "value": ...}]}}`). Other URLs go
through `yt-dlp`, with `--cookies-from-browser` passed on.

Use Slidegeist only for recordings you have the right to download and process.

## Development

```bash
go vet ./...
go test ./...      # synthetic-video tests need ffmpeg
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT, see [LICENSE](LICENSE). The image routines in `internal/vision` are
adapted from OpenCV under the Apache License 2.0
([thirdparty/LICENSE.opencv](thirdparty/LICENSE.opencv)). Release binaries
contain the Go runtime under Go's BSD licence, shipped as `LICENSE.go`.
