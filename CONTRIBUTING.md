# Contributing

Slidegeist is a Go module without third-party dependencies. Keep it that way:
use the standard library, and call external programs (ffmpeg, tesseract,
yt-dlp) or HTTP services instead of linking libraries.

## Setup

Go 1.26 or later and `ffmpeg`/`ffprobe` 6.1 or later on `PATH`.

```bash
git clone https://github.com/krystophny/slidegeist.git
cd slidegeist
go build -o slidegeist ./cmd/slidegeist
```

## Checks

```bash
gofmt -l .
go vet ./...
go test ./...
```

The detector tests write synthetic recordings with known transition times
(`internal/synth`) and require every transition within the stated tolerance.
A change to `internal/vision` or `internal/detect` must keep those tests and
the OpenCV reference values in `internal/vision/vision_test.go` passing. If it
changes detection on purpose, compare `transition_detection.json` on real
recordings before and after and describe the difference in the pull request.

## Layout

| Path | Content |
|---|---|
| `cmd/slidegeist` | command line |
| `internal/app` | pipeline stages, Markdown export, services, transcription |
| `internal/detect` | transition detector |
| `internal/vision` | image operations the detector needs |
| `internal/media` | ffmpeg and ffprobe calls |
| `internal/jsonx` | ordered JSON with Python-compatible float text |
| `internal/synth` | synthetic test recordings |
