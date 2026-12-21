# Slidegeist

Go command-line tool that extracts slides, transcripts, OCR and slide
descriptions from lecture videos. No third-party Go modules: external work
goes to `ffmpeg`/`ffprobe`, `tesseract`, `yt-dlp` and two OpenAI-compatible
HTTP services. Read README.md for behaviour and configuration and
CONTRIBUTING.md for layout and checks.

```bash
go vet ./... && go test ./...
go build -o slidegeist ./cmd/slidegeist
```

Output files (`slides.md`, `transcript.json`, `transition_detection.json`) are
read by the course archive. Keep their layout, key order and float text
(`internal/jsonx`) stable; a change needs a reason in the pull request.
