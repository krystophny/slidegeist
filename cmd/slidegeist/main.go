// Command slidegeist extracts slides and timestamped transcripts from
// lecture videos.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/signal"
	"path/filepath"
	"runtime/debug"
	"strings"
	"time"

	"github.com/krystophny/slidegeist/internal/app"
	"github.com/krystophny/slidegeist/internal/media"
)

const usage = `Usage:
  slidegeist [process] <video-or-url> [options]   slides, transcript, OCR and descriptions
  slidegeist slides <video-or-url> [options]      everything except transcription
  slidegeist --version

Options:
  --out DIR                 output directory (default: video name)
  --scene-threshold NUM     sensitivity bias 0-1, lower is more sensitive (default 0.025);
                            it never sets a slide count
  --min-scene-len SEC       minimum separation of transitions (default 0.75)
  --start-offset SEC        skip the first seconds of the recording (default 3)
  --format jpg|png          slide image format (default jpg)
  --cookies-from-browser B  browser cookies for yt-dlp downloads
  --source-url URL          source recorded in the deck header (default: the input URL)
  --split                   write index.md and one slide_NNN.md per slide
  -v, --verbose             debug logging

Process options:
  --transcriber whisper|voxtral   (default whisper, or $SLIDEGEIST_TRANSCRIBER)
  --model ID                      transcription model id
  --describer local|openrouter    (default local, or $SLIDEGEIST_DESCRIBER)
  --cloud                         Voxtral for audio and OpenRouter for slides
  --diarize auto|provider|off     speaker labels from the transcriber (default auto,
                                  or $SLIDEGEIST_DIARIZE)
  --no-diarize                    same as --diarize off
  --retry-failed                  retry stages that failed earlier
  --force-redo-ai                 regenerate every slide description
`

// version reports the release tag, or the commit for a build from a checkout.
func version() string {
	info, ok := debug.ReadBuildInfo()
	if !ok {
		return "unknown"
	}
	rev, dirty := "", false
	for _, s := range info.Settings {
		switch s.Key {
		case "vcs.revision":
			rev = s.Value
		case "vcs.modified":
			dirty = s.Value == "true"
		}
	}
	if rev == "" {
		return info.Main.Version
	}
	if dirty {
		rev += "-dirty"
	}
	return rev
}

func main() {
	if err := run(os.Args[1:], os.Stdout); err != nil {
		slog.Error(err.Error())
		os.Exit(1)
	}
}

func run(args []string, stdout io.Writer) error {
	command := "process"
	if len(args) > 0 {
		switch args[0] {
		case "process", "slides":
			command, args = args[0], args[1:]
		case "--version", "-version":
			fmt.Fprintln(stdout, "slidegeist", version())
			return nil
		case "-h", "--help", "-help":
			fmt.Fprint(stdout, usage)
			return nil
		}
	}

	fs := flag.NewFlagSet("slidegeist", flag.ContinueOnError)
	fs.Usage = func() { fmt.Fprint(os.Stderr, usage) }
	out := fs.String("out", "", "")
	threshold := fs.Float64("scene-threshold", app.DefaultSceneThreshold, "")
	minScene := fs.Float64("min-scene-len", app.DefaultMinSceneLen, "")
	startOffset := fs.Float64("start-offset", app.DefaultStartOffset, "")
	format := fs.String("format", app.DefaultImageFormat, "")
	browser := fs.String("cookies-from-browser", "", "")
	sourceURL := fs.String("source-url", "", "")
	split := fs.Bool("split", false, "")
	verbose := fs.Bool("verbose", false, "")
	fs.BoolVar(verbose, "v", false, "")
	transcriber := fs.String("transcriber", envOr("SLIDEGEIST_TRANSCRIBER", app.DefaultTranscriber), "")
	model := fs.String("model", "", "")
	describer := fs.String("describer", envOr("SLIDEGEIST_DESCRIBER", app.DefaultDescriber), "")
	cloud := fs.Bool("cloud", false, "")
	diarize := fs.String("diarize", "", "")
	noDiarize := fs.Bool("no-diarize", false, "")
	retry := fs.Bool("retry-failed", false, "")
	force := fs.Bool("force-redo-ai", false, "")

	// Options may follow the positional input, as with the former CLI.
	var positional []string
	for {
		if err := fs.Parse(args); err != nil {
			return err
		}
		if fs.NArg() == 0 {
			break
		}
		positional = append(positional, fs.Arg(0))
		args = fs.Args()[1:]
	}
	if len(positional) != 1 {
		fs.Usage()
		return errors.New("expected exactly one video file or URL")
	}
	input := positional[0]

	level := slog.LevelInfo
	if *verbose {
		level = slog.LevelDebug
	}
	slog.SetDefault(slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: level,
		ReplaceAttr: func(_ []string, a slog.Attr) slog.Attr {
			if a.Key == slog.TimeKey {
				a.Value = slog.StringValue(a.Value.Time().Format(time.TimeOnly))
			}
			return a
		}})))

	if !media.Available() {
		return errors.New("ffmpeg and ffprobe must be on PATH (macOS: brew install ffmpeg, Debian: apt install ffmpeg)")
	}
	if *threshold < 0 || *threshold > 1 {
		return fmt.Errorf("invalid scene threshold %g: it must lie in [0, 1]; lower is more sensitive", *threshold)
	}
	if *format != "jpg" && *format != "png" {
		return fmt.Errorf("invalid format %q: use jpg or png", *format)
	}

	// --cloud is the single switch for "this run may leave the machine";
	// explicit per-stage choices still win.
	if *cloud {
		if *transcriber == app.DefaultTranscriber {
			*transcriber = "voxtral"
		}
		if *describer == app.DefaultDescriber {
			*describer = "openrouter"
		}
	}
	if command == "process" {
		// Fail before a long download, not after it.
		if *describer == "openrouter" && app.OpenRouterAPIKey() == "" {
			return errors.New("OPENROUTER_API_KEY is not set; export it, or drop --cloud to describe slides with the local llama.cpp server")
		}
		if *transcriber == "voxtral" && app.MistralAPIKey() == "" {
			return errors.New("MISTRAL_API_KEY is not set; export it, or drop --cloud to transcribe with the local Whisper server")
		}
	}
	mode := *diarize
	if *noDiarize {
		mode = "off"
	}
	if mode == "" {
		mode = strings.ToLower(strings.TrimSpace(envOr("SLIDEGEIST_DIARIZE", "auto")))
		if mode == "" {
			mode = "auto"
		}
	}
	switch mode {
	case "auto", "provider", "off":
	default:
		return fmt.Errorf("diarization mode %q is not one of auto, provider, off", mode)
	}

	fmt.Fprintln(stdout, "Slidegeist is provided for educational and research purposes only. Users must "+
		"ensure they have the legal right to access, download, or process any video they use with it.")

	outputDir := *out
	video := input
	if app.IsURL(input) {
		if outputDir == "" {
			name, err := app.OutputName(input, *browser)
			if err != nil {
				return err
			}
			outputDir = name
		}
		path, err := app.Download(input, outputDir, *browser)
		if err != nil {
			return err
		}
		video = path
	} else if outputDir == "" {
		outputDir = strings.TrimSuffix(filepath.Base(input), filepath.Ext(input))
	}
	if abs, err := filepath.Abs(outputDir); err == nil {
		outputDir = abs
	}
	source := *sourceURL
	if source == "" && (strings.HasPrefix(input, "http://") || strings.HasPrefix(input, "https://")) {
		source = input
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	result, err := app.Process(ctx, app.Options{
		Video: video, OutputDir: outputDir, SourceURL: source,
		SceneThreshold: *threshold, MinSceneLen: *minScene, StartOffset: *startOffset,
		ImageFormat: *format, Split: *split, SlidesOnly: command == "slides",
		RetryFailed: *retry, ForceRedoAI: *force,
		Transcriber: *transcriber, Model: *model, Speakers: mode != "off", Describer: *describer,
	})
	if err != nil {
		return fmt.Errorf("processing failed: %w", err)
	}
	fmt.Fprintf(stdout, "Processing complete: %d slides\n  Markdown:   %s\n  Output dir: %s\n",
		len(result.Slides), result.Markdown, result.OutputDir)
	return nil
}

func envOr(name, fallback string) string {
	if v := os.Getenv(name); v != "" {
		return v
	}
	return fallback
}
