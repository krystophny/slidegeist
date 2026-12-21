package app

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/krystophny/slidegeist/internal/detect"
	"github.com/krystophny/slidegeist/internal/jsonx"
	"github.com/krystophny/slidegeist/internal/media"
)

// Options configure a processing run.
type Options struct {
	Video, OutputDir, SourceURL string
	SceneThreshold              float64
	MinSceneLen, StartOffset    float64
	ImageFormat                 string
	Split, SlidesOnly           bool
	RetryFailed, ForceRedoAI    bool
	Transcriber                 string
	Model                       string
	// Speakers asks the transcriber for its own speaker labels.
	Speakers  bool
	Describer string

	// Test hooks; nil selects the configured backends.
	NewTranscriber func() (Transcriber, error)
	NewDescriber   func() (Describer, error)
	OCR            *OCR
	NoOCR          bool
}

// Result lists what a run produced.
type Result struct {
	OutputDir string
	Slides    []Slide
	Markdown  string
}

var imageExt = map[string]bool{".jpg": true, ".jpeg": true, ".png": true}

func slideImages(dir string) []string {
	entries, err := os.ReadDir(filepath.Join(dir, "slides"))
	if err != nil {
		return nil
	}
	var out []string
	for _, e := range entries {
		if imageExt[strings.ToLower(filepath.Ext(e.Name()))] {
			out = append(out, filepath.Join(dir, "slides", e.Name()))
		}
	}
	sort.Strings(out)
	return out
}

var slideStem = regexp.MustCompile(`^slide_(\d+)$`)

func stemIndex(path string) (int, bool) {
	m := slideStem.FindStringSubmatch(stem(path))
	if m == nil {
		return 0, false
	}
	n, _ := strconv.Atoi(m[1])
	return n, true
}

// slidesMatchDiagnostics checks that the extracted images are exactly the
// states the detector found, minus any rejected by the classifier.
func slidesMatchDiagnostics(dir string) bool {
	images := slideImages(dir)
	if len(images) == 0 {
		return false
	}
	actual := map[int]bool{}
	for _, p := range images {
		n, ok := stemIndex(p)
		if !ok {
			return false
		}
		actual[n] = true
	}
	diag, err := jsonx.ReadObject(filepath.Join(dir, "transition_detection.json"))
	if errors.Is(err, os.ErrNotExist) {
		return true
	}
	if err != nil {
		return false
	}
	var timestamps []float64
	if ok, err := diag.Get("timestamps", &timestamps); !ok || err != nil {
		return false
	}
	expected := map[int]bool{}
	var filter string
	diag.Get("state_filter", &filter)
	if filter == StateFilter {
		var raw []float64
		var states []map[string]any
		if ok, err := diag.Get("raw_timestamps", &raw); !ok || err != nil {
			return false
		}
		if ok, err := diag.Get("rejected_states", &states); !ok || err != nil {
			return false
		}
		rejected := map[int]bool{}
		for _, s := range states {
			id, _ := s["slide_id"].(string)
			m := slideStem.FindStringSubmatch(id)
			if m == nil {
				return false
			}
			n, _ := strconv.Atoi(m[1])
			rejected[n] = true
		}
		for i := 1; i <= len(raw)+1; i++ {
			if !rejected[i] {
				expected[i] = true
			}
		}
		if len(expected) != len(timestamps)+1 {
			return false
		}
	} else {
		for i := 1; i <= len(timestamps)+1; i++ {
			expected[i] = true
		}
	}
	if len(actual) != len(expected) {
		return false
	}
	for k := range expected {
		if !actual[k] {
			return false
		}
	}
	return true
}

var generatedSlide = regexp.MustCompile(`(?i)^slide_\d+\.(?:jpe?g|png)(?:\.non-slide)?$`)

func discardIncompleteSlides(dir string) {
	entries, _ := os.ReadDir(filepath.Join(dir, "slides"))
	for _, e := range entries {
		if generatedSlide.MatchString(e.Name()) {
			os.Remove(filepath.Join(dir, "slides", e.Name()))
		}
	}
}

var (
	yamlTiming     = regexp.MustCompile(`(?s)id:\s*(\S+).*?time_start:\s*([\d.]+).*?time_end:\s*([\d.]+)`)
	combinedTiming = regexp.MustCompile(`(?s)<a name="(slide_\d+)"></a>.*?\*\*Time:\*\*\s*(\d+):(\d+)\s*-\s*(\d+):(\d+)`)
)

// LoadSlides reconstructs slide timing for existing images, preferring the
// exact detector boundaries over the rounded times shown in markdown.
func LoadSlides(dir, video string) []Slide {
	images := slideImages(dir)
	if len(images) == 0 {
		return nil
	}
	timing := map[string][2]float64{}
	markdown := filepath.Join(dir, "slides.md")
	if _, err := os.Stat(markdown); err != nil {
		markdown = filepath.Join(dir, "index.md")
	}
	if data, err := os.ReadFile(markdown); err == nil {
		content := string(data)
		if filepath.Base(markdown) == "index.md" {
			// Split output keeps each slide's timing in its own file.
			files, _ := filepath.Glob(filepath.Join(dir, "slide_*.md"))
			sort.Strings(files)
			for _, f := range files {
				if part, err := os.ReadFile(f); err == nil {
					content += "\n" + string(part)
				}
			}
		}
		for _, m := range yamlTiming.FindAllStringSubmatch(content, -1) {
			a, _ := strconv.ParseFloat(m[2], 64)
			b, _ := strconv.ParseFloat(m[3], 64)
			timing[m[1]] = [2]float64{a, b}
		}
		for _, m := range combinedTiming.FindAllStringSubmatch(content, -1) {
			v := make([]float64, 4)
			for i := range v {
				n, _ := strconv.Atoi(m[i+2])
				v[i] = float64(n)
			}
			timing[m[1]] = [2]float64{v[0]*60 + v[1], v[2]*60 + v[3]}
		}
	}
	index := func(p string, position int) int {
		if n, ok := stemIndex(p); ok {
			return n
		}
		return position
	}
	if diag, err := jsonx.ReadObject(filepath.Join(dir, "transition_detection.json")); err == nil {
		var timestamps []float64
		if ok, err := diag.Get("timestamps", &timestamps); ok && err == nil && len(timestamps) == len(images)-1 {
			var end *float64
			diag.Get("state_filter_video_end", &end)
			if end == nil && video != "" {
				if d, err := media.Duration(video); err == nil {
					end = &d
				}
			}
			if end == nil {
				if t, ok := timing[stem(images[len(images)-1])]; ok {
					end = &t[1]
				}
			}
			if end != nil && !math.IsInf(*end, 0) && !math.IsNaN(*end) {
				bounds := append(append([]float64{0}, timestamps...), *end)
				valid := true
				for i := 1; i < len(bounds); i++ {
					if math.IsInf(bounds[i], 0) || math.IsNaN(bounds[i]) || bounds[i-1] >= bounds[i] {
						valid = false
					}
				}
				if valid {
					out := make([]Slide, len(images))
					for i, p := range images {
						out[i] = Slide{Index: index(p, i+1), Start: bounds[i], End: bounds[i+1], Path: p}
					}
					return out
				}
			}
		}
	}
	out := make([]Slide, len(images))
	for i, p := range images {
		t := timing[stem(p)]
		out[i] = Slide{Index: index(p, i+1), Start: t[0], End: t[1], Path: p}
	}
	return out
}

type stages struct{ slides, transcription, ocr, description bool }

func completedStages(dir string) stages {
	var st stages
	st.slides = slidesMatchDiagnostics(dir)
	if data, err := jsonx.ReadObject(filepath.Join(dir, "transcript.json")); err == nil {
		var segments []any
		if ok, err := data.Get("segments", &segments); ok && err == nil {
			st.transcription = len(segments) > 0
		}
	}
	markdown := filepath.Join(dir, "slides.md")
	if _, err := os.Stat(markdown); err != nil {
		markdown = filepath.Join(dir, "index.md")
	}
	data, err := os.ReadFile(markdown)
	if err != nil {
		return st
	}
	content := string(data)
	if strings.Contains(content, "### Transcript") {
		lines := strings.Split(content, "\n")
		found := false
		for i, line := range lines {
			if strings.TrimSpace(line) != "### Transcript" {
				continue
			}
			for j := i + 1; j < min(i+10, len(lines)); j++ {
				next := strings.TrimSpace(lines[j])
				if strings.HasPrefix(next, "#") || next == "---" {
					break
				}
				if next != "" {
					found = true
					break
				}
			}
			if found {
				break
			}
		}
		st.transcription = found
	}
	st.ocr = strings.Contains(content, "OCR Text")
	// A partial run is resumable, not complete: every slide needs a
	// classified description.
	slides := LoadSlides(dir, "")
	parsed := parseMarkdown(markdown)
	actual := map[string]bool{}
	for _, s := range slides {
		actual[s.ID()] = true
	}
	complete := len(actual) > 0 && len(parsed) == len(actual)
	for id, c := range parsed {
		if !actual[id] || !IsSlideDescription(c.AIDescription) {
			complete = false
		}
	}
	st.description = complete
	if !st.slides {
		st.ocr, st.description = false, false
	}
	return st
}

var failureStages = []string{"transcription", "ocr", "ai_description"}

func failurePath(dir, stage string) string { return filepath.Join(dir, "."+stage+"_failed") }

func failed(dir, stage string) bool {
	_, err := os.Stat(failurePath(dir, stage))
	return err == nil
}

func markFailed(dir, stage, message string) {
	if err := os.WriteFile(failurePath(dir, stage), []byte(message), 0o644); err == nil {
		slog.Info(fmt.Sprintf("Marked %s as failed: %s", stage, failurePath(dir, stage)))
	}
}

func clearFailure(dir, stage string) { os.Remove(failurePath(dir, stage)) }

func findVideo(dir string) string {
	entries, _ := os.ReadDir(dir)
	for _, e := range entries {
		switch strings.ToLower(filepath.Ext(e.Name())) {
		case ".mp4", ".mkv", ".webm", ".avi", ".mov":
			return filepath.Join(dir, e.Name())
		}
	}
	return ""
}

func banner(title string) {
	slog.Info(strings.Repeat("=", 60))
	slog.Info(title)
	slog.Info(strings.Repeat("=", 60))
}

// ExtractSlides writes one image per detected state, taken at 80 % of the
// state (the midpoint for states under 2 s) so neither neighbouring
// transition is captured.
func ExtractSlides(video string, transitions []float64, dir, format string) ([]Slide, error) {
	if !sort.Float64sAreSorted(transitions) {
		return nil, errors.New("scene timestamps must be sorted")
	}
	slidesDir := filepath.Join(dir, "slides")
	if err := os.MkdirAll(slidesDir, 0o755); err != nil {
		return nil, err
	}
	duration, err := media.Duration(video)
	if err != nil {
		return nil, err
	}
	bounds := append(append([]float64{0}, transitions...), duration)
	total := len(bounds) - 1
	width := max(3, len(strconv.Itoa(total)))
	slog.Info(fmt.Sprintf("Extracting %d slides", total))
	var out []Slide
	for i := 0; i < total; i++ {
		start, end := bounds[i], bounds[i+1]
		length := end - start
		if length < 0.01 {
			return nil, fmt.Errorf("state at %.3fs is shorter than 10 ms", start)
		}
		at := start + 0.8*length
		if length < 2 {
			at = start + length/2
		}
		at = min(max(at, 0), max(duration-0.1, 0))
		path := filepath.Join(slidesDir, fmt.Sprintf("slide_%0*d.%s", width, i+1, format))
		if err := media.ExtractFrame(video, at, path, format); err != nil {
			return nil, err
		}
		out = append(out, Slide{Index: i + 1, Start: start, End: end, Path: path})
	}
	slog.Info(fmt.Sprintf("Extracted %d slides to %s", len(out), slidesDir))
	return out, nil
}

// Process runs every stage that is not complete yet. Each stage leaves a
// checkpoint, so an interrupted run resumes where it stopped.
func Process(ctx context.Context, opt Options) (*Result, error) {
	if _, err := os.Stat(opt.Video); err != nil {
		return nil, fmt.Errorf("video file not found: %s", opt.Video)
	}
	dir := opt.OutputDir
	slog.Info("Processing video: " + opt.Video)
	slog.Info("Output directory: " + dir)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	done := completedStages(dir)
	fail := map[string]bool{}
	for _, stage := range failureStages {
		fail[stage] = failed(dir, stage)
	}
	for stage, complete := range map[string]bool{"transcription": done.transcription, "ocr": done.ocr, "ai_description": done.description} {
		if complete && fail[stage] {
			clearFailure(dir, stage)
			fail[stage] = false
		}
	}
	banner("STAGE DETECTION")
	slog.Info(fmt.Sprintf("Slides extracted: %v, transcription: %v, OCR: %v, AI descriptions: %v",
		done.slides, done.transcription, done.ocr, done.description))
	for _, stage := range failureStages {
		if fail[stage] {
			slog.Warn(stage + " failed previously")
		}
	}
	if fail["transcription"] || fail["ocr"] || fail["ai_description"] {
		if opt.RetryFailed {
			slog.Info("--retry-failed enabled: will retry failed stages")
		} else {
			slog.Info("Use --retry-failed to retry failed stages")
		}
	}

	video := opt.Video
	if done.slides {
		if existing := findVideo(dir); existing != "" {
			video = existing
			slog.Info("Using existing video: " + video)
		}
	}
	markdown := filepath.Join(dir, "slides.md")
	if opt.Split {
		markdown = filepath.Join(dir, "index.md")
	}
	result := &Result{OutputDir: dir, Markdown: markdown}
	ocr := opt.OCR
	if ocr == nil && !opt.NoOCR {
		ocr = NewOCR()
	}
	model := opt.Model
	exportOpt := func() ExportOptions {
		return ExportOptions{Video: video, SourceURL: opt.SourceURL, Model: model, Split: opt.Split}
	}

	var slides []Slide
	if done.slides {
		banner("STEP 1: Loading existing slides")
		slides = LoadSlides(dir, video)
		slog.Info(fmt.Sprintf("Loaded %d existing slides", len(slides)))
	} else {
		banner("STEP 1: Scene Detection")
		dopt := detect.DefaultOptions()
		dopt.Threshold, dopt.MinSceneLen, dopt.StartOffset = opt.SceneThreshold, opt.MinSceneLen, opt.StartOffset
		analysis, err := detect.Analyze(ctx, video, dopt)
		if err != nil {
			return nil, err
		}
		analysisTimes := analysis.TimestampsOf()
		duration, err := media.Duration(video)
		if err != nil {
			return nil, err
		}
		// A state shorter than 10 ms cannot hold a slide. Dropping its
		// transition here keeps diagnostics and image numbering in step,
		// which the resume check relies on.
		var transitions []float64
		analysis.Timestamps = analysis.Timestamps[:0:0]
		previous := 0.0
		for _, t := range analysisTimes {
			if t-previous < 0.01 || duration-t < 0.01 {
				slog.Warn(fmt.Sprintf("Dropping transition at %.3fs: the state it bounds is shorter than 10 ms", t))
				continue
			}
			transitions = append(transitions, t)
			analysis.Timestamps = append(analysis.Timestamps, jsonx.Float(t))
			previous = t
		}
		if err := jsonx.WriteFile(filepath.Join(dir, "transition_detection.json"), analysis); err != nil {
			return nil, err
		}
		if len(transitions) == 0 {
			slog.Warn("No scene changes detected. Extracting single slide.")
		}
		banner("STEP 2: Slide Extraction")
		if len(slideImages(dir)) > 0 {
			slog.Warn("Discarding incomplete generated slide checkpoint")
			discardIncompleteSlides(dir)
		}
		if slides, err = ExtractSlides(video, transitions, dir, opt.ImageFormat); err != nil {
			return nil, err
		}
		slog.Info("Saving slides markdown checkpoint")
		if err := Export(slides, nil, markdown, exportOpt()); err != nil {
			return nil, err
		}
	}
	result.Slides = slides

	var segments []Segment
	if done.transcription {
		var err error
		if segments, err = LoadTranscript(filepath.Join(dir, "transcript.json")); err != nil {
			return nil, err
		}
	}
	skipTranscription := opt.SlidesOnly || done.transcription || (fail["transcription"] && !opt.RetryFailed)
	if !skipTranscription {
		banner("STEP 3: Audio Transcription")
		newT := opt.NewTranscriber
		if newT == nil {
			newT = func() (Transcriber, error) { return NewTranscriber(opt.Transcriber, opt.Model, opt.Speakers) }
		}
		transcriber, err := newT()
		if err != nil {
			return nil, err
		}
		model = transcriber.Model()
		slog.Info("Using " + transcriber.Name() + " for transcription")
		language, segs, err := transcriber.Transcribe(video)
		if err != nil {
			message := fmt.Sprintf("Transcription failed: %v\n\nTo fix:\n", err)
			if transcriber.Provider() == "voxtral" {
				message += "1. Check MISTRAL_API_KEY is set and valid\n2. Or transcribe with the local Whisper server (--transcriber whisper)\n"
			} else {
				message += "1. Start a Whisper-compatible server at " + whisperURL() + "\n" +
					"2. Verify the service accepts POST /v1/audio/transcriptions\n"
			}
			slog.Error(message)
			markFailed(dir, "transcription", message)
			return nil, errors.New(message)
		}
		segments = segs
		if segments == nil {
			segments = []Segment{}
		}
		file := TranscriptFile{Schema: TranscriptSchema, Provider: transcriber.Provider(), Model: transcriber.Model(),
			Language: language, Segments: segments}
		speakers := map[string]bool{}
		for _, s := range segments {
			if s.Speaker != "" {
				speakers[s.Speaker] = true
			}
		}
		if len(speakers) > 0 {
			list := make([]string, 0, len(speakers))
			for s := range speakers {
				list = append(list, s)
			}
			sort.Strings(list)
			file.Diarization = &Diarization{Provider: transcriber.Provider(), Model: transcriber.Model(), Speakers: list, Turns: []any{}}
		}
		if err := jsonx.WriteFile(filepath.Join(dir, "transcript.json"), file); err != nil {
			return nil, err
		}
		clearFailure(dir, "transcription")
	} else if done.transcription {
		banner("STEP 3: Transcription already completed (skipping)")
	} else if fail["transcription"] {
		banner("STEP 3: Transcription failed previously (skipping)")
		if msg, err := os.ReadFile(failurePath(dir, "transcription")); err == nil {
			slog.Warn(string(msg))
		}
	}
	if model == "" {
		model = modelFromMarkdown(markdown)
	}

	transcribed := !skipTranscription && len(segments) > 0
	if len(slides) > 0 && !done.ocr {
		banner("STEP 4: OCR Text Extraction")
		o := exportOpt()
		o.OCR = ocr
		if err := Export(slides, segments, markdown, o); err != nil {
			return nil, err
		}
	} else if transcribed && len(slides) > 0 {
		banner("STEP 4: Updating markdown with transcript")
		if err := Export(slides, segments, markdown, exportOpt()); err != nil {
			return nil, err
		}
	}

	skipAI := (done.description || fail["ai_description"]) && !opt.RetryFailed
	if len(slides) > 0 && !done.description && !skipAI {
		banner("STEP 5: AI Slide Descriptions")
		newD := opt.NewDescriber
		if newD == nil {
			newD = func() (Describer, error) { return NewDescriber(opt.Describer) }
		}
		err := func() error {
			describer, err := newD()
			if err != nil {
				return err
			}
			slog.Info("Using " + describer.Name() + " for AI descriptions")
			descriptions, err := RunDescriptions(slides, segments, describer, ocr, markdown, opt.ForceRedoAI)
			if err != nil {
				return err
			}
			filtered, err := FilterNonSlides(slides, descriptions, filepath.Join(dir, "transition_detection.json"))
			if err != nil {
				return err
			}
			slides = filtered
			result.Slides = slides
			o := exportOpt()
			o.Descriptions = descriptions
			return Export(slides, segments, markdown, o)
		}()
		if err != nil {
			message := fmt.Sprintf("AI description failed: %v\n\nTo fix:\n"+
				"1. Check that the multimodal server at %s is up and not overloaded\n"+
				"2. Verify POST /v1/chat/completions works for the configured model\n", err, LlamaCppURL())
			slog.Error(message)
			markFailed(dir, "ai_description", message)
			return nil, errors.New(message)
		}
		clearFailure(dir, "ai_description")
	} else if done.description {
		banner("STEP 5: AI descriptions already completed (skipping)")
	} else if fail["ai_description"] {
		banner("STEP 5: AI description failed previously (skipping)")
		if msg, err := os.ReadFile(failurePath(dir, "ai_description")); err == nil {
			slog.Warn(string(msg))
		}
	}

	banner("PROCESSING COMPLETE")
	slog.Info(fmt.Sprintf("%d slides; all outputs in %s", len(slides), dir))
	var remaining []string
	for _, stage := range failureStages {
		if failed(dir, stage) {
			remaining = append(remaining, stage)
		}
	}
	if len(remaining) > 0 {
		return nil, errors.New("processing incomplete; failed stages: " + strings.Join(remaining, ", "))
	}
	return result, nil
}

var modelLine = regexp.MustCompile(`(?m)^\*\*Transcription Model:\*\* (.*?)\s*$`)

// modelFromMarkdown keeps the header of a resumed run instead of blanking it.
func modelFromMarkdown(path string) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	if m := modelLine.FindStringSubmatch(string(data)); m != nil {
		return m[1]
	}
	return ""
}
