package app

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/krystophny/slidegeist/internal/synth"
)

func TestResumePrefersDetectorTimestampsOverMarkdown(t *testing.T) {
	dir := t.TempDir()
	images := writeImages(t, dir, 3)
	os.WriteFile(filepath.Join(dir, "transition_detection.json"),
		[]byte(`{"timestamps": [10.25, 20.75], "state_filter_video_end": 31.5}`), 0o644)
	os.WriteFile(filepath.Join(dir, "slides.md"), []byte("<a name=\"slide_001\"></a>\n**Time:** 00:00 - 00:10\n"), 0o644)
	slides := LoadSlides(dir, "")
	want := []Slide{{1, 0, 10.25, images[0]}, {2, 10.25, 20.75, images[1]}, {3, 20.75, 31.5, images[2]}}
	if fmt.Sprint(slides) != fmt.Sprint(want) {
		t.Fatalf("slides = %v", slides)
	}
}

func TestResumeRejectsNonIncreasingDetectorTimestamps(t *testing.T) {
	dir := t.TempDir()
	writeImages(t, dir, 2)
	os.WriteFile(filepath.Join(dir, "transition_detection.json"), []byte(`{"timestamps": [40.0], "state_filter_video_end": 30.0}`), 0o644)
	os.WriteFile(filepath.Join(dir, "slides.md"), []byte("<a name=\"slide_002\"></a>\n**Time:** 00:12 - 00:30\n"), 0o644)
	slides := LoadSlides(dir, "")
	if slides[1].Start != 12 || slides[1].End != 30 || slides[0].End != 0 {
		t.Fatalf("slides = %v", slides)
	}
}

func TestFilteredCheckpointAcceptsRejectedGaps(t *testing.T) {
	dir := t.TempDir()
	images := writeImages(t, dir, 3)
	os.Rename(images[1], images[1]+".non-slide")
	os.WriteFile(filepath.Join(dir, "transition_detection.json"), []byte(`{"timestamps": [20.0], "raw_timestamps": [10.0, 20.0],
		"rejected_states": [{"slide_id": "slide_002"}], "state_filter": "multimodal-instructional-content-v1"}`), 0o644)
	if !slidesMatchDiagnostics(dir) {
		t.Fatal("filtered checkpoint rejected")
	}
	os.Remove(images[2])
	if slidesMatchDiagnostics(dir) {
		t.Fatal("missing accepted image not noticed")
	}
}

func TestIncompleteSlideCleanupIsScopedToGeneratedStates(t *testing.T) {
	dir := t.TempDir()
	writeImages(t, dir, 2)
	keep := filepath.Join(dir, "slides", "notes.txt")
	os.WriteFile(keep, []byte("x"), 0o644)
	os.WriteFile(filepath.Join(dir, "slides", "slide_003.jpg.non-slide"), []byte("x"), 0o644)
	discardIncompleteSlides(dir)
	entries, _ := os.ReadDir(filepath.Join(dir, "slides"))
	if len(entries) != 1 || entries[0].Name() != "notes.txt" {
		t.Fatalf("left %v", entries)
	}
}

type stubTranscriber struct {
	calls int
	err   error
}

func (s *stubTranscriber) Name() string     { return "stub" }
func (s *stubTranscriber) Provider() string { return "voxtral" }
func (s *stubTranscriber) Model() string    { return "stub-model" }
func (s *stubTranscriber) Transcribe(string) (string, []Segment, error) {
	s.calls++
	if s.err != nil {
		return "", nil, s.err
	}
	return "en", []Segment{{Start: 0.5, End: 2, Text: "welcome", Words: []Word{}},
		{Start: 4, End: 5, Text: "second page", Words: []Word{}},
		{Start: 9, End: 10, Text: "last page", Words: []Word{}}}, nil
}

func syntheticLecture(t *testing.T) string {
	t.Helper()
	requireFFmpeg(t)
	video := filepath.Join(t.TempDir(), "lecture.avi")
	if err := synth.Write(video, synth.Options{Transitions: []float64{3.5, 7.5}, Duration: 11, FPS: 10}); err != nil {
		t.Fatal(err)
	}
	return video
}

func baseOptions(video, out string, tr *stubTranscriber, d *fakeDescriber) Options {
	return Options{Video: video, OutputDir: out, SceneThreshold: 0.025, MinSceneLen: 0.75, StartOffset: 0,
		ImageFormat: "jpg", NoOCR: true,
		NewTranscriber: func() (Transcriber, error) { return tr, nil },
		NewDescriber:   func() (Describer, error) { return d, nil }}
}

func TestProcessEndToEndFiltersNonSlidesAndResumes(t *testing.T) {
	video := syntheticLecture(t)
	out := filepath.Join(t.TempDir(), "out")
	tr := &stubTranscriber{}
	d := &fakeDescriber{local: true, reply: func(path string) string {
		if stem(path) == "slide_002" {
			return description("NON-SLIDE")
		}
		return description("SLIDE")
	}}
	result, err := Process(context.Background(), baseOptions(video, out, tr, d))
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Slides) != 2 || result.Slides[0].End < 7 || result.Slides[0].End > 8 {
		t.Fatalf("slides = %+v", result.Slides)
	}
	data, _ := os.ReadFile(filepath.Join(out, "slides.md"))
	md := string(data)
	for _, want := range []string{"**Transcription Model:** stub-model", "welcome second page", "last page", "<a name=\"slide_003\"></a>"} {
		if !strings.Contains(md, want) {
			t.Fatalf("slides.md lacks %q:\n%s", want, md)
		}
	}
	if strings.Contains(md, "slide_002") {
		t.Fatal("rejected state still exported")
	}
	if _, err := os.Stat(filepath.Join(out, "slides", "slide_002.jpg.non-slide")); err != nil {
		t.Fatal("rejected frame not kept aside")
	}
	transcript, err := LoadTranscript(filepath.Join(out, "transcript.json"))
	if err != nil || len(transcript) != 3 {
		t.Fatalf("transcript = %v, %v", transcript, err)
	}

	// A second run finds every stage complete and calls no backend.
	calls := len(d.calls)
	again, err := Process(context.Background(), baseOptions(video, out, tr, d))
	if err != nil {
		t.Fatal(err)
	}
	if tr.calls != 1 || len(d.calls) != calls || len(again.Slides) != 2 {
		t.Fatalf("resume repeated work: transcriber %d, describer %d->%d", tr.calls, calls, len(d.calls))
	}
	if math.Abs(again.Slides[1].Start-result.Slides[1].Start) > 1e-9 {
		t.Fatal("resumed timing differs")
	}
}

func TestTranscriptionFailureStopsBeforeDownstreamAndNeedsRetry(t *testing.T) {
	video := syntheticLecture(t)
	out := filepath.Join(t.TempDir(), "out")
	tr := &stubTranscriber{err: errors.New("capacity")}
	d := &fakeDescriber{local: true, reply: func(string) string { return description("SLIDE") }}
	if _, err := Process(context.Background(), baseOptions(video, out, tr, d)); err == nil || !strings.Contains(err.Error(), "capacity") {
		t.Fatalf("err = %v", err)
	}
	if len(d.calls) != 0 {
		t.Fatal("descriptions ran after a failed transcription")
	}
	if _, err := os.Stat(filepath.Join(out, ".transcription_failed")); err != nil {
		t.Fatal("failure marker missing")
	}
	tr.err = nil
	if _, err := Process(context.Background(), baseOptions(video, out, tr, d)); err == nil || !strings.Contains(err.Error(), "failed stages: transcription") {
		t.Fatalf("unretried failure must stay an error, got %v", err)
	}
	opt := baseOptions(video, out, tr, d)
	opt.RetryFailed = true
	if _, err := Process(context.Background(), opt); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(out, ".transcription_failed")); err == nil {
		t.Fatal("failure marker survived a successful retry")
	}
}

func TestPartialDescriptionsRemainResumable(t *testing.T) {
	video := syntheticLecture(t)
	out := filepath.Join(t.TempDir(), "out")
	tr := &stubTranscriber{}
	fail := true
	d := &fakeDescriber{local: true, reply: func(path string) string {
		if fail && stem(path) == "slide_003" {
			return "1. TITLE\ncut off"
		}
		return description("SLIDE")
	}}
	if _, err := Process(context.Background(), baseOptions(video, out, tr, d)); err == nil {
		t.Fatal("incomplete classification was accepted")
	}
	if completedStages(out).description {
		t.Fatal("partial descriptions reported complete")
	}
	fail = false
	opt := baseOptions(video, out, tr, d)
	opt.RetryFailed = true
	before := len(d.calls)
	if _, err := Process(context.Background(), opt); err != nil {
		t.Fatal(err)
	}
	if got := d.calls[before:]; len(got) != 1 || !strings.HasPrefix(got[0], "slide_003") {
		t.Fatalf("retry described %v, want only slide_003", got)
	}
	if !completedStages(out).description {
		t.Fatal("stage not complete after retry")
	}
}
