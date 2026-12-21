package app

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"testing"
)

func TestSingleSpeakerTranscriptIsUnprefixed(t *testing.T) {
	segments := []Segment{
		{Start: 0, End: 1, Text: "Hello there", Speaker: "SPEAKER_00"},
		{Start: 1, End: 2, Text: "and welcome", Speaker: "SPEAKER_00"},
		{Start: 6, End: 7, Text: "outside the slide", Speaker: "SPEAKER_01"},
	}
	if got := transcriptText(segments, 0, 5); got != "Hello there and welcome" {
		t.Fatalf("got %q", got)
	}
}

func TestMultiSpeakerWindowPrefixesMergedRuns(t *testing.T) {
	segments := []Segment{
		{Start: 0, End: 1, Text: "What is the closure?", Speaker: "SPEAKER_01"},
		{Start: 1, End: 2, Text: "Good question.", Speaker: "SPEAKER_00"},
		{Start: 2, End: 3, Text: "It truncates the hierarchy.", Speaker: "SPEAKER_00"},
	}
	want := "**SPEAKER_01:** What is the closure?\n\n**SPEAKER_00:** Good question. It truncates the hierarchy."
	if got := transcriptText(segments, 0, 5); got != want {
		t.Fatalf("got %q", got)
	}
}

func TestCombinedExportLayoutAndMerge(t *testing.T) {
	dir := t.TempDir()
	images := writeImages(t, dir, 2)
	slides := []Slide{{1, 0, 61.5, images[0]}, {2, 61.5, 125, images[1]}}
	output := filepath.Join(dir, "slides.md")
	if err := Export(slides, nil, output, ExportOptions{Video: "/x/lecture.mp4", SourceURL: "https://example.org/v", Model: "m"}); err != nil {
		t.Fatal(err)
	}
	segments := []Segment{{Start: 1, End: 2, Text: "first"}, {Start: 70, End: 71, Text: "second"}}
	descriptions := map[string]string{"slide_002": description("SLIDE")}
	if err := Export(slides, segments, output, ExportOptions{Video: "/x/lecture.mp4", Model: "m", Descriptions: descriptions}); err != nil {
		t.Fatal(err)
	}
	data, _ := os.ReadFile(output)
	got := string(data)
	header, body, _ := strings.Cut(got, "**Processed:** ")
	if header != "# Lecture Slides\n\n**Video:** lecture.mp4  \n**Duration:** 02:05  \n**Transcription Model:** m  \n" {
		t.Fatalf("header = %q", header)
	}
	_, body, _ = strings.Cut(body, "\n")
	want := "\n---\n\n" +
		"<a name=\"slide_001\"></a>\n## Slide 1\n\n**Time:** 00:00 - 01:01\n\n" +
		"[![Slide](slides/slide_001.jpg)](slides/slide_001.jpg)\n\n### Transcript\n\nfirst\n\n---\n\n" +
		"<a name=\"slide_002\"></a>\n## Slide 2\n\n**Time:** 01:01 - 02:05\n\n" +
		"[![Slide](slides/slide_002.jpg)](slides/slide_002.jpg)\n\n### Transcript\n\nsecond\n\n" +
		"### AI Description (for reconstruction)\n\n" + description("SLIDE") + "\n\n---\n"
	if body != want {
		t.Fatalf("body =\n%q\nwant\n%q", body, want)
	}
	// A later export without new data keeps what the file already holds.
	if err := Export(slides, nil, output, ExportOptions{Video: "/x/lecture.mp4", Model: "m"}); err != nil {
		t.Fatal(err)
	}
	parsed := parseMarkdown(output)
	if parsed["slide_001"].Transcript != "first" || parsed["slide_002"].AIDescription != description("SLIDE") {
		t.Fatalf("merge lost content: %+v %+v", parsed["slide_001"], parsed["slide_002"])
	}
}

func TestCombinedCheckpointRepairRemovesDuplicateDescriptions(t *testing.T) {
	output := filepath.Join(t.TempDir(), "slides.md")
	os.WriteFile(output, []byte("<a name=\"slide_001\"></a>\n## Slide 1\n\n### OCR Text\n\nCONTENTS\n\n---\n\n"+
		"### AI Description (for reconstruction)\n\nFirst truncated response\n\n"+
		"### AI Description (for reconstruction)\n\nSecond truncated response\n\n"+
		"<a name=\"slide_002\"></a>\n## Slide 2\n\n### OCR Text\n\nKeep this slide\n\n---\n"), 0o644)
	if err := saveDescription(output, "slide_001", "0. FRAME TYPE\nSLIDE\n\n1. TITLE\nRecovered"); err != nil {
		t.Fatal(err)
	}
	data, _ := os.ReadFile(output)
	first, second, _ := strings.Cut(string(data), "<a name=\"slide_002\"></a>")
	if strings.Count(first, "### AI Description (for reconstruction)") != 1 || !strings.Contains(first, "Recovered") ||
		strings.Contains(first, "truncated response") || !strings.Contains(second, "Keep this slide") {
		t.Fatalf("repaired markdown:\n%s", data)
	}
	if i, j := strings.Index(first, "Recovered"), strings.Index(first, "---"); i > j {
		t.Fatal("description must sit before the slide separator")
	}
}

func TestSplitCheckpointIsParsedAndReplaced(t *testing.T) {
	dir := t.TempDir()
	images := writeImages(t, dir, 1)
	slides := []Slide{{1, 0, 12.5, images[0]}}
	index := filepath.Join(dir, "index.md")
	if err := Export(slides, []Segment{{Start: 1, End: 2, Text: "spoken"}}, index,
		ExportOptions{Video: "v.mp4", Split: true, Descriptions: map[string]string{"slide_001": "stale"}}); err != nil {
		t.Fatal(err)
	}
	data, _ := os.ReadFile(filepath.Join(dir, "slide_001.md"))
	if !strings.Contains(string(data), "time_start: 0.0\ntime_end: 12.5\n") {
		t.Fatalf("split frontmatter:\n%s", data)
	}
	if err := saveDescription(index, "slide_001", description("SLIDE")); err != nil {
		t.Fatal(err)
	}
	parsed := parseMarkdown(index)["slide_001"]
	if parsed.AIDescription != description("SLIDE") || parsed.Transcript != "spoken" {
		t.Fatalf("parsed = %+v", parsed)
	}
	if loaded := LoadSlides(dir, ""); len(loaded) != 1 || loaded[0].End != 12.5 {
		t.Fatalf("split timing not recovered: %+v", loaded)
	}
}

type fakeDescriber struct {
	local bool
	mu    sync.Mutex
	calls []string
	reply func(path string) string
}

func (f *fakeDescriber) Name() string { return "fake" }
func (f *fakeDescriber) Local() bool  { return f.local }
func (f *fakeDescriber) Describe(path, transcript, ocr string) (string, error) {
	f.mu.Lock()
	f.calls = append(f.calls, filepath.Base(path)+"|"+transcript+"|"+ocr)
	f.mu.Unlock()
	return f.reply(path), nil
}

func TestDescriptionsAreKeyedBySlideAndResumeSkipsCompleteOnes(t *testing.T) {
	t.Setenv("SLIDEGEIST_DESCRIBE_CONCURRENCY", "4")
	dir := t.TempDir()
	images := writeImages(t, dir, 6)
	var slides []Slide
	for i, p := range images {
		slides = append(slides, Slide{i + 1, float64(i) * 10, float64(i+1) * 10, p})
	}
	output := filepath.Join(dir, "slides.md")
	if err := Export(slides, nil, output, ExportOptions{Video: "v.mp4"}); err != nil {
		t.Fatal(err)
	}
	saveDescription(output, "slide_003", description("NON-SLIDE"))
	d := &fakeDescriber{reply: func(path string) string { return description("SLIDE") + "\n" + stem(path) }}
	got, err := RunDescriptions(slides, []Segment{{Start: 41, End: 42, Text: "about five"}}, d, nil, output, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(d.calls) != 5 {
		t.Fatalf("expected 5 calls, got %v", d.calls)
	}
	for _, s := range slides {
		if s.ID() == "slide_003" {
			if got[s.ID()] != description("NON-SLIDE") {
				t.Fatal("complete description was not reused")
			}
			continue
		}
		if !strings.HasSuffix(got[s.ID()], s.ID()) {
			t.Fatalf("%s got %q", s.ID(), got[s.ID()])
		}
	}
	sort.Strings(d.calls)
	if d.calls[3] != "slide_005.jpg|about five|" {
		t.Fatalf("transcript window not passed: %v", d.calls)
	}
	parsed := parseMarkdown(output)
	for _, s := range slides {
		if !IsCompleteFrameDescription(parsed[s.ID()].AIDescription) {
			t.Fatalf("%s not saved incrementally", s.ID())
		}
	}
}

func TestLocalDescriberIsNeverParallelised(t *testing.T) {
	t.Setenv("SLIDEGEIST_DESCRIBE_CONCURRENCY", "8")
	dir := t.TempDir()
	images := writeImages(t, dir, 4)
	var slides []Slide
	for i, p := range images {
		slides = append(slides, Slide{i + 1, float64(i), float64(i + 1), p})
	}
	var mu sync.Mutex
	active, peak := 0, 0
	d := &fakeDescriber{local: true, reply: func(string) string {
		mu.Lock()
		active++
		peak = max(peak, active)
		mu.Unlock()
		defer func() { mu.Lock(); active--; mu.Unlock() }()
		return description("SLIDE")
	}}
	if _, err := RunDescriptions(slides, nil, d, nil, "", false); err != nil {
		t.Fatal(err)
	}
	if peak != 1 {
		t.Fatalf("local describer ran %d requests at once", peak)
	}
}

func TestFormatMMSS(t *testing.T) {
	for in, want := range map[float64]string{0: "00:00", 59.99: "00:59", 61.5: "01:01", 3725: "62:05"} {
		if got := formatMMSS(in); got != want {
			t.Errorf("formatMMSS(%v) = %s, want %s", in, got, want)
		}
	}
	_ = fmt.Sprint
}
