package app

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func description(frameType string) string {
	if frameType == "NON-SLIDE" {
		return "0. FRAME TYPE\nNON-SLIDE"
	}
	return "0. FRAME TYPE\nSLIDE\n\n1. TITLE\nKnown fixture\n\n2. TEXT CONTENT\nKnown text\n\n" +
		"3. FORMULAS\nNone\n\n4. VISUAL ELEMENTS\nNone\n\n5. LAYOUT\nCentered"
}

func writeImages(t *testing.T, dir string, n int) []string {
	t.Helper()
	slides := filepath.Join(dir, "slides")
	if err := os.MkdirAll(slides, 0o755); err != nil {
		t.Fatal(err)
	}
	var out []string
	for i := 1; i <= n; i++ {
		p := filepath.Join(slides, fmt.Sprintf("slide_%03d.jpg", i))
		if err := os.WriteFile(p, []byte(fmt.Sprintf("independent frame %d", i)), 0o644); err != nil {
			t.Fatal(err)
		}
		out = append(out, p)
	}
	return out
}

func TestSlideDescriptionRequiresEveryReconstructionSection(t *testing.T) {
	complete := description("SLIDE")
	truncated, _, _ := strings.Cut(complete, "\n4. VISUAL ELEMENTS")
	if !IsSlideDescription(complete) || !IsCompleteFrameDescription(complete) {
		t.Fatal("complete slide description rejected")
	}
	if IsSlideDescription(truncated) || IsCompleteFrameDescription(truncated) {
		t.Fatal("truncated slide description accepted")
	}
	if !IsCompleteFrameDescription(description("NON-SLIDE")) {
		t.Fatal("non-slide description rejected")
	}
}

func TestFrameTypeRequiresAnUnambiguousDecision(t *testing.T) {
	cases := map[string]string{
		description("SLIDE"):                                   "SLIDE",
		description("NON-SLIDE"):                               "NON-SLIDE",
		"SLIDE\n\n1. TITLE\n8.1 Fusion in a Test Tube?":        "SLIDE",
		"NON_SLIDE\n\n1. TITLE\nDesktop":                       "NON-SLIDE",
		"1. TITLE\nLegacy accepted slide":                      "",
		description("SLIDE") + "\n" + description("NON-SLIDE"): "",
		"SLIDE\n\n" + description("NON-SLIDE"):                 "",
		"**0. FRAME TYPE**\nNON-SLIDE":                         "NON-SLIDE",
		"**0. FRAME TYPE:** **NON-SLIDE**":                     "NON-SLIDE",
	}
	for input, want := range cases {
		if got := FrameType(input); got != want {
			t.Errorf("FrameType(%q) = %q, want %q", input, got, want)
		}
	}
}

func TestMarkdownBoldHeadingsAreStructured(t *testing.T) {
	var parts []string
	for _, block := range strings.Split(description("SLIDE"), "\n\n") {
		head, body, _ := strings.Cut(block, "\n")
		parts = append(parts, "**"+head+"**\n"+body)
	}
	bold := strings.Join(parts, "\n\n")
	if !IsSlideDescription(bold) {
		t.Fatal("bold headings rejected")
	}
	truncated, _, _ := strings.Cut(bold, "\n\n**4. VISUAL ELEMENTS**")
	if IsSlideDescription(truncated) {
		t.Fatal("bold truncated description accepted")
	}
}

func TestNonSlideStateIsRemovedAndNeighboursMerge(t *testing.T) {
	dir := t.TempDir()
	images := writeImages(t, dir, 3)
	diagnostics := filepath.Join(dir, "transition_detection.json")
	os.WriteFile(diagnostics, []byte(`{"timestamps": [10.0, 20.0], "evidence": []}`), 0o644)
	slides := []Slide{{1, 0, 10, images[0]}, {2, 10, 20, images[1]}, {3, 20, 30, images[2]}}
	descriptions := map[string]string{
		"slide_001": description("SLIDE"), "slide_002": description("NON-SLIDE"), "slide_003": description("SLIDE"),
	}
	filtered, err := FilterNonSlides(slides, descriptions, diagnostics)
	if err != nil {
		t.Fatal(err)
	}
	want := []Slide{{1, 0, 20, images[0]}, {3, 20, 30, images[2]}}
	if !reflect.DeepEqual(filtered, want) {
		t.Fatalf("filtered = %v, want %v", filtered, want)
	}
	if _, err := os.Stat(images[1]); err == nil {
		t.Fatal("rejected image still live")
	}
	if _, err := os.Stat(images[1] + ".non-slide"); err != nil {
		t.Fatal("rejected image not kept with .non-slide suffix")
	}
	data, _ := os.ReadFile(diagnostics)
	text := string(data)
	// Key order and float text follow the Python writer: the existing keys
	// keep their place, new keys are appended.
	order := []string{`"timestamps": [`, `"evidence": []`, `"raw_timestamps"`, `"rejected_states"`, `"state_filter"`, `"state_filter_video_end": 30.0`}
	last := -1
	for _, key := range order {
		i := strings.Index(text, key)
		if i <= last {
			t.Fatalf("key %s out of order in\n%s", key, text)
		}
		last = i
	}
	var payload struct {
		Raw      []float64 `json:"raw_timestamps"`
		Times    []float64 `json:"timestamps"`
		Rejected []struct {
			SlideID string `json:"slide_id"`
			SHA     string `json:"image_sha256"`
		} `json:"rejected_states"`
	}
	json.Unmarshal(data, &payload)
	sum := sha256.Sum256([]byte("independent frame 2"))
	if !reflect.DeepEqual(payload.Raw, []float64{10, 20}) || !reflect.DeepEqual(payload.Times, []float64{20}) ||
		payload.Rejected[0].SlideID != "slide_002" || payload.Rejected[0].SHA != hex.EncodeToString(sum[:]) {
		t.Fatalf("diagnostics = %s", text)
	}
}

func TestFilterRejectsDescriptionWithoutFrameType(t *testing.T) {
	dir := t.TempDir()
	images := writeImages(t, dir, 1)
	diagnostics := filepath.Join(dir, "transition_detection.json")
	os.WriteFile(diagnostics, []byte(`{"timestamps": []}`), 0o644)
	_, err := FilterNonSlides([]Slide{{1, 0, 10, images[0]}}, map[string]string{"slide_001": "1. TITLE\nLegacy"}, diagnostics)
	if err == nil || !strings.Contains(err.Error(), "unclassified or incomplete") {
		t.Fatalf("err = %v", err)
	}
}

func TestFilterRecoversAfterSomePlannedRenames(t *testing.T) {
	dir := t.TempDir()
	images := writeImages(t, dir, 3)
	var states []map[string]any
	for i, p := range images[1:] {
		sum := sha256.Sum256([]byte(fmt.Sprintf("independent frame %d", i+2)))
		states = append(states, map[string]any{"slide_id": stem(p), "start": float64(i+1) * 10, "end": float64(i+2) * 10,
			"image_sha256": hex.EncodeToString(sum[:]), "classification": description("NON-SLIDE")})
	}
	plan, _ := json.Marshal(map[string]any{"timestamps": []float64{}, "raw_timestamps": []float64{10, 20},
		"rejected_states": states, "state_filter": StateFilter, "state_filter_video_end": 30.0})
	diagnostics := filepath.Join(dir, "transition_detection.json")
	os.WriteFile(diagnostics, plan, 0o644)
	os.Rename(images[1], images[1]+".non-slide")
	filtered, err := FilterNonSlides([]Slide{{1, 0, 10, images[0]}, {3, 20, 30, images[2]}},
		map[string]string{"slide_001": description("SLIDE"), "slide_003": description("NON-SLIDE")}, diagnostics)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(filtered, []Slide{{1, 0, 30, images[0]}}) {
		t.Fatalf("filtered = %v", filtered)
	}
	if _, err := os.Stat(images[2] + ".non-slide"); err != nil {
		t.Fatal("planned rename was not completed")
	}
}
