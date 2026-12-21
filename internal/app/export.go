package app

import (
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/krystophny/slidegeist/internal/jsonx"
)

// Slide is one extracted visual state.
type Slide struct {
	Index      int
	Start, End float64
	Path       string
}

// ID is the slide's file stem, e.g. "slide_007".
func (s Slide) ID() string {
	if id := stem(s.Path); id != "" {
		return id
	}
	return fmt.Sprintf("slide_%03d", s.Index)
}

// slideContent is what a markdown file already holds for one slide.
type slideContent struct {
	Transcript, OCR, VisualElements, AIDescription string
}

func (c *slideContent) set(section, value string) {
	switch section {
	case "transcript":
		c.Transcript = value
	case "ocr":
		c.OCR = value
	case "visual_elements":
		c.VisualElements = value
	case "ai_description":
		c.AIDescription = value
	}
}

// parseMarkdown reads per-slide sections from slides.md or, for split
// output, from the slide_*.md files next to index.md.
func parseMarkdown(path string) map[string]*slideContent {
	out := map[string]*slideContent{}
	if filepath.Base(path) == "index.md" {
		files, _ := filepath.Glob(filepath.Join(filepath.Dir(path), "slide_*.md"))
		sort.Strings(files)
		for _, f := range files {
			if id, content, ok := parseSplitSlide(f); ok {
				out[id] = content
			}
		}
		return out
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return out
	}
	var id, section string
	var lines []string
	flush := func() {
		if id != "" && section != "" {
			out[id].set(section, strings.TrimSpace(strings.Join(lines, "\n")))
		}
	}
	for _, line := range strings.Split(string(data), "\n") {
		trimmed := strings.TrimSpace(line)
		switch {
		case strings.HasPrefix(trimmed, `<a name="slide_`):
			flush()
			lines = nil
			section = ""
			id = ""
			if _, rest, ok := strings.Cut(line, `name="`); ok {
				if value, _, ok := strings.Cut(rest, `"`); ok {
					id = value
					if out[id] == nil {
						out[id] = &slideContent{}
					}
				}
			}
			continue
		case trimmed == "### Transcript":
			flush()
			section, lines = "transcript", nil
			continue
		case trimmed == "### OCR Text":
			flush()
			section, lines = "ocr", nil
			continue
		case strings.HasPrefix(trimmed, "**Visual Elements:**"):
			flush()
			section, lines = "visual_elements", []string{line}
			continue
		case trimmed == "### AI Description (for reconstruction)":
			flush()
			section, lines = "ai_description", nil
			continue
		case trimmed == "---":
			flush()
			section, lines = "", nil
			continue
		}
		if id != "" && section != "" {
			lines = append(lines, line)
		}
	}
	flush()
	return out
}

var (
	splitID       = regexp.MustCompile(`(?m)^id:[ \t]*(\S+)[ \t]*$`)
	splitHeadings = regexp.MustCompile(`(?m)^## (Transcript|OCR Text|AI Description \(for reconstruction\))[ \t]*$`)
	splitVisual   = regexp.MustCompile(`(?m)^\*\*Visual Elements:\*\*.*$`)
)

func parseSplitSlide(path string) (string, *slideContent, bool) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", nil, false
	}
	content := string(data)
	m := splitID.FindStringSubmatch(content)
	if m == nil {
		return "", nil, false
	}
	c := &slideContent{}
	keys := map[string]string{"Transcript": "transcript", "OCR Text": "ocr", "AI Description (for reconstruction)": "ai_description"}
	headings := splitHeadings.FindAllStringSubmatchIndex(content, -1)
	for i, h := range headings {
		end := len(content)
		if i+1 < len(headings) {
			end = headings[i+1][0]
		}
		c.set(keys[content[h[2]:h[3]]], strings.TrimSpace(content[h[1]:end]))
	}
	if v := splitVisual.FindString(content); v != "" {
		c.VisualElements = strings.TrimSpace(v)
	}
	return m[1], c, true
}

// formatMMSS renders seconds as MM:SS.
func formatMMSS(seconds float64) string {
	return fmt.Sprintf("%02d:%02d", int(seconds/60), int(pyMod(seconds, 60)))
}

func pyMod(a, b float64) float64 {
	m := a - b*float64(int(a/b))
	if m < 0 {
		m += b
	}
	return m
}

// transcriptText joins the segments that overlap a slide. Only windows with
// two or more speakers get "**SPEAKER_00:** ..." runs, so single-lecturer
// material stays plain text.
func transcriptText(segments []Segment, start, end float64) string {
	type piece struct{ speaker, text string }
	var collected []piece
	speakers := map[string]bool{}
	for _, s := range segments {
		if float64(s.Start) < end && float64(s.End) > start {
			if t := strings.TrimSpace(s.Text); t != "" {
				collected = append(collected, piece{s.Speaker, t})
				if s.Speaker != "" {
					speakers[s.Speaker] = true
				}
			}
		}
	}
	if len(collected) == 0 {
		return ""
	}
	if len(speakers) < 2 {
		texts := make([]string, len(collected))
		for i, p := range collected {
			texts[i] = p.text
		}
		return strings.Join(texts, " ")
	}
	// A rendered run must never be a bare "---" or start with "#": both end
	// a transcript section for the parsers.
	run := func(speaker string, texts []string) string {
		body := strings.TrimSpace(strings.ReplaceAll(strings.Join(texts, " "), "\n", " "))
		if speaker == "" {
			return body
		}
		return "**" + speaker + ":** " + body
	}
	var lines, current []string
	currentSpeaker := ""
	for _, p := range collected {
		if p.speaker != currentSpeaker && len(current) > 0 {
			lines = append(lines, run(currentSpeaker, current))
			current = nil
		}
		currentSpeaker = p.speaker
		current = append(current, p.text)
	}
	if len(current) > 0 {
		lines = append(lines, run(currentSpeaker, current))
	}
	return strings.Join(lines, "\n\n")
}

func slideSection(s Slide, transcript, ocr, description string) string {
	image := filepath.Base(s.Path)
	lines := []string{
		fmt.Sprintf(`<a name="slide_%03d"></a>`, s.Index),
		fmt.Sprintf("## Slide %d", s.Index),
		"",
		fmt.Sprintf("**Time:** %s - %s", formatMMSS(s.Start), formatMMSS(s.End)),
		"",
		fmt.Sprintf("[![Slide](slides/%s)](slides/%s)", image, image),
		"",
	}
	if transcript != "" {
		lines = append(lines, "### Transcript", "", transcript, "")
	}
	if ocr != "" {
		lines = append(lines, "### OCR Text", "", ocr, "")
	}
	if description != "" {
		lines = append(lines, "### AI Description (for reconstruction)", "", description, "")
	}
	return strings.Join(append(lines, "---", ""), "\n")
}

func splitSlideMarkdown(s Slide, transcript, ocr, description string) string {
	image := filepath.Base(s.Path)
	lines := []string{
		"---",
		"id: " + s.ID(),
		fmt.Sprintf("index: %d", s.Index),
		"time_start: " + jsonx.FormatFloat(s.Start),
		"time_end: " + jsonx.FormatFloat(s.End),
		"image: slides/" + image,
		"---",
		"",
		fmt.Sprintf("# Slide %d", s.Index),
		"",
		fmt.Sprintf("[![Slide Image](slides/%s)](slides/%s)", image, image),
		"",
	}
	if transcript != "" {
		lines = append(lines, "## Transcript", "", transcript, "")
	}
	if ocr != "" {
		lines = append(lines, "## OCR Text", "", ocr, "")
	}
	if description != "" {
		lines = append(lines, "## AI Description (for reconstruction)", "", description, "")
	}
	return strings.Join(lines, "\n")
}

func markdownHeader(video, sourceURL string, duration float64, model string) []string {
	lines := []string{"# Lecture Slides", "", "**Video:** " + filepath.Base(video) + "  "}
	if sourceURL != "" {
		lines = append(lines, "**Source:** "+sourceURL+"  ")
	}
	return append(lines,
		"**Duration:** "+formatMMSS(duration)+"  ",
		"**Transcription Model:** "+model+"  ",
		"**Processed:** "+time.Now().UTC().Format("2006-01-02 15:04")+" UTC",
		"")
}

// ExportOptions controls one markdown export.
type ExportOptions struct {
	Video, SourceURL, Model string
	Split                   bool
	// OCR runs Tesseract on every slide; otherwise existing OCR text is kept.
	OCR          *OCR
	Descriptions map[string]string
}

// Export writes slides.md (or index.md plus slide_NNN.md) and merges with
// what an earlier stage already wrote, so it can run after every stage.
func Export(slides []Slide, segments []Segment, output string, opt ExportOptions) error {
	dir := filepath.Dir(output)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	existing := parseMarkdown(output)
	if len(existing) > 0 {
		slog.Info(fmt.Sprintf("Merging with existing slides markdown (%d slides)", len(existing)))
	} else {
		slog.Info(fmt.Sprintf("Creating slides markdown with %d slides", len(slides)))
	}
	var sections, index []string
	for i, s := range slides {
		id := s.ID()
		old := existing[id]
		if old == nil {
			old = &slideContent{}
		}
		transcript := old.Transcript
		if len(segments) > 0 {
			transcript = transcriptText(segments, s.Start, s.End)
		}
		ocr := old.OCR
		if opt.OCR != nil {
			if text, err := opt.OCR.Text(s.Path); err != nil {
				slog.Warn(fmt.Sprintf("OCR failed for %s: %v", s.Path, err))
			} else {
				ocr = strings.TrimSpace(text)
			}
			if (i+1)%25 == 0 || i+1 == len(slides) {
				slog.Info(fmt.Sprintf("OCR %d/%d slides", i+1, len(slides)))
			}
		}
		description := old.AIDescription
		if d, ok := opt.Descriptions[id]; ok {
			description = d
		}
		if opt.Split {
			if err := os.WriteFile(filepath.Join(dir, id+".md"), []byte(splitSlideMarkdown(s, transcript, ocr, description)), 0o644); err != nil {
				return err
			}
			image := filepath.Base(s.Path)
			index = append(index, fmt.Sprintf("%d. [Slide %d](%s.md) • [![thumb](slides/%s)](%s.md) • %s-%s",
				s.Index, s.Index, id, image, id, formatMMSS(s.Start), formatMMSS(s.End)))
		} else {
			sections = append(sections, slideSection(s, transcript, ocr, description))
		}
	}
	duration := 0.0
	if len(slides) > 0 {
		duration = slides[len(slides)-1].End
	}
	lines := markdownHeader(opt.Video, opt.SourceURL, duration, opt.Model)
	if opt.Split {
		lines = append(lines, "## Slides", "")
		lines = append(lines, index...)
		lines = append(lines, "")
	} else {
		lines = append(lines, "---", "")
		lines = append(lines, sections...)
	}
	return os.WriteFile(output, []byte(strings.Join(lines, "\n")), 0o644)
}

// RunDescriptions describes every slide that lacks a complete
// classification and saves each answer as soon as it arrives, which makes
// the stage resumable after a crash.
func RunDescriptions(slides []Slide, segments []Segment, describer Describer, ocr *OCR, output string, force bool) (map[string]string, error) {
	descriptions := map[string]string{}
	existing := map[string]*slideContent{}
	if output != "" && !force {
		existing = parseMarkdown(output)
		done := 0
		for _, c := range existing {
			if IsCompleteFrameDescription(c.AIDescription) {
				done++
			}
		}
		if done > 0 {
			slog.Info(fmt.Sprintf("Found %d/%d existing AI descriptions; generating the rest", done, len(slides)))
		}
	} else if force {
		slog.Info("Force redo enabled: regenerating ALL AI descriptions")
	}
	var pending []Slide
	for _, s := range slides {
		if c := existing[s.ID()]; !force && c != nil && IsCompleteFrameDescription(c.AIDescription) {
			descriptions[s.ID()] = c.AIDescription
			continue
		}
		pending = append(pending, s)
	}
	workers := 1
	if !describer.Local() {
		n, err := describeConcurrency()
		if err != nil {
			return nil, err
		}
		workers = n
	}
	if workers > 1 {
		slog.Info(fmt.Sprintf("Describing %d slides with %d workers", len(pending), workers))
	}

	type result struct {
		id, description string
		err             error
	}
	jobs := make(chan Slide)
	results := make(chan result)
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for s := range jobs {
				transcript := transcriptText(segments, s.Start, s.End)
				ocrText := ""
				if c := existing[s.ID()]; c != nil {
					ocrText = c.OCR
				}
				if ocrText == "" && ocr != nil {
					if text, err := ocr.Text(s.Path); err == nil {
						ocrText = text
					}
				}
				d, err := describer.Describe(s.Path, transcript, ocrText)
				results <- result{s.ID(), d, err}
			}
		}()
	}
	go func() {
		defer close(jobs)
		for _, s := range pending {
			jobs <- s
		}
	}()
	go func() { wg.Wait(); close(results) }()

	// Results are keyed by slide id, never by completion order.
	var firstErr error
	done := 0
	for r := range results {
		done++
		if r.err != nil {
			if firstErr == nil {
				firstErr = fmt.Errorf("AI description failed for %s: %w", r.id, r.err)
				slog.Error(firstErr.Error())
			}
			continue
		}
		if r.description == "" {
			slog.Warn("Empty AI description for " + r.id)
			continue
		}
		descriptions[r.id] = r.description
		slog.Info(fmt.Sprintf("Generated AI description for %s (%d/%d)", r.id, done, len(pending)))
		if output != "" {
			if err := saveDescription(output, r.id, r.description); err != nil {
				slog.Warn(fmt.Sprintf("Failed to save AI description for %s: %v", r.id, err))
			}
		}
	}
	if firstErr != nil {
		return nil, firstErr
	}
	return descriptions, nil
}

var nextSplitHeading = regexp.MustCompile(`(?m)^## `)

// saveDescription replaces one slide's description in the markdown on disk.
func saveDescription(output, id, description string) error {
	if filepath.Base(output) == "index.md" {
		path := filepath.Join(filepath.Dir(output), id+".md")
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		content := string(data)
		const heading = "## AI Description (for reconstruction)"
		if start := strings.Index(content, heading); start >= 0 {
			end := len(content)
			if loc := nextSplitHeading.FindStringIndex(content[start+len(heading):]); loc != nil {
				end = start + len(heading) + loc[0]
			}
			before := strings.TrimRight(content[:start], " \t\n\r")
			after := strings.TrimLeft(content[end:], " \t\n\r")
			content = before
			if after != "" {
				content += "\n\n" + after
			}
		}
		content = strings.TrimRight(content, " \t\n\r") + "\n\n" + heading + "\n\n" + description + "\n"
		return jsonx.WriteAtomic(path, []byte(content))
	}

	data, err := os.ReadFile(output)
	if err != nil {
		return err
	}
	lines := strings.Split(string(data), "\n")
	anchor := `<a name="` + id + `"></a>`
	start := -1
	for i, line := range lines {
		if strings.Contains(line, anchor) {
			start = i
			break
		}
	}
	if start < 0 {
		return fmt.Errorf("slide %s not found in %s", id, output)
	}
	next := len(lines)
	for i := start + 1; i < len(lines); i++ {
		if strings.HasPrefix(strings.TrimSpace(lines[i]), `<a name="slide_`) {
			next = i
			break
		}
	}
	// Remove every stale description: an interrupted retry can leave more
	// than one, including one appended after the slide separator.
	const heading = "### AI Description (for reconstruction)"
	block := lines[start:next]
	var cleaned []string
	for i := 0; i < len(block); {
		if strings.TrimSpace(block[i]) != heading {
			cleaned = append(cleaned, block[i])
			i++
			continue
		}
		i++
		for i < len(block) {
			marker := strings.TrimSpace(block[i])
			if strings.HasPrefix(marker, "###") || marker == "---" {
				break
			}
			i++
		}
	}
	separator := len(cleaned)
	for i := len(cleaned) - 1; i >= 0; i-- {
		if strings.TrimSpace(cleaned[i]) == "---" {
			separator = i
			break
		}
	}
	section := []string{heading, "", description, ""}
	cleaned = append(cleaned[:separator], append(section, cleaned[separator:]...)...)
	out := append(append(append([]string{}, lines[:start]...), cleaned...), lines[next:]...)
	return jsonx.WriteAtomic(output, []byte(strings.Join(out, "\n")))
}
