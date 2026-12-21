package app

import (
	"fmt"
	"regexp"
	"strings"
	"unicode"
)

// Describer classifies a frame and describes it for reconstruction.
type Describer interface {
	Name() string
	// Local describers share one server slot and are never parallelised.
	Local() bool
	Describe(imagePath, transcript, ocrText string) (string, error)
}

// NewDescriber builds the backend for provider. There is no fallback between
// providers: switching silently would upload frames meant to stay local.
func NewDescriber(provider string) (Describer, error) {
	tokens, err := llamaCppMaxTokens()
	if err != nil {
		return nil, err
	}
	switch provider {
	case "local", "llamacpp", "llama.cpp":
		return &llamaDescriber{maxTokens: tokens}, nil
	case "openrouter", "gemma", "remote":
		return &openRouterDescriber{model: openRouterModel(), maxTokens: tokens}, nil
	}
	return nil, fmt.Errorf("unknown description provider: %q", provider)
}

type llamaDescriber struct{ maxTokens int }

func (d *llamaDescriber) Name() string {
	model := llamaCppModelOverride()
	if model == "" {
		model = llamaCppModel()
	}
	if model == "" {
		model = "unknown"
	}
	return model + " (llama.cpp)"
}
func (d *llamaDescriber) Local() bool { return true }
func (d *llamaDescriber) Describe(imagePath, transcript, ocrText string) (string, error) {
	return describeWithRepair(func(prompt string) (string, error) {
		return llamaCppComplete(prompt, imagePath, d.maxTokens)
	}, transcript, ocrText)
}

type openRouterDescriber struct {
	model     string
	maxTokens int
}

func (d *openRouterDescriber) Name() string { return d.model + " (OpenRouter)" }
func (d *openRouterDescriber) Local() bool  { return false }
func (d *openRouterDescriber) Describe(imagePath, transcript, ocrText string) (string, error) {
	return describeWithRepair(func(prompt string) (string, error) {
		return openRouterComplete(prompt, imagePath, d.model, d.maxTokens)
	}, transcript, ocrText)
}

// describeWithRepair asks once and, if the answer breaks the frame-type
// contract, once more with the image and the partial answer. The retry keeps
// the image: without it the model reconstructs handwritten pages from OCR
// and transcript alone and invents formulas.
func describeWithRepair(complete func(string) (string, error), transcript, ocrText string) (string, error) {
	first, err := complete(SystemInstruction + "\n\n" + userPrompt(transcript, ocrText))
	if err != nil {
		return "", err
	}
	description := CleanText(first)
	if IsCompleteFrameDescription(description) {
		return description, nil
	}
	repaired, err := complete(repairPrompt(description, transcript, ocrText))
	if err != nil {
		return "", err
	}
	return CleanText(repaired), nil
}

// SystemInstruction frames every reconstruction request.
const SystemInstruction = "You reconstruct academic and scientific slides from the image and text context. " +
	"Be concise without omitting visible content needed for reconstruction. " +
	"Treat the image as primary visual evidence and OCR/transcript as supporting context. " +
	"If a detail cannot be recovered from context, write Unclear instead of inventing it."

var dotLeaders = regexp.MustCompile(`(?:\.\s*){3,}`)

// compactLeaders replaces OCR dot leaders with one marker.
func compactLeaders(text string) string { return dotLeaders.ReplaceAllString(text, "[leader] ") }

func prefix(s string, n int) string {
	r := []rune(s)
	if len(r) > n {
		return string(r[:n])
	}
	return s
}

func userPrompt(transcript, ocrText string) string {
	var parts []string
	if strings.TrimSpace(transcript) != "" {
		parts = append(parts, "Speaker transcript: "+prefix(transcript, 2000))
	}
	if strings.TrimSpace(ocrText) != "" {
		parts = append(parts, "OCR text: "+prefix(compactLeaders(ocrText), 4000))
	}
	context := "No context available"
	if len(parts) > 0 {
		context = strings.Join(parts, "\n")
	}
	return `Classify this frame, then describe it so another AI can reconstruct it.

Reference context:
` + context + `

Start with this section:

0. FRAME TYPE
[Write exactly "SLIDE" for a lecture slide, handwritten teaching page, whiteboard, or other frame whose main content is instructional. Write exactly "NON-SLIDE" for a desktop, file browser, document chooser, menu, dialog, recording control, loading screen, blank screen, or a teaching page substantially obscured by operating-system UI.]

If the frame type is NON-SLIDE, stop immediately after the word NON-SLIDE.
If the frame type is SLIDE, continue with all five reconstruction sections:
Use compact fragments, quote each visible item once, and do not repeat TEXT CONTENT in
VISUAL ELEMENTS or LAYOUT. Aim for at most 200 words unless additional formulas require more.
Represent each run of decorative dot leaders or repeated punctuation once as "[leader]";
never transcribe the individual repeated characters.

1. TITLE
[Exact title text if available. Otherwise give a concise inferred title.]

2. TEXT CONTENT
[List visible text in reading order. Preserve bullets where possible.]

3. FORMULAS
[Write all formulas in LaTeX. If none, write "None".]

4. VISUAL ELEMENTS
[Describe diagrams, plots, tables, arrows, or figures if the context supports them. If unclear, write "Unclear".]

5. LAYOUT
[Describe overall structure and relative placement of content. If unclear, write "Unclear".]

END`
}

func repairPrompt(description, transcript, ocrText string) string {
	return SystemInstruction + "\n\n" +
		"The previous attempt below was incomplete or repetitive. Look at the image again " +
		"and rewrite it as one complete frame classification. Transcribe only what is " +
		"visible; never invent content that the image does not show. Keep the result under " +
		"150 words and include every required numbered section for a SLIDE. Never emit dot " +
		"leaders or repeated punctuation.\n\n" +
		userPrompt(transcript, ocrText) + "\n\n" +
		"Incomplete attempt:\n" + prefix(compactLeaders(description), 4000)
}

// pySpace matches Python's str.isspace.
func pySpace(r rune) bool {
	return unicode.IsSpace(r) || (r >= 0x1c && r <= 0x1f)
}

// pyDigit approximates Python's str.isdigit: decimal digits plus the
// superscript, subscript and circled digits that appear in slide text.
func pyDigit(r rune) bool {
	return unicode.IsDigit(r) || r == 0xb2 || r == 0xb3 || r == 0xb9 ||
		(r >= 0x2070 && r <= 0x2079 && r != 0x2071 && r != 0x2072 && r != 0x2073) ||
		(r >= 0x2080 && r <= 0x2089) || (r >= 0x2460 && r <= 0x2468)
}

const validChars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" +
	"äöüßÄÖÜàâéèêëïîôùûüÿçÀÂÉÈÊËÏÎÔÙÛÜŸÇ0123456789" +
	" .,;:!?()[]{}+-=*/<>|\\@#$%^&_~'\"`•\n\t"

var manyNewlines = regexp.MustCompile(`\n{3,}`)

// CleanText collapses spacing and drops control and unsupported symbols.
func CleanText(text string) string {
	var b strings.Builder
	inSpace := false
	for _, r := range text {
		if r != '\n' && pySpace(r) {
			if !inSpace {
				b.WriteRune(' ')
			}
			inSpace = true
			continue
		}
		inSpace = false
		b.WriteRune(r)
	}
	text = manyNewlines.ReplaceAllString(b.String(), "\n\n")
	b.Reset()
	for _, r := range text {
		if strings.ContainsRune(validChars, r) || unicode.IsLetter(r) || pyDigit(r) {
			b.WriteRune(r)
		}
	}
	return strings.TrimFunc(b.String(), pySpace)
}

// Models sometimes set the numbered headings and the decision in Markdown
// bold; the emphasis carries no meaning.
var frameTypePattern = regexp.MustCompile(`(?im)^\*{0,2}0\.\s*FRAME TYPE\s*:?\s*\*{0,2}\s*:?\s*(?:\n[ \t]*)?\*{0,2}(NON[-_ ]?SLIDE|SLIDE)\b`)

var reconstructionSections = func() []*regexp.Regexp {
	var out []*regexp.Regexp
	for _, heading := range []string{`1\.\s*TITLE`, `2\.\s*TEXT CONTENT`, `3\.\s*FORMULAS`, `4\.\s*VISUAL ELEMENTS`, `5\.\s*LAYOUT`} {
		out = append(out, regexp.MustCompile(`(?im)^\*{0,2}`+heading+`\b`))
	}
	return out
}()

func normaliseType(s string) string {
	return strings.NewReplacer("_", "-", " ", "-").Replace(strings.ToUpper(s))
}

// FrameType returns "SLIDE" or "NON-SLIDE" when the description states
// exactly one of them, and "" otherwise.
func FrameType(description string) string {
	found := map[string]bool{}
	for _, m := range frameTypePattern.FindAllStringSubmatch(description, -1) {
		found[normaliseType(m[1])] = true
	}
	first, _, _ := strings.Cut(strings.TrimLeftFunc(description, pySpace), "\n")
	if leading := normaliseType(strings.TrimFunc(first, pySpace)); leading == "SLIDE" || leading == "NON-SLIDE" {
		found[leading] = true
	}
	if len(found) != 1 {
		return ""
	}
	for k := range found {
		return k
	}
	return ""
}

// IsSlideDescription reports an accepted frame with every reconstruction section.
func IsSlideDescription(description string) bool {
	if FrameType(description) != "SLIDE" {
		return false
	}
	for _, p := range reconstructionSections {
		if !p.MatchString(description) {
			return false
		}
	}
	return true
}

// IsNonSlideDescription reports an explicit rejection.
func IsNonSlideDescription(description string) bool { return FrameType(description) == "NON-SLIDE" }

// IsCompleteFrameDescription reports whether a response fulfils its frame-type contract.
func IsCompleteFrameDescription(description string) bool {
	return IsNonSlideDescription(description) || IsSlideDescription(description)
}
