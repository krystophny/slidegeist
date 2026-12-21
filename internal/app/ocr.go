package app

import (
	"fmt"
	"log/slog"
	"os/exec"
	"strings"
)

// OCR runs the tesseract command-line tool.
type OCR struct{ Version string }

// NewOCR returns nil when tesseract is not installed; OCR is then skipped.
func NewOCR() *OCR {
	path, err := exec.LookPath("tesseract")
	if err != nil {
		slog.Info("tesseract not found; OCR will be disabled")
		return nil
	}
	out, err := exec.Command(path, "--version").CombinedOutput()
	if err != nil {
		slog.Info("tesseract does not run; OCR will be disabled")
		return nil
	}
	first, _, _ := strings.Cut(string(out), "\n")
	return &OCR{Version: strings.TrimSpace(strings.TrimPrefix(first, "tesseract "))}
}

// Text returns the recognised words in reading order, joined by spaces.
// Page segmentation mode 1 (automatic with orientation detection) suits
// mixed slide layouts; English and German cover the lectures.
func (o *OCR) Text(image string) (string, error) {
	cmd := exec.Command("tesseract", image, "stdout", "-l", "eng+deu", "--psm", "1", "tsv")
	var stderr strings.Builder
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return "", fmt.Errorf("tesseract: %v: %s", err, strings.TrimSpace(stderr.String()))
	}
	return parseTSV(string(out)), nil
}

func parseTSV(tsv string) string {
	var words []string
	lines := strings.Split(tsv, "\n")
	for i, line := range lines {
		if i == 0 || line == "" {
			continue
		}
		fields := strings.Split(line, "\t")
		if len(fields) < 12 {
			continue
		}
		if w := strings.TrimSpace(strings.Join(fields[11:], "\t")); w != "" {
			words = append(words, w)
		}
	}
	return strings.Join(words, " ")
}
