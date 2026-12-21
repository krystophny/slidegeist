package app

import (
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/krystophny/slidegeist/internal/jsonx"
	"github.com/krystophny/slidegeist/internal/media"
)

// TranscriptSchema identifies transcript.json.
const TranscriptSchema = "slidegeist-transcript-v2"

// Word is one timed word.
type Word struct {
	Word    string      `json:"word"`
	Start   jsonx.Float `json:"start"`
	End     jsonx.Float `json:"end"`
	Speaker string      `json:"speaker,omitempty"`
}

// SpeakerShare is how long one speaker talks within a segment.
type SpeakerShare struct {
	Speaker string      `json:"speaker"`
	Seconds jsonx.Float `json:"seconds"`
}

// Segment is a timed piece of transcript.
type Segment struct {
	Start    jsonx.Float    `json:"start"`
	End      jsonx.Float    `json:"end"`
	Text     string         `json:"text"`
	Words    []Word         `json:"words"`
	Speaker  string         `json:"speaker,omitempty"`
	Speakers []SpeakerShare `json:"speakers,omitempty"`
}

// Diarization records where speaker labels came from.
type Diarization struct {
	Provider string   `json:"provider"`
	Model    string   `json:"model"`
	Speakers []string `json:"speakers"`
	Turns    []any    `json:"turns"`
}

// TranscriptFile is the transcript.json layout.
type TranscriptFile struct {
	Schema      string       `json:"schema"`
	Provider    string       `json:"provider"`
	Model       string       `json:"model"`
	Language    string       `json:"language"`
	Diarization *Diarization `json:"diarization"`
	Segments    []Segment    `json:"segments"`
}

func number(v any, fallback float64) float64 {
	switch x := v.(type) {
	case float64:
		return x
	case string:
		if f, err := strconv.ParseFloat(strings.TrimSpace(x), 64); err == nil {
			return f
		}
	}
	return fallback
}

func text(v any) string {
	switch x := v.(type) {
	case nil:
		return ""
	case string:
		return x
	case float64:
		return jsonx.FormatFloat(x)
	case bool:
		if x {
			return "True"
		}
		return "False"
	}
	return fmt.Sprint(v)
}

// LoadTranscript reads the segments of a transcript checkpoint.
func LoadTranscript(path string) ([]Segment, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var payload struct {
		Segments []map[string]any `json:"segments"`
	}
	if err := json.Unmarshal(data, &payload); err != nil {
		return nil, fmt.Errorf("transcript checkpoint has invalid segments: %s", path)
	}
	var segments []Segment
	for _, raw := range payload.Segments {
		t := strings.TrimSpace(text(raw["text"]))
		if t == "" {
			continue
		}
		start := number(raw["start"], 0)
		end := number(raw["end"], start)
		seg := Segment{Start: jsonx.Float(start), End: jsonx.Float(end), Text: t, Words: []Word{}}
		if words, ok := raw["words"].([]any); ok {
			for _, w := range words {
				wm, ok := w.(map[string]any)
				if !ok {
					continue
				}
				word := strings.TrimSpace(text(wm["word"]))
				if word == "" {
					continue
				}
				seg.Words = append(seg.Words, Word{Word: word, Start: jsonx.Float(number(wm["start"], start)),
					End: jsonx.Float(number(wm["end"], end)), Speaker: text(wm["speaker"])})
			}
		}
		seg.Speaker = text(raw["speaker"])
		if shares, ok := raw["speakers"].([]any); ok {
			for _, s := range shares {
				if sm, ok := s.(map[string]any); ok {
					seg.Speakers = append(seg.Speakers, SpeakerShare{text(sm["speaker"]), jsonx.Float(number(sm["seconds"], 0))})
				}
			}
		}
		segments = append(segments, seg)
	}
	return segments, nil
}

const wordClockTolerance = 0.25

// rebaseWordTiming puts whisper.cpp word times back on the segment clock.
// With VAD, whisper.cpp reports segment times on the original timeline but
// word times on the silence-compressed one. Each segment's words are mapped
// affinely onto the segment span; words that cannot be trusted at all are
// dropped for that segment only.
func rebaseWordTiming(segments []Segment) int {
	rebased := 0
	for i := range segments {
		seg := &segments[i]
		words := seg.Words
		if len(words) == 0 {
			continue
		}
		segStart, segEnd := float64(seg.Start), float64(seg.End)
		usable := true
		previous := math.Inf(-1)
		for _, w := range words {
			s, e := float64(w.Start), float64(w.End)
			if math.IsInf(s, 0) || math.IsNaN(s) || math.IsInf(e, 0) || math.IsNaN(e) || e < s || s < previous-wordClockTolerance {
				usable = false
				break
			}
			previous = e
		}
		if !usable {
			slog.Warn(fmt.Sprintf("Dropping unusable word timing for segment at %.2fs-%.2fs", segStart, segEnd))
			seg.Words = []Word{}
			continue
		}
		spanStart, spanEnd := math.Inf(1), math.Inf(-1)
		for _, w := range words {
			spanStart = math.Min(spanStart, float64(w.Start))
			spanEnd = math.Max(spanEnd, float64(w.End))
		}
		if spanStart >= segStart-wordClockTolerance && spanEnd <= segEnd+wordClockTolerance {
			continue
		}
		span, segSpan := spanEnd-spanStart, segEnd-segStart
		if span <= 0 || segSpan <= 0 {
			seg.Words = []Word{}
			continue
		}
		scale := segSpan / span
		for k := range words {
			words[k].Start = jsonx.Float(math.Min(segEnd, math.Max(segStart, segStart+(float64(words[k].Start)-spanStart)*scale)))
			words[k].End = jsonx.Float(math.Min(segEnd, math.Max(segStart, segStart+(float64(words[k].End)-spanStart)*scale)))
		}
		rebased++
	}
	return rebased
}

// normalizeTranscript converts an OpenAI-style answer. Whisper word clocks are
// rebased; Voxtral reports words and segments on one clock and carries
// speaker ids, so speakerKey is set for it instead.
func normalizeTranscript(payload map[string]any, rebaseWords bool, speakerKey string) (string, []Segment) {
	var segments []Segment
	raw, _ := payload["segments"].([]any)
	for _, item := range raw {
		s, ok := item.(map[string]any)
		if !ok {
			continue
		}
		t := strings.TrimSpace(text(s["text"]))
		if t == "" {
			continue
		}
		start := number(s["start"], 0)
		end := number(s["end"], start)
		if math.IsNaN(start) || math.IsInf(start, 0) || math.IsNaN(end) || math.IsInf(end, 0) || end < start {
			slog.Warn("Discarding transcript segment with invalid timing")
			continue
		}
		seg := Segment{Start: jsonx.Float(start), End: jsonx.Float(end), Text: t, Words: []Word{}}
		words, _ := s["words"].([]any)
		for _, w := range words {
			wm, ok := w.(map[string]any)
			if !ok {
				continue
			}
			wt := strings.TrimSpace(text(wm["word"]))
			if wt == "" {
				continue
			}
			word := Word{Word: wt, Start: jsonx.Float(number(wm["start"], start)), End: jsonx.Float(number(wm["end"], end))}
			if speakerKey != "" {
				word.Speaker = text(wm[speakerKey])
			}
			seg.Words = append(seg.Words, word)
		}
		if speakerKey != "" {
			seg.Speaker = text(s[speakerKey])
		}
		segments = append(segments, seg)
	}
	if rebaseWords {
		if n := rebaseWordTiming(segments); n > 0 {
			slog.Warn(fmt.Sprintf("Rebased word timing for %d/%d segments: whisper.cpp with VAD reports "+
				"word times on the silence-compressed clock while segment times follow the original audio", n, len(segments)))
		}
	}
	if len(segments) == 0 {
		if t := strings.TrimSpace(text(payload["text"])); t != "" {
			segments = append(segments, Segment{Start: 0, End: jsonx.Float(number(payload["duration"], 0)), Text: t, Words: []Word{}})
		}
	}
	language := text(payload["language"])
	if language == "" {
		language = "unknown"
	}
	return language, segments
}

// canonicalizeSpeakers renumbers speakers SPEAKER_00, ... by first appearance,
// so transcripts from different providers stay comparable.
func canonicalizeSpeakers(segments []Segment) []string {
	mapping := map[string]string{}
	var order []string
	canonical := func(label string) string {
		if label == "" {
			return ""
		}
		if v, ok := mapping[label]; ok {
			return v
		}
		v := fmt.Sprintf("SPEAKER_%02d", len(mapping))
		mapping[label] = v
		order = append(order, v)
		return v
	}
	for i := range segments {
		segments[i].Speaker = canonical(segments[i].Speaker)
		for k := range segments[i].Words {
			segments[i].Words[k].Speaker = canonical(segments[i].Words[k].Speaker)
		}
		for k := range segments[i].Speakers {
			segments[i].Speakers[k].Speaker = canonical(segments[i].Speakers[k].Speaker)
		}
	}
	return order
}

// Transcriber turns a video into timed segments.
type Transcriber interface {
	Name() string
	Provider() string
	Model() string
	Transcribe(video string) (language string, segments []Segment, err error)
}

// NewTranscriber builds the backend for provider, without fallback between
// providers: a silent switch would upload audio meant to stay local or bill
// a run expected to be free.
func NewTranscriber(provider, model string, speakers bool) (Transcriber, error) {
	switch provider {
	case "whisper", "whisper.cpp", "local":
		if model == "" {
			model = DefaultWhisperModel
		}
		return &whisperTranscriber{model: model}, nil
	case "voxtral", "mistral":
		if model == "" {
			model = voxtralModel()
		}
		chunk, err := voxtralMaxChunkS()
		if err != nil {
			return nil, err
		}
		return &voxtralTranscriber{model: model, speakers: speakers, maxChunk: chunk}, nil
	}
	return nil, fmt.Errorf("unknown transcription provider: %q", provider)
}

type whisperTranscriber struct{ model string }

func (t *whisperTranscriber) Name() string     { return t.model + " (whisper.cpp)" }
func (t *whisperTranscriber) Provider() string { return "whisper.cpp" }
func (t *whisperTranscriber) Model() string    { return t.model }

// chunkOffsets measures where each chunk starts instead of assuming exact cuts.
func chunkOffsets(chunks []string, nominal float64) []float64 {
	offsets := make([]float64, len(chunks))
	offset := 0.0
	for i, chunk := range chunks {
		offsets[i] = offset
		d, err := media.MeasureDuration(chunk)
		if err != nil {
			slog.Warn(fmt.Sprintf("Could not measure %s; falling back to nominal chunk duration", chunk))
			d = nominal
		}
		offset += d
	}
	return offsets
}

func shift(segments []Segment, offset float64, namespace string) {
	for i := range segments {
		segments[i].Start += jsonx.Float(offset)
		segments[i].End += jsonx.Float(offset)
		if namespace != "" && segments[i].Speaker != "" {
			segments[i].Speaker = namespace + segments[i].Speaker
		}
		for k := range segments[i].Words {
			segments[i].Words[k].Start += jsonx.Float(offset)
			segments[i].Words[k].End += jsonx.Float(offset)
			if namespace != "" && segments[i].Words[k].Speaker != "" {
				segments[i].Words[k].Speaker = namespace + segments[i].Words[k].Speaker
			}
		}
	}
}

func (t *whisperTranscriber) Transcribe(video string) (string, []Segment, error) {
	if d, err := media.Duration(video); err == nil {
		slog.Info(fmt.Sprintf("Video duration: %.1f minutes (%.1f seconds)", d/60, d))
	}
	tmp, err := os.MkdirTemp("", "slidegeist-whisper-")
	if err != nil {
		return "", nil, err
	}
	defer os.RemoveAll(tmp)
	audio := filepath.Join(tmp, stem(video)+".wav")
	if err := media.ExtractAudioWAV(video, audio); err != nil {
		return "", nil, err
	}
	chunks, err := media.SplitAudio(audio, filepath.Join(tmp, "chunks"), WhisperChunkSeconds, "wav")
	if err != nil {
		return "", nil, err
	}
	language := "unknown"
	var all []Segment
	for i, offset := range chunkOffsets(chunks, WhisperChunkSeconds) {
		slog.Info(fmt.Sprintf("Transcribing chunk %d/%d (offset %.0fs) with model %s", i+1, len(chunks), offset, t.model))
		payload, err := whisperTranscribe(chunks[i], t.model)
		if err != nil {
			return "", nil, fmt.Errorf("whisper chunk %d/%d failed; refusing to publish a partial transcript: %w", i+1, len(chunks), err)
		}
		lang, segments := normalizeTranscript(payload, true, "")
		if lang != "unknown" {
			language = lang
		}
		shift(segments, offset, "")
		all = append(all, segments...)
	}
	slog.Info(fmt.Sprintf("Whisper transcription complete: %d segments from %d chunks", len(all), len(chunks)))
	return language, all, nil
}

type voxtralTranscriber struct {
	model    string
	speakers bool
	maxChunk int
}

func (t *voxtralTranscriber) Name() string     { return t.model + " (Mistral)" }
func (t *voxtralTranscriber) Provider() string { return "voxtral" }
func (t *voxtralTranscriber) Model() string    { return t.model }

func (t *voxtralTranscriber) Transcribe(video string) (string, []Segment, error) {
	if _, err := os.Stat(video); err != nil {
		return "", nil, fmt.Errorf("video file not found: %s", video)
	}
	duration, durErr := media.Duration(video)
	if durErr != nil {
		slog.Warn("Could not determine duration before transcription", "error", durErr)
	} else {
		slog.Info(fmt.Sprintf("Sending %.1f minutes of audio to %s (billed per audio minute)", duration/60, t.Name()))
	}
	tmp, err := os.MkdirTemp("", "slidegeist-voxtral-")
	if err != nil {
		return "", nil, err
	}
	defer os.RemoveAll(tmp)
	audio := filepath.Join(tmp, stem(video)+".ogg")
	if err := media.ExtractAudioOpus(video, audio); err != nil {
		return "", nil, err
	}
	chunks, offsets := []string{audio}, []float64{0}
	if durErr == nil && duration > float64(t.maxChunk) {
		chunks, err = media.SplitAudio(audio, filepath.Join(tmp, "chunks"), t.maxChunk, "ogg")
		if err != nil {
			return "", nil, err
		}
		if len(chunks) == 0 {
			return "", nil, errors.New("audio split produced no chunks")
		}
		offsets = chunkOffsets(chunks, WhisperChunkSeconds)
		slog.Warn(fmt.Sprintf("Audio exceeds %ds and was split into %d requests; Voxtral clusters "+
			"speakers per request, so cross-request speaker identity is unresolved.", t.maxChunk, len(chunks)))
	}
	language := "unknown"
	var all []Segment
	for i, chunk := range chunks {
		payload, err := voxtralTranscribe(chunk, t.model, t.speakers)
		if err != nil {
			return "", nil, err
		}
		lang, segments := normalizeTranscript(payload, false, "speaker_id")
		if lang != "unknown" {
			language = lang
		}
		namespace := ""
		if len(chunks) > 1 {
			namespace = fmt.Sprintf("c%02d/", i)
		}
		shift(segments, offsets[i], namespace)
		all = append(all, segments...)
	}
	canonicalizeSpeakers(all)
	slog.Info(fmt.Sprintf("Voxtral transcription complete: %d segments", len(all)))
	return language, all, nil
}

func stem(path string) string {
	base := filepath.Base(path)
	return strings.TrimSuffix(base, filepath.Ext(base))
}
