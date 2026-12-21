package app

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/krystophny/slidegeist/internal/jsonx"
)

// StateFilter names the classification filter in the diagnostics file.
const StateFilter = "multimodal-instructional-content-v1"

type rejectedState struct {
	SlideID        string      `json:"slide_id"`
	Start          jsonx.Float `json:"start"`
	End            jsonx.Float `json:"end"`
	ImageSHA256    string      `json:"image_sha256"`
	Classification string      `json:"classification"`
}

func sha256File(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// mergeAccepted drops rejected states and lets each accepted state run until
// the next accepted one starts.
func mergeAccepted(slides []Slide, rejected map[string]bool, videoEnd float64) ([]Slide, error) {
	var accepted []Slide
	for _, s := range slides {
		if !rejected[s.ID()] {
			accepted = append(accepted, s)
		}
	}
	if len(accepted) == 0 {
		return nil, errors.New("multimodal classification rejected every extracted frame")
	}
	out := make([]Slide, len(accepted))
	for i, s := range accepted {
		start, end := s.Start, videoEnd
		if i == 0 {
			start = 0
		}
		if i+1 < len(accepted) {
			end = accepted[i+1].Start
		}
		out[i] = Slide{Index: s.Index, Start: start, End: end, Path: s.Path}
	}
	return out, nil
}

// completeRenames finishes the reversible ".non-slide" renames a durable
// filter plan describes, checking each image against its recorded hash.
func completeRenames(slides []Slide, states []rejectedState) (int, error) {
	if len(slides) == 0 {
		return 0, errors.New("cannot recover state filtering without extracted frames")
	}
	dir := filepath.Dir(slides[0].Path)
	byID := map[string]string{}
	for _, s := range slides {
		byID[s.ID()] = s.Path
	}
	already := 0
	for _, state := range states {
		if state.SlideID == "" || state.ImageSHA256 == "" {
			return 0, errors.New("state-filter diagnostic has an invalid rejection record")
		}
		source := byID[state.SlideID]
		targets, _ := filepath.Glob(filepath.Join(dir, state.SlideID+".*.non-slide"))
		if len(targets) > 1 {
			return 0, fmt.Errorf("multiple rejected-frame files found for %s", state.SlideID)
		}
		target := ""
		if len(targets) == 1 {
			target = targets[0]
		}
		if source != "" && target != "" {
			return 0, fmt.Errorf("both live and rejected-frame files exist for %s", state.SlideID)
		}
		if source == "" && target == "" {
			return 0, fmt.Errorf("rejected-frame file is missing for %s", state.SlideID)
		}
		candidate := source
		if candidate == "" {
			candidate = target
		}
		digest, err := sha256File(candidate)
		if err != nil {
			return 0, err
		}
		if digest != state.ImageSHA256 {
			return 0, fmt.Errorf("rejected-frame checksum mismatch for %s", state.SlideID)
		}
		if source != "" {
			if err := os.Rename(source, source+".non-slide"); err != nil {
				return 0, err
			}
		} else {
			already++
		}
	}
	return already, nil
}

// FilterNonSlides rejects frames classified as desktop or navigation states
// and merges their time spans into the neighbours. Rejected images are
// renamed with a ".non-slide" suffix, and the raw boundaries, classification
// and image hash stay in the diagnostics so the decision is auditable.
func FilterNonSlides(slides []Slide, descriptions map[string]string, diagnosticsPath string) ([]Slide, error) {
	payload, err := jsonx.ReadObject(diagnosticsPath)
	if err != nil {
		return nil, err
	}
	var filter string
	payload.Get("state_filter", &filter)
	if filter == StateFilter {
		var states []rejectedState
		var raw []float64
		var videoEnd *float64
		if ok, err := payload.Get("rejected_states", &states); !ok || err != nil {
			return nil, errors.New("state-filter diagnostic has no rejection plan")
		}
		okRaw, errRaw := payload.Get("raw_timestamps", &raw)
		okEnd, errEnd := payload.Get("state_filter_video_end", &videoEnd)
		if !okRaw || errRaw != nil || !okEnd || errEnd != nil || videoEnd == nil {
			return nil, errors.New("state-filter diagnostic is incomplete")
		}
		already, err := completeRenames(slides, states)
		if err != nil {
			return nil, err
		}
		if len(slides)+already != len(raw)+1 {
			return nil, errors.New("cannot recover filtering: detector and frame counts disagree")
		}
		rejected := map[string]bool{}
		for _, s := range states {
			rejected[s.SlideID] = true
		}
		return mergeAccepted(slides, rejected, *videoEnd)
	}

	var incomplete []string
	for _, s := range slides {
		if !IsCompleteFrameDescription(descriptions[s.ID()]) {
			incomplete = append(incomplete, s.ID())
		}
	}
	if len(incomplete) > 0 {
		return nil, errors.New("multimodal descriptions are unclassified or incomplete: " + strings.Join(incomplete, ", "))
	}
	var current []float64
	if ok, err := payload.Get("timestamps", &current); !ok || err != nil {
		return nil, errors.New("transition diagnostics have no timestamp list")
	}
	if len(current) != len(slides)-1 {
		return nil, errors.New("cannot filter frames: transition and extracted-state counts disagree")
	}
	videoEnd := slides[len(slides)-1].End
	rejected := map[string]bool{}
	states := []rejectedState{}
	for _, s := range slides {
		if IsNonSlideDescription(descriptions[s.ID()]) {
			digest, err := sha256File(s.Path)
			if err != nil {
				return nil, err
			}
			rejected[s.ID()] = true
			states = append(states, rejectedState{s.ID(), jsonx.Float(s.Start), jsonx.Float(s.End), digest, descriptions[s.ID()]})
		}
	}
	filtered, err := mergeAccepted(slides, rejected, videoEnd)
	if err != nil {
		return nil, err
	}
	rawTimestamps, _ := payload.Raw("timestamps")
	timestamps := []jsonx.Float{}
	for _, s := range filtered[1:] {
		timestamps = append(timestamps, jsonx.Float(s.Start))
	}
	for _, kv := range []struct {
		key   string
		value any
	}{
		{"raw_timestamps", rawTimestamps}, {"timestamps", timestamps}, {"rejected_states", states},
		{"state_filter", StateFilter}, {"state_filter_video_end", jsonx.Float(videoEnd)},
	} {
		if err := payload.Set(kv.key, kv.value); err != nil {
			return nil, err
		}
	}
	if err := jsonx.WriteFile(diagnosticsPath, payload); err != nil {
		return nil, err
	}
	if _, err := completeRenames(slides, states); err != nil {
		return nil, err
	}
	return filtered, nil
}
