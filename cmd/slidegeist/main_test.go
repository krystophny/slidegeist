package main

import (
	"os/exec"
	"strings"
	"testing"
)

func requireFFmpeg(t *testing.T) {
	t.Helper()
	if _, err := exec.LookPath("ffprobe"); err != nil {
		t.Skip("ffmpeg not installed")
	}
}

func TestCloudNeedsKeysBeforeAnyWork(t *testing.T) {
	requireFFmpeg(t)
	t.Setenv("OPENROUTER_API_KEY", "")
	t.Setenv("SLIDEGEIST_OPENROUTER_API_KEY", "")
	t.Setenv("MISTRAL_API_KEY", "")
	t.Setenv("SLIDEGEIST_MISTRAL_API_KEY", "")
	var out strings.Builder
	err := run([]string{"missing.mp4", "--cloud"}, &out)
	if err == nil || !strings.Contains(err.Error(), "OPENROUTER_API_KEY") {
		t.Fatalf("err = %v", err)
	}
	t.Setenv("OPENROUTER_API_KEY", "k")
	err = run([]string{"process", "--cloud", "missing.mp4"}, &out)
	if err == nil || !strings.Contains(err.Error(), "MISTRAL_API_KEY") {
		t.Fatalf("err = %v", err)
	}
}

func TestDefaultsAreLocalAndNeedNoKeys(t *testing.T) {
	requireFFmpeg(t)
	t.Setenv("OPENROUTER_API_KEY", "")
	t.Setenv("MISTRAL_API_KEY", "")
	t.Setenv("SLIDEGEIST_TRANSCRIBER", "")
	t.Setenv("SLIDEGEIST_DESCRIBER", "")
	var out strings.Builder
	err := run([]string{"missing.mp4", "--out", t.TempDir()}, &out)
	if err == nil || !strings.Contains(err.Error(), "video file not found") {
		t.Fatalf("a local run must get past the key checks, got %v", err)
	}
}

func TestRejectsInvalidOptions(t *testing.T) {
	requireFFmpeg(t)
	var out strings.Builder
	for _, args := range [][]string{
		{"a.mp4", "--scene-threshold", "1.5"},
		{"a.mp4", "--format", "gif"},
		{"a.mp4", "--diarize", "local"},
		{"a.mp4", "b.mp4"},
	} {
		if err := run(args, &out); err == nil {
			t.Errorf("run(%v) accepted invalid input", args)
		}
	}
}
