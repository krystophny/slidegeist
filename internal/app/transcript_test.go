package app

import (
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/krystophny/slidegeist/internal/jsonx"
	"github.com/krystophny/slidegeist/internal/media"
)

func TestWhisperVADWordClockIsRebased(t *testing.T) {
	// Segment on the original clock at 100-104 s, words on a clock that VAD
	// compressed by 60 s.
	payload := map[string]any{"segments": []any{map[string]any{
		"start": 100.0, "end": 104.0, "text": "two words",
		"words": []any{
			map[string]any{"word": "two", "start": 40.0, "end": 41.0},
			map[string]any{"word": "words", "start": 41.0, "end": 42.0},
		},
	}}}
	_, segments := normalizeTranscript(payload, true, "")
	w := segments[0].Words
	if w[0].Start != 100 || w[0].End != 102 || w[1].Start != 102 || w[1].End != 104 {
		t.Fatalf("words = %+v", w)
	}
}

func TestUnusableWordTimingIsDroppedPerSegment(t *testing.T) {
	payload := map[string]any{"segments": []any{
		map[string]any{"start": 0.0, "end": 2.0, "text": "bad", "words": []any{
			map[string]any{"word": "b", "start": 1.5, "end": 1.0}}},
		map[string]any{"start": 2.0, "end": 4.0, "text": "good", "words": []any{
			map[string]any{"word": "g", "start": 2.5, "end": 3.0}}},
	}}
	_, segments := normalizeTranscript(payload, true, "")
	if len(segments[0].Words) != 0 || len(segments[1].Words) != 1 {
		t.Fatalf("segments = %+v", segments)
	}
}

func TestSpeakersAreRenumberedByFirstAppearance(t *testing.T) {
	segments := []Segment{
		{Speaker: "c01/speaker_3", Words: []Word{{Speaker: "c01/speaker_3"}}},
		{Speaker: "c00/speaker_0"},
		{Speaker: "c01/speaker_3", Speakers: []SpeakerShare{{Speaker: "c00/speaker_0"}}},
	}
	order := canonicalizeSpeakers(segments)
	if len(order) != 2 || segments[0].Speaker != "SPEAKER_00" || segments[0].Words[0].Speaker != "SPEAKER_00" ||
		segments[1].Speaker != "SPEAKER_01" || segments[2].Speakers[0].Speaker != "SPEAKER_01" {
		t.Fatalf("segments = %+v", segments)
	}
}

func TestTranscriptFileLayout(t *testing.T) {
	file := TranscriptFile{Schema: TranscriptSchema, Provider: "voxtral", Model: "m", Language: "unknown",
		Segments: []Segment{{Start: 1, End: 2.5, Text: "x <y> & z", Words: []Word{}}}}
	data, err := jsonx.MarshalIndent(file)
	if err != nil {
		t.Fatal(err)
	}
	want := "{\n  \"schema\": \"slidegeist-transcript-v2\",\n  \"provider\": \"voxtral\",\n  \"model\": \"m\",\n" +
		"  \"language\": \"unknown\",\n  \"diarization\": null,\n  \"segments\": [\n    {\n      \"start\": 1.0,\n" +
		"      \"end\": 2.5,\n      \"text\": \"x <y> & z\",\n      \"words\": []\n    }\n  ]\n}\n"
	if string(data) != want {
		t.Fatalf("got\n%s\nwant\n%s", data, want)
	}
}

func requireFFmpeg(t *testing.T) {
	t.Helper()
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg not installed")
	}
}

func TestCopiedOpusChunksStartWhereThePreviousEnded(t *testing.T) {
	requireFFmpeg(t)
	dir := t.TempDir()
	audio := filepath.Join(dir, "tone.ogg")
	if out, err := exec.Command("ffmpeg", "-f", "lavfi", "-i", "sine=frequency=440:duration=150",
		"-c:a", "libopus", "-b:a", "16k", "-ac", "1", "-ar", "16000", "-y", audio).CombinedOutput(); err != nil {
		t.Skipf("ffmpeg without libopus: %s", out)
	}
	chunks, err := media.SplitAudio(audio, filepath.Join(dir, "chunks"), 60, "ogg")
	if err != nil {
		t.Fatal(err)
	}
	offsets := chunkOffsets(chunks, 60)
	if len(offsets) != 3 {
		t.Fatalf("chunks = %v", chunks)
	}
	// Copied Opus packets cut at packet boundaries; each offset is within
	// one 20 ms packet of the nominal cut and never drifts.
	for i, want := range []float64{0, 60, 120} {
		if math.Abs(offsets[i]-want) > 0.1 {
			t.Fatalf("offsets = %v", offsets)
		}
	}
}

func TestPCMChunkOffsetsFollowSampleCounts(t *testing.T) {
	requireFFmpeg(t)
	dir := t.TempDir()
	audio := filepath.Join(dir, "tone.wav")
	if out, err := exec.Command("ffmpeg", "-f", "lavfi", "-i", "sine=duration=250.5", "-ar", "16000", "-ac", "1",
		"-acodec", "pcm_s16le", "-y", audio).CombinedOutput(); err != nil {
		t.Fatalf("%s", out)
	}
	chunks, err := media.SplitAudio(audio, filepath.Join(dir, "chunks"), WhisperChunkSeconds, "wav")
	if err != nil {
		t.Fatal(err)
	}
	offsets := chunkOffsets(chunks, WhisperChunkSeconds)
	if len(offsets) != 3 || offsets[1] != 120 || offsets[2] != 240 {
		t.Fatalf("offsets = %v", offsets)
	}
	if _, err := os.Stat(chunks[2]); err != nil {
		t.Fatal(err)
	}
}
