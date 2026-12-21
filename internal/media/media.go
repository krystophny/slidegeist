// Package media wraps the ffmpeg and ffprobe command-line tools.
package media

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/krystophny/slidegeist/internal/jsonx"
)

// Available reports whether ffmpeg and ffprobe are on PATH.
func Available() bool {
	_, errA := exec.LookPath("ffmpeg")
	_, errB := exec.LookPath("ffprobe")
	return errA == nil && errB == nil
}

func run(name string, args ...string) (string, error) {
	cmd := exec.Command(name, args...)
	var stdout, stderr strings.Builder
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		return "", fmt.Errorf("%s failed: %v: %s", name, err, strings.TrimSpace(tail(stderr.String(), 2000)))
	}
	return stdout.String(), nil
}

func tail(s string, n int) string {
	if len(s) > n {
		return s[len(s)-n:]
	}
	return s
}

// Duration returns the container duration in seconds.
func Duration(path string) (float64, error) {
	out, err := run("ffprobe", "-v", "error", "-show_entries", "format=duration",
		"-of", "default=noprint_wrappers=1:nokey=1", path)
	if err != nil {
		return 0, fmt.Errorf("failed to get video duration: %w", err)
	}
	d, err := strconv.ParseFloat(strings.TrimSpace(out), 64)
	if err != nil {
		return 0, fmt.Errorf("failed to get video duration: %q", strings.TrimSpace(out))
	}
	return d, nil
}

// VideoInfo describes the first video stream.
type VideoInfo struct {
	Width, Height int
	FPS           float64
}

func rational(s string) float64 {
	num, den, ok := strings.Cut(s, "/")
	n, err := strconv.ParseFloat(num, 64)
	if err != nil {
		return 0
	}
	if !ok {
		return n
	}
	d, err := strconv.ParseFloat(den, 64)
	if err != nil || d == 0 {
		return 0
	}
	return n / d
}

// ProbeVideo reads the stream geometry and nominal frame rate. The rate is
// the average frame rate, the value OpenCV reported to the detector's
// calibration runs, with the base rate as fallback.
func ProbeVideo(path string) (VideoInfo, error) {
	out, err := run("ffprobe", "-v", "error", "-select_streams", "v:0",
		"-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate", "-of", "json", path)
	if err != nil {
		return VideoInfo{}, err
	}
	var payload struct {
		Streams []struct {
			Width        int    `json:"width"`
			Height       int    `json:"height"`
			AvgFrameRate string `json:"avg_frame_rate"`
			RFrameRate   string `json:"r_frame_rate"`
		} `json:"streams"`
	}
	if err := json.Unmarshal([]byte(out), &payload); err != nil {
		return VideoInfo{}, fmt.Errorf("ffprobe output: %w", err)
	}
	if len(payload.Streams) == 0 {
		return VideoInfo{}, fmt.Errorf("failed to open video: %s has no video stream", path)
	}
	s := payload.Streams[0]
	fps := rational(s.AvgFrameRate)
	if fps <= 0 {
		fps = rational(s.RFrameRate)
	}
	return VideoInfo{Width: s.Width, Height: s.Height, FPS: fps}, nil
}

// ExtractFrame writes the frame at timestamp to output.
func ExtractFrame(video string, timestamp float64, output, format string) error {
	if err := os.MkdirAll(filepath.Dir(output), 0o755); err != nil {
		return err
	}
	args := []string{"-ss", jsonx.FormatFloat(timestamp), "-i", video, "-frames:v", "1"}
	if format == "jpg" {
		args = append(args, "-q:v", "2")
	}
	// Some recordings use a YUV range that ffmpeg's JPEG encoder only accepts
	// in unofficial mode.
	args = append(args, "-strict", "unofficial", "-y", output)
	if _, err := run("ffmpeg", args...); err != nil {
		return fmt.Errorf("failed to extract frame: %w", err)
	}
	return nil
}

// ExtractAudioWAV writes 16 kHz mono PCM, the input Whisper servers expect.
func ExtractAudioWAV(video, output string) error {
	if err := os.MkdirAll(filepath.Dir(output), 0o755); err != nil {
		return err
	}
	_, err := run("ffmpeg", "-i", video, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", "-y", output)
	if err != nil {
		return fmt.Errorf("failed to extract audio: %w", err)
	}
	return nil
}

// ExtractAudioOpus writes 16 kbit/s mono Opus for upload. A 90-minute lecture
// is about 11 MB this way instead of 170 MB as 16 kHz PCM.
func ExtractAudioOpus(video, output string) error {
	if err := os.MkdirAll(filepath.Dir(output), 0o755); err != nil {
		return err
	}
	_, err := run("ffmpeg", "-i", video, "-vn", "-c:a", "libopus", "-b:a", "16k", "-ac", "1",
		"-ar", "16000", "-application", "voip", "-y", output)
	if err != nil {
		return fmt.Errorf("failed to extract compressed audio: %w", err)
	}
	if st, err := os.Stat(output); err != nil || st.Size() == 0 {
		return fmt.Errorf("compressed audio extraction produced no output: %s", output)
	}
	return nil
}

// SplitAudio cuts audio into chunks of at most seconds each.
func SplitAudio(audio, dir string, seconds int, suffix string) ([]string, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	args := []string{"-i", audio, "-f", "segment", "-segment_time", strconv.Itoa(seconds),
		// Without the reset, copied chunks keep source timestamps and ffprobe
		// reports their end time as duration, shifting every later offset.
		"-reset_timestamps", "1"}
	if suffix == "wav" {
		args = append(args, "-ar", "16000", "-ac", "1", "-acodec", "pcm_s16le")
	} else {
		args = append(args, "-c", "copy")
	}
	args = append(args, "-y", filepath.Join(dir, "chunk_%04d."+suffix))
	if _, err := run("ffmpeg", args...); err != nil {
		return nil, err
	}
	chunks, err := filepath.Glob(filepath.Join(dir, "chunk_*."+suffix))
	sort.Strings(chunks)
	return chunks, err
}

// WAVDuration returns the exact duration of a PCM WAV file from its sample count.
func WAVDuration(path string) (float64, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	var header [12]byte
	if _, err := io.ReadFull(f, header[:]); err != nil {
		return 0, err
	}
	if string(header[0:4]) != "RIFF" || string(header[8:12]) != "WAVE" {
		return 0, fmt.Errorf("%s is not a WAV file", path)
	}
	var blockAlign, rate uint32
	for {
		var chunk [8]byte
		if _, err := io.ReadFull(f, chunk[:]); err != nil {
			return 0, err
		}
		size := binary.LittleEndian.Uint32(chunk[4:8])
		switch string(chunk[0:4]) {
		case "fmt ":
			body := make([]byte, size)
			if _, err := io.ReadFull(f, body); err != nil {
				return 0, err
			}
			rate = binary.LittleEndian.Uint32(body[4:8])
			blockAlign = uint32(binary.LittleEndian.Uint16(body[12:14]))
		case "data":
			if rate == 0 || blockAlign == 0 {
				return 0, fmt.Errorf("%s has no usable format chunk", path)
			}
			return float64(size/blockAlign) / float64(rate), nil
		default:
			if _, err := f.Seek(int64(size+size%2), io.SeekCurrent); err != nil {
				return 0, err
			}
		}
	}
}

// MeasureDuration measures PCM exactly and anything else with ffprobe.
func MeasureDuration(path string) (float64, error) {
	if d, err := WAVDuration(path); err == nil {
		return d, nil
	}
	return Duration(path)
}
