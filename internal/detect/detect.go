// Package detect finds slide transitions from complementary visual evidence.
//
// It never targets a slide count or assumes a cadence. The video is sampled
// on a regular presentation-time grid, every channel gets a robust per-video
// baseline, and local score peaks become transitions.
package detect

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"os"
	"os/exec"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/krystophny/slidegeist/internal/jsonx"
	"github.com/krystophny/slidegeist/internal/media"
	"github.com/krystophny/slidegeist/internal/vision"
)

// Method names the detector in the diagnostics file.
const Method = "robust-visual-ensemble-v1"

// Evidence is the visual change between two consecutive samples.
type Evidence struct {
	Timestamp  jsonx.Float `json:"timestamp"`
	SSIMLoss   jsonx.Float `json:"ssim_loss"`
	Histogram  jsonx.Float `json:"histogram"`
	EdgeChange jsonx.Float `json:"edge_change"`
	PHash      jsonx.Float `json:"phash"`
	Coverage   jsonx.Float `json:"coverage"`
	Luminance  jsonx.Float `json:"luminance"`
	Score      jsonx.Float `json:"score"`
	Candidate  bool        `json:"candidate"`
}

// Thresholds are the per-video channel thresholds, in output order.
type Thresholds struct {
	SSIMLoss          jsonx.Float `json:"ssim_loss"`
	Histogram         jsonx.Float `json:"histogram"`
	EdgeChange        jsonx.Float `json:"edge_change"`
	PHash             jsonx.Float `json:"phash"`
	Coverage          jsonx.Float `json:"coverage"`
	Luminance         jsonx.Float `json:"luminance"`
	Score             jsonx.Float `json:"score"`
	TerminalStability jsonx.Float `json:"terminal_stability"`
}

// Analysis is the detector result together with its auditable evidence.
type Analysis struct {
	Method         string        `json:"method"`
	Timestamps     []jsonx.Float `json:"timestamps"`
	SampleInterval jsonx.Float   `json:"sample_interval"`
	Thresholds     Thresholds    `json:"thresholds"`
	Evidence       []Evidence    `json:"evidence"`
}

// Options control sampling and sensitivity.
type Options struct {
	// Threshold only biases sensitivity around the neutral 0.025.
	Threshold      float64
	StartOffset    float64
	MinSceneLen    float64
	SampleInterval float64
	MaxWidth       int
}

// DefaultOptions are the calibrated defaults.
func DefaultOptions() Options {
	return Options{Threshold: 0.025, StartOffset: 3.0, MinSceneLen: 0.75, SampleInterval: 0.5, MaxWidth: 480}
}

type channels [6]float64

var channelFloors = channels{0.085, 0.10, 0.22, 0.075, 0.14, 0.035}
var channelWeights = channels{0.28, 0.20, 0.18, 0.18, 0.12, 0.04}

const (
	chSSIM = iota
	chHistogram
	chEdge
	chPHash
	chCoverage
	chLuminance
)

type frame struct {
	bgr  vision.BGR
	gray vision.Gray
	edge vision.Gray
	hash [63]bool
}

func prepare(bgr vision.BGR) *frame {
	gray := vision.ToGray(bgr)
	return &frame{bgr: bgr, gray: gray, edge: vision.Dilate3(vision.Canny(gray, 60, 180)), hash: pHash(gray)}
}

func pHash(gray vision.Gray) [63]bool {
	small := vision.ResizeArea(gray, 32, 32)
	values := make([]float64, len(small.Pix))
	for i, v := range small.Pix {
		values[i] = float64(v)
	}
	coefficients := vision.DCT2(values, 32)
	usable := make([]float64, 0, 63)
	for y := 0; y < 8; y++ {
		for x := 0; x < 8; x++ {
			if x+y > 0 {
				usable = append(usable, coefficients[y*32+x])
			}
		}
	}
	median := medianOf(usable)
	var bits [63]bool
	for i, v := range usable {
		bits[i] = v > median
	}
	return bits
}

func medianOf(values []float64) float64 {
	if len(values) == 0 {
		return math.NaN()
	}
	sorted := slices.Clone(values)
	sort.Float64s(sorted)
	n := len(sorted)
	if n%2 == 1 {
		return sorted[n/2]
	}
	return (sorted[n/2-1] + sorted[n/2]) / 2
}

func coverageAndLuminance(a, b vision.Gray) (float64, float64) {
	w, h := a.W, a.H
	diff := make([]float64, w*h)
	total := 0.0
	for i := range diff {
		d := int(a.Pix[i]) - int(b.Pix[i])
		if d < 0 {
			d = -d
		}
		diff[i] = float64(float32(d) / 255)
		total += diff[i]
	}
	tileH, tileW := max(1, h/6), max(1, w/8)
	tiles, changed := 0, 0
	for y := 0; y < h; y += tileH {
		for x := 0; x < w; x += tileW {
			sum, count := 0.0, 0
			for ty := y; ty < min(y+tileH, h); ty++ {
				for tx := x; tx < min(x+tileW, w); tx++ {
					sum += diff[ty*w+tx]
					count++
				}
			}
			if count > 0 {
				tiles++
				if sum/float64(count) >= 0.045 {
					changed++
				}
			}
		}
	}
	coverage := 0.0
	if tiles > 0 {
		coverage = float64(changed) / float64(tiles)
	}
	return coverage, total / float64(w*h)
}

func edgeChange(a, b vision.Gray) float64 {
	union, changed := 0, 0
	for i := range a.Pix {
		p, q := a.Pix[i] > 0, b.Pix[i] > 0
		if p || q {
			union++
		}
		if p != q {
			changed++
		}
	}
	if union == 0 {
		return 0
	}
	return float64(changed) / float64(union)
}

func rawEvidence(prev, cur *frame) channels {
	coverage, luminance := coverageAndLuminance(prev.gray, cur.gray)
	differing := 0
	for i := range prev.hash {
		if prev.hash[i] != cur.hash[i] {
			differing++
		}
	}
	return channels{
		vision.SSIMLoss(prev.gray, cur.gray),
		vision.HistogramDistance(prev.bgr, cur.bgr),
		edgeChange(prev.edge, cur.edge),
		float64(differing) / 63,
		coverage,
		luminance,
	}
}

func robustThreshold(values []float64, floor float64) float64 {
	if len(values) == 0 {
		return floor
	}
	median := medianOf(values)
	deviations := make([]float64, len(values))
	for i, v := range values {
		deviations[i] = math.Abs(v - median)
	}
	return math.Max(floor, median+6.0*1.4826*medianOf(deviations))
}

type scored struct {
	timestamp float64
	raw       channels
	score     float64
	candidate bool
}

func score(timestamps []float64, raw []channels, bias float64) ([]scored, channels) {
	var thresholds channels
	for c := range thresholds {
		values := make([]float64, len(raw))
		for i := range raw {
			values[i] = raw[i][c]
		}
		thresholds[c] = robustThreshold(values, channelFloors[c])
	}
	out := make([]scored, len(raw))
	for i, item := range raw {
		var ratio channels
		s := 0.0
		for c := range ratio {
			ratio[c] = math.Min(item[c]/thresholds[c], 3.0)
			s += channelWeights[c] * ratio[c]
		}
		votes := 0
		for _, c := range []int{chSSIM, chEdge, chPHash} {
			if ratio[c] >= 1.0 {
				votes++
			}
		}
		// Sparse pages in screen-share margins change few tiles; unanimous
		// structural evidence then stands in for global support.
		global := ratio[chCoverage] >= 1.0 || ratio[chHistogram] >= 1.0 || votes == 3
		structural := votes >= 2 || (votes >= 1 && s >= 1.25+bias)
		out[i] = scored{timestamps[i], item, s, global && structural && s >= 1.0+bias}
	}
	return out, thresholds
}

func selectPeaks(evidence []scored, minSceneLen float64) []float64 {
	var peaks []float64
	var best, last *scored
	for i := range evidence {
		item := &evidence[i]
		if !item.candidate {
			continue
		}
		if last != nil && item.timestamp-last.timestamp <= math.Max(minSceneLen, 0.01) {
			if item.score > best.score {
				best = item
			}
		} else {
			if best != nil {
				peaks = append(peaks, best.timestamp)
			}
			best = item
		}
		last = item
	}
	if best != nil {
		peaks = append(peaks, best.timestamp)
	}
	return peaks
}

// Analyze samples the video and returns transitions with their evidence.
func Analyze(ctx context.Context, videoPath string, opt Options) (*Analysis, error) {
	if _, err := os.Stat(videoPath); err != nil {
		return nil, fmt.Errorf("video not found: %s", videoPath)
	}
	info, err := media.ProbeVideo(videoPath)
	if err != nil {
		return nil, err
	}
	if info.FPS <= 0 {
		return nil, fmt.Errorf("video reports invalid nominal FPS: %g", info.FPS)
	}
	if info.Width <= 0 || info.Height <= 0 {
		return nil, fmt.Errorf("video reports invalid dimensions: %dx%d", info.Width, info.Height)
	}
	interval := math.Max(1, math.RoundToEven(opt.SampleInterval*info.FPS)) / info.FPS

	raw, timestamps, err := sample(ctx, videoPath, opt, interval, info)
	if err != nil {
		return nil, err
	}
	if len(timestamps) != len(raw)+min(1, len(timestamps)) {
		return nil, fmt.Errorf("ffmpeg timestamp/frame count mismatch: %d timestamps for %d frames",
			len(timestamps), len(raw)+min(1, len(timestamps)))
	}
	evidenceTimes := []float64{}
	if len(timestamps) > 1 {
		evidenceTimes = timestamps[1:]
	}

	bias := math.Min(math.Max((opt.Threshold-0.025)*8.0, -0.18), 0.30)
	scoredEvidence, thresholds := score(evidenceTimes, raw, bias)
	peaks := selectPeaks(scoredEvidence, opt.MinSceneLen)
	stability := math.Max(0.01, opt.MinSceneLen-interval)
	selected := len(peaks)
	if len(scoredEvidence) > 0 {
		last := scoredEvidence[len(scoredEvidence)-1].timestamp
		peaks = slices.DeleteFunc(peaks, func(t float64) bool { return last-t < stability })
	}
	slog.Info(fmt.Sprintf("Robust visual ensemble found %d transitions from %d samples "+
		"(%d unstable terminal flash/fade discarded; no cadence prior)",
		len(peaks), len(scoredEvidence), selected-len(peaks)))

	analysis := &Analysis{
		Method:         Method,
		Timestamps:     make([]jsonx.Float, len(peaks)),
		SampleInterval: jsonx.Float(interval),
		Thresholds: Thresholds{
			SSIMLoss: jsonx.Float(thresholds[chSSIM]), Histogram: jsonx.Float(thresholds[chHistogram]),
			EdgeChange: jsonx.Float(thresholds[chEdge]), PHash: jsonx.Float(thresholds[chPHash]),
			Coverage: jsonx.Float(thresholds[chCoverage]), Luminance: jsonx.Float(thresholds[chLuminance]),
			Score: jsonx.Float(1.0 + bias), TerminalStability: jsonx.Float(stability),
		},
		Evidence: make([]Evidence, len(scoredEvidence)),
	}
	for i, t := range peaks {
		analysis.Timestamps[i] = jsonx.Float(t)
	}
	for i, e := range scoredEvidence {
		analysis.Evidence[i] = Evidence{
			Timestamp: jsonx.Float(e.timestamp), SSIMLoss: jsonx.Float(e.raw[chSSIM]),
			Histogram: jsonx.Float(e.raw[chHistogram]), EdgeChange: jsonx.Float(e.raw[chEdge]),
			PHash: jsonx.Float(e.raw[chPHash]), Coverage: jsonx.Float(e.raw[chCoverage]),
			Luminance: jsonx.Float(e.raw[chLuminance]), Score: jsonx.Float(e.score), Candidate: e.candidate,
		}
	}
	return analysis, nil
}

// TimestampsOf returns the transition times as plain floats.
func (a *Analysis) TimestampsOf() []float64 {
	out := make([]float64, len(a.Timestamps))
	for i, t := range a.Timestamps {
		out[i] = float64(t)
	}
	return out
}

// sample decodes frames with ffmpeg on a presentation-time grid and computes
// pairwise evidence in parallel. Selecting by source presentation time keeps
// variable-frame-rate input on a regular grid; this is not a cadence prior.
func sample(ctx context.Context, videoPath string, opt Options, interval float64, info media.VideoInfo) ([]channels, []float64, error) {
	width := min(opt.MaxWidth, info.Width)
	height := max(2, int(math.RoundToEven(float64(info.Height)*float64(width)/float64(info.Width)/2))*2)
	frameBytes := width * height * 3

	stats, err := os.CreateTemp("", "slidegeist-pts-")
	if err != nil {
		return nil, nil, err
	}
	statsPath := stats.Name()
	stats.Close()
	defer os.Remove(statsPath)

	start := strconv.FormatFloat(opt.StartOffset, 'g', 12, 64)
	step := strconv.FormatFloat(interval, 'g', 12, 64)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	cmd := exec.CommandContext(ctx, "ffmpeg", "-hide_banner", "-loglevel", "error",
		"-i", videoPath,
		"-vf", fmt.Sprintf(`select=gte(t\,%s+selected_n*%s),scale=%d:%d:flags=area`, start, step, width, height),
		"-an", "-fps_mode", "vfr",
		"-stats_enc_pre:v:0", statsPath, "-stats_enc_pre_fmt:v:0", "{ti}",
		"-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1")
	var stderr strings.Builder
	cmd.Stderr = &stderr
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, nil, fmt.Errorf("starting ffmpeg: %w", err)
	}

	// Each frame is prepared once; the pair (i-1, i) is scored by whichever
	// worker finishes the second of the two frames.
	type job struct {
		index int
		pix   []uint8
	}
	jobs := make(chan job, runtime.NumCPU())
	var mu sync.Mutex
	prepared := map[int]*frame{}
	pending := map[int]int{} // remaining pairs that still need a frame
	results := map[int]channels{}
	var wg sync.WaitGroup
	for range runtime.NumCPU() {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range jobs {
				f := prepare(vision.BGR{W: width, H: height, Pix: j.pix})
				mu.Lock()
				prepared[j.index] = f
				var pairs [][2]*frame
				var ids []int
				if p, ok := prepared[j.index-1]; ok {
					pairs, ids = append(pairs, [2]*frame{p, f}), append(ids, j.index-1)
				}
				if n, ok := prepared[j.index+1]; ok {
					pairs, ids = append(pairs, [2]*frame{f, n}), append(ids, j.index)
				}
				mu.Unlock()
				for k, pair := range pairs {
					ev := rawEvidence(pair[0], pair[1])
					mu.Lock()
					results[ids[k]] = ev
					for _, idx := range []int{ids[k], ids[k] + 1} {
						pending[idx]--
						if pending[idx] == 0 {
							delete(prepared, idx)
							delete(pending, idx)
						}
					}
					mu.Unlock()
				}
			}
		}()
	}

	reader := bufio.NewReaderSize(stdout, frameBytes)
	frames := 0
	var readErr error
	for {
		buf := make([]uint8, frameBytes)
		n, err := io.ReadFull(reader, buf)
		if err == io.EOF {
			break
		}
		if err != nil {
			readErr = fmt.Errorf("ffmpeg returned a partial sampled frame (%d/%d bytes)", n, frameBytes)
			cancel()
			break
		}
		mu.Lock()
		// Interior frames take part in two pairs, the first frame in one.
		pending[frames] += 2
		if frames == 0 {
			pending[frames]--
		}
		mu.Unlock()
		jobs <- job{frames, buf}
		frames++
	}
	close(jobs)
	wg.Wait()
	waitErr := cmd.Wait()
	if readErr != nil {
		return nil, nil, readErr
	}
	if waitErr != nil {
		return nil, nil, fmt.Errorf("ffmpeg sampled-frame decode failed: %s", strings.TrimSpace(stderr.String()))
	}

	raw := make([]channels, max(frames-1, 0))
	for i := range raw {
		raw[i] = results[i]
	}
	data, err := os.ReadFile(statsPath)
	if err != nil {
		return nil, nil, err
	}
	var timestamps []float64
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		t, err := strconv.ParseFloat(line, 64)
		if err != nil {
			return nil, nil, errors.New("ffmpeg wrote an unreadable frame timestamp: " + line)
		}
		timestamps = append(timestamps, t)
	}
	return raw, timestamps, nil
}
