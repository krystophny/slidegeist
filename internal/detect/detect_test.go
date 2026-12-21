package detect

import (
	"context"
	"math"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/krystophny/slidegeist/internal/synth"
)

func requireFFmpeg(t *testing.T) {
	t.Helper()
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg not installed")
	}
}

func analyze(t *testing.T, video string, mutate func(*Options)) *Analysis {
	t.Helper()
	opt := DefaultOptions()
	opt.StartOffset = 0
	if mutate != nil {
		mutate(&opt)
	}
	a, err := Analyze(context.Background(), video, opt)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// match allows one sampling interval plus the 0.15 s a transition can sit
// between two 10 fps source frames.
func match(t *testing.T, got []float64, want []float64, tolerance float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("detected %v, want %v", got, want)
	}
	for i := range got {
		if math.Abs(got[i]-want[i]) > tolerance {
			t.Fatalf("detected %v, want %v (tolerance %g)", got, want, tolerance)
		}
	}
}

func makeVideo(t *testing.T, opt synth.Options) string {
	t.Helper()
	requireFFmpeg(t)
	if opt.FPS == 0 {
		opt.FPS = 10
	}
	path := filepath.Join(t.TempDir(), "oracle.avi")
	if err := synth.Write(path, opt); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestVariableCadenceWithPresenterAndFlicker(t *testing.T) {
	oracle := []float64{2.7, 8.9, 11.0, 14.6}
	video := makeVideo(t, synth.Options{Transitions: oracle, Duration: 17, MovingOccluder: true, FlickerAt: 6.2})
	a := analyze(t, video, func(o *Options) { o.MinSceneLen = 0.8 })
	got := a.TimestampsOf()
	match(t, got, oracle, 0.65)
	for _, ts := range got {
		if math.Abs(ts-6.2) <= 0.65 {
			t.Fatalf("luminance flicker detected as a transition: %v", got)
		}
	}
}

func TestLongHoldAndRapidPairWithoutRatePrior(t *testing.T) {
	oracle := []float64{1.5, 2.8, 12.4}
	video := makeVideo(t, synth.Options{Transitions: oracle, Duration: 15, MovingOccluder: true})
	match(t, analyze(t, video, nil).TimestampsOf(), oracle, 0.65)
}

func TestDenseTransitionsDoNotRaiseTheirOwnThreshold(t *testing.T) {
	oracle := []float64{1.0, 2.2, 3.5, 5.0}
	video := makeVideo(t, synth.Options{Transitions: oracle, Duration: 6.5})
	match(t, analyze(t, video, nil).TimestampsOf(), oracle, 0.65)
}

func TestRecordingEndFadeDoesNotCreateASlide(t *testing.T) {
	video := makeVideo(t, synth.Options{Transitions: []float64{3.0, 9.4}, Duration: 10})
	match(t, analyze(t, video, nil).TimestampsOf(), []float64{3.0}, 0.65)
}

func TestSparsePageChangeInBlackMarginsIsDetected(t *testing.T) {
	oracle := []float64{3.0, 7.0}
	video := makeVideo(t, synth.Options{Transitions: oracle, Duration: 12, Sparse: true})
	match(t, analyze(t, video, nil).TimestampsOf(), oracle, 0.65)
}

func TestLongHoldIsFasterThanRealTime(t *testing.T) {
	video := makeVideo(t, synth.Options{Transitions: []float64{3, 17}, Duration: 20, MovingOccluder: true, FlickerAt: 6.2})
	start := time.Now()
	a := analyze(t, video, nil)
	if elapsed := time.Since(start); elapsed > 10*time.Second {
		t.Fatalf("analysis took %v for 20 s of video", elapsed)
	}
	match(t, a.TimestampsOf(), []float64{3, 17}, 0.65)
}

func TestVariableFrameRateUsesPresentationTimes(t *testing.T) {
	requireFFmpeg(t)
	oracle := []float64{1.52, 5.52}
	video := filepath.Join(t.TempDir(), "vfr.mkv")
	times := []float64{0, 0.2, 0.52, 1.0, oracle[0], 2.0, 2.52, 3.0, 3.52, 4.0, 4.52, 5.0, oracle[1], 6.0, 6.52}
	if err := synth.WriteVFR(video, times, oracle, 7.02); err != nil {
		t.Fatal(err)
	}
	match(t, analyze(t, video, nil).TimestampsOf(), oracle, 0.08)
}

func TestCancelledAnalysisStopsFFmpeg(t *testing.T) {
	video := makeVideo(t, synth.Options{Transitions: []float64{3, 17}, Duration: 20})
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	start := time.Now()
	if _, err := Analyze(ctx, video, DefaultOptions()); err == nil {
		t.Fatal("cancelled analysis reported success")
	}
	if time.Since(start) > 5*time.Second {
		t.Fatal("cancellation did not stop the decoder")
	}
}

func TestThresholdBiasOnlyShiftsSensitivity(t *testing.T) {
	oracle := []float64{2.7, 8.9}
	video := makeVideo(t, synth.Options{Transitions: oracle, Duration: 12})
	a := analyze(t, video, func(o *Options) { o.Threshold = 0.5 })
	if a.Thresholds.Score != 1.30 {
		t.Fatalf("score threshold %v, want the 0.30 cap above 1", a.Thresholds.Score)
	}
	match(t, a.TimestampsOf(), oracle, 0.65)
}
