// Package synth writes lecture-like test videos with known transition times.
package synth

import (
	"fmt"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// Options describe a synthetic recording.
type Options struct {
	Transitions []float64
	Duration    float64
	FPS         int
	// MovingOccluder adds a dark block that slides across every page, like
	// a presenter in front of the screen.
	MovingOccluder bool
	// FlickerAt brightens the frame for about 0.2 s, like an exposure jump.
	FlickerAt float64
	// FadeOutFrom fades the picture to black from this time to the end.
	FadeOutFrom float64
	// Sparse draws small dark pages inside a black screen-share margin.
	Sparse bool
}

var palette = []color.RGBA{{246, 246, 246, 255}, {252, 246, 236, 255}, {232, 240, 248, 255}, {238, 248, 234, 255}, {250, 236, 244, 255}}

func fill(img *image.RGBA, x0, y0, x1, y1 int, c color.RGBA) {
	for y := max(y0, 0); y < min(y1, img.Rect.Dy()); y++ {
		for x := max(x0, 0); x < min(x1, img.Rect.Dx()); x++ {
			img.SetRGBA(x, y, c)
		}
	}
}

func ring(img *image.RGBA, cx, cy, r, width int, c color.RGBA) {
	for y := cy - r - width; y <= cy+r+width; y++ {
		for x := cx - r - width; x <= cx+r+width; x++ {
			d := math.Hypot(float64(x-cx), float64(y-cy))
			if math.Abs(d-float64(r)) <= float64(width)/2 && x >= 0 && y >= 0 && x < img.Rect.Dx() && y < img.Rect.Dy() {
				img.SetRGBA(x, y, c)
			}
		}
	}
}

// Page draws slide index at time t.
func Page(index int, t float64, opt Options) *image.RGBA {
	const w, h = 640, 360
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	ink := color.RGBA{20, 20, 20, 255}
	if opt.Sparse {
		// A screen-shared tablet: a white page with thin handwriting-like
		// marks inside black margins, so few tiles change between pages.
		fill(img, 0, 0, w, h, color.RGBA{0, 0, 0, 255})
		fill(img, 70, 20, 570, 340, color.RGBA{255, 255, 255, 255})
		thin := color.RGBA{60, 60, 60, 255}
		fill(img, 100+20*index, 64, 260+15*index, 65, thin) // title stroke
		fill(img, 110, 110, 111, 300, thin)                 // axes
		fill(img, 110, 300, 330, 301, thin)
		for curve := 0; curve < 2; curve++ {
			scale := 25.0 + 60.0*float64((index+curve)%3)
			for x := 112; x < 330; x++ {
				y := 290 - int(150*math.Tanh(float64(x-112)/scale)) - 20*curve
				fill(img, x, y, x+1, y+2, color.RGBA{uint8(160 - 100*curve), 90, 30, 255})
			}
		}
		for line := 0; line < 6; line++ {
			y := 100 + 32*line + 6*index
			for word := 0; word < 4; word++ {
				x := 360 + 48*word
				fill(img, x, y, x+20+5*((index*7+line+word)%5), y+1, thin)
			}
		}
		return img
	}
	fill(img, 0, 0, w, h, palette[index%len(palette)])
	fill(img, 24, 20, 616, 22, color.RGBA{80, 80, 80, 255})
	fill(img, 24, 332, 616, 334, color.RGBA{80, 80, 80, 255})
	fill(img, 48, 50, 200+40*index, 80, ink) // title bar
	for line := 0; line < index+2; line++ {
		y := 125 + 37*line
		fill(img, 65, y, 300+45*index, y+4, color.RGBA{35, 35, 35, 255})
	}
	ring(img, 475, 190, 35+8*index, 5, color.RGBA{uint8(150), 70, uint8(30 + 20*index), 255})
	if opt.MovingOccluder {
		x := 10 + int(math.Mod(t*57, 140))
		fill(img, x, 215, x+70, 350, color.RGBA{45, 45, 45, 255})
	}
	if opt.FlickerAt > 0 && math.Abs(t-opt.FlickerAt) < 0.11 {
		for i := range img.Pix {
			if i%4 != 3 {
				img.Pix[i] = uint8(min(int(img.Pix[i])+38, 255))
			}
		}
	}
	if opt.FadeOutFrom > 0 && t >= opt.FadeOutFrom {
		k := math.Max(0, 1-(t-opt.FadeOutFrom)/math.Max(opt.Duration-opt.FadeOutFrom, 1e-9))
		for i := range img.Pix {
			if i%4 != 3 {
				img.Pix[i] = uint8(float64(img.Pix[i]) * k)
			}
		}
	}
	return img
}

// Write encodes the recording as Motion JPEG at a constant frame rate.
func Write(path string, opt Options) error {
	dir, err := os.MkdirTemp(filepath.Dir(path), "frames-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	frames := int(math.Round(opt.Duration * float64(opt.FPS)))
	for n := 0; n < frames; n++ {
		t := float64(n) / float64(opt.FPS)
		index := 0
		for _, tr := range opt.Transitions {
			if t >= tr {
				index++
			}
		}
		if err := writePNG(filepath.Join(dir, fmt.Sprintf("f%05d.png", n)), Page(index, t, opt)); err != nil {
			return err
		}
	}
	return ffmpeg("-framerate", fmt.Sprint(opt.FPS), "-i", filepath.Join(dir, "f%05d.png"),
		"-c:v", "mjpeg", "-q:v", "3", "-pix_fmt", "yuvj420p", "-y", path)
}

// WriteVFR encodes still pages shown at irregular presentation times.
// times are frame start times; index(t) picks the page.
func WriteVFR(path string, times []float64, transitions []float64, end float64) error {
	dir, err := os.MkdirTemp(filepath.Dir(path), "vfr-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	var list strings.Builder
	for i, t := range times {
		index := 0
		for _, tr := range transitions {
			if t >= tr {
				index++
			}
		}
		frame := filepath.Join(dir, fmt.Sprintf("p%03d.png", i))
		if err := writePNG(frame, Page(index, t, Options{})); err != nil {
			return err
		}
		next := end
		if i+1 < len(times) {
			next = times[i+1]
		}
		fmt.Fprintf(&list, "file '%s'\nduration %.3f\n", frame, next-t)
	}
	fmt.Fprintf(&list, "file '%s'\n", filepath.Join(dir, fmt.Sprintf("p%03d.png", len(times)-1)))
	listPath := filepath.Join(dir, "list.txt")
	if err := os.WriteFile(listPath, []byte(list.String()), 0o644); err != nil {
		return err
	}
	return ffmpeg("-f", "concat", "-safe", "0", "-i", listPath, "-fps_mode", "vfr", "-c:v", "ffv1", "-y", path)
}

func writePNG(path string, img image.Image) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return png.Encode(f, img)
}

func ffmpeg(args ...string) error {
	out, err := exec.Command("ffmpeg", append([]string{"-hide_banner", "-loglevel", "error"}, args...)...).CombinedOutput()
	if err != nil {
		return fmt.Errorf("ffmpeg: %v: %s", err, out)
	}
	return nil
}
