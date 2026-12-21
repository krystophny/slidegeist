package vision

import (
	"math"
	"testing"
)

func bgr(w, h int, b, g, r uint8) BGR {
	img := BGR{W: w, H: h, Pix: make([]uint8, 3*w*h)}
	for i := 0; i < w*h; i++ {
		img.Pix[3*i], img.Pix[3*i+1], img.Pix[3*i+2] = b, g, r
	}
	return img
}

// Reference values from OpenCV 4 (cv2.cvtColor) for pure colours.
func TestGrayMatchesOpenCV(t *testing.T) {
	cases := []struct {
		b, g, r, want uint8
	}{{0, 0, 255, 76}, {0, 255, 0, 150}, {255, 0, 0, 29}, {255, 255, 255, 255}, {10, 200, 90, 145}}
	for _, c := range cases {
		if got := ToGray(bgr(1, 1, c.b, c.g, c.r)).Pix[0]; got != c.want {
			t.Errorf("gray(%d,%d,%d) = %d, want %d", c.b, c.g, c.r, got, c.want)
		}
	}
}

// Reference values from OpenCV 4 COLOR_BGR2HSV for 8-bit input.
func TestHSVMatchesOpenCV(t *testing.T) {
	cases := []struct{ b, g, r, h, s int }{
		{0, 0, 255, 0, 255}, {0, 255, 0, 60, 255}, {255, 0, 0, 120, 255},
		{255, 255, 0, 90, 255}, {0, 255, 255, 30, 255}, {255, 0, 255, 150, 255},
		{128, 128, 128, 0, 0}, {200, 100, 50, 110, 191},
	}
	for _, c := range cases {
		if h, s := hsv8(c.b, c.g, c.r); h != c.h || s != c.s {
			t.Errorf("hsv(%d,%d,%d) = (%d,%d), want (%d,%d)", c.b, c.g, c.r, h, s, c.h, c.s)
		}
	}
}

func TestHistogramDistance(t *testing.T) {
	red, blue := bgr(8, 8, 0, 0, 255), bgr(8, 8, 255, 0, 0)
	if d := HistogramDistance(red, red); d > 1e-6 {
		t.Fatalf("identical images differ by %g", d)
	}
	if d := HistogramDistance(red, blue); math.Abs(d-1) > 1e-6 {
		t.Fatalf("disjoint histograms give %g, want 1", d)
	}
	half := bgr(8, 8, 0, 0, 255)
	for i := 0; i < 32; i++ {
		half.Pix[3*i], half.Pix[3*i+2] = 255, 0
	}
	// Half the mass shared: 1 - sqrt(0.5*1) for the shared bin.
	if d, want := HistogramDistance(red, half), math.Sqrt(1-math.Sqrt(0.5)); math.Abs(d-want) > 1e-6 {
		t.Fatalf("half overlap %g, want %g", d, want)
	}
}

func TestSSIMLoss(t *testing.T) {
	a := Gray{W: 32, H: 32, Pix: make([]uint8, 1024)}
	for i := range a.Pix {
		a.Pix[i] = uint8((i * 37) % 251)
	}
	if l := SSIMLoss(a, a); l > 1e-6 {
		t.Fatalf("identical images give loss %g", l)
	}
	inverted := Gray{W: 32, H: 32, Pix: make([]uint8, 1024)}
	for i := range a.Pix {
		inverted.Pix[i] = 255 - a.Pix[i]
	}
	if l := SSIMLoss(a, inverted); l < 0.5 {
		t.Fatalf("inverted image gives loss %g", l)
	}
}

func TestGaussianKernelMatchesOpenCV(t *testing.T) {
	// cv2.getGaussianKernel(7, 1.5)
	want := []float64{0.03663285, 0.11128076, 0.21674532, 0.27068215, 0.21674532, 0.11128076, 0.03663285}
	for i, v := range gaussianKernel(7, 1.5) {
		if math.Abs(float64(v)-want[i]) > 1e-6 {
			t.Fatalf("kernel[%d] = %g, want %g", i, v, want[i])
		}
	}
}

func TestCannyFindsAStepEdge(t *testing.T) {
	img := Gray{W: 20, H: 10, Pix: make([]uint8, 200)}
	for y := 0; y < 10; y++ {
		for x := 10; x < 20; x++ {
			img.Pix[y*20+x] = 200
		}
	}
	edges := Canny(img, 60, 180)
	for y := 0; y < 10; y++ {
		for x := 0; x < 20; x++ {
			on := edges.Pix[y*20+x] == 255
			// The gradient is equal at x=9 and x=10; non-maximum suppression
			// keeps the left one (m > left and m >= right).
			if on != (x == 9) {
				t.Fatalf("edge map wrong at (%d,%d): %v", x, y, edges.Pix)
			}
		}
	}
	if flat := Canny(Gray{W: 5, H: 5, Pix: make([]uint8, 25)}, 60, 180); flat.Pix[12] != 0 {
		t.Fatal("flat image has edges")
	}
}

func TestCannyHysteresisKeepsOnlyConnectedWeakEdges(t *testing.T) {
	img := Gray{W: 30, H: 10, Pix: make([]uint8, 300)}
	for y := 0; y < 10; y++ {
		for x := 0; x < 30; x++ {
			switch {
			case x >= 5 && x < 15:
				img.Pix[y*30+x] = 120 // strong step from 0 (gradient 480)
			case x >= 20:
				img.Pix[y*30+x] = 20 // weak isolated step (gradient 80)
			}
		}
	}
	edges := Canny(img, 60, 180)
	if edges.Pix[5*30+4] != 255 {
		t.Fatal("strong edge missing")
	}
	if edges.Pix[5*30+19] != 0 {
		t.Fatal("isolated weak edge kept")
	}
}

func TestResizeAreaAveragesBlocks(t *testing.T) {
	src := Gray{W: 4, H: 2, Pix: []uint8{0, 10, 20, 30, 40, 50, 60, 70}}
	got := ResizeArea(src, 2, 1)
	if got.Pix[0] != 25 || got.Pix[1] != 45 {
		t.Fatalf("got %v, want [25 45]", got.Pix)
	}
	// 3 -> 2 splits the middle column between both outputs.
	src = Gray{W: 3, H: 1, Pix: []uint8{0, 90, 180}}
	got = ResizeArea(src, 2, 1)
	if got.Pix[0] != 30 || got.Pix[1] != 150 {
		t.Fatalf("got %v, want [30 150]", got.Pix)
	}
}

func TestDCTIsOrthonormal(t *testing.T) {
	n := 8
	constant := make([]float64, n*n)
	for i := range constant {
		constant[i] = 3
	}
	out := DCT2(constant, n)
	if math.Abs(out[0]-3*float64(n)) > 1e-9 {
		t.Fatalf("DC = %g, want %g", out[0], 3*float64(n))
	}
	energy := 0.0
	for i, v := range out {
		if i > 0 && math.Abs(v) > 1e-9 {
			t.Fatalf("AC coefficient %d = %g", i, v)
		}
		energy += v * v
	}
	if math.Abs(energy-9*float64(n*n)) > 1e-6 {
		t.Fatal("transform is not energy preserving")
	}
}
