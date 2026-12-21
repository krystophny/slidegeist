// Package vision holds the few image operations the transition detector
// needs. Each follows the OpenCV 4 routine the detector was calibrated with,
// including its integer arithmetic where that decides a result. The fixed-point
// constants, the HSV division tables, the area-resize weights and the Canny
// non-maximum suppression are adapted from OpenCV (Apache License 2.0, see
// thirdparty/LICENSE.opencv).
package vision

import (
	"image"
	"image/color"
	"math"
)

// BGR is an 8-bit three-channel image in B, G, R byte order.
type BGR struct {
	W, H int
	Pix  []uint8
}

// Gray is an 8-bit single-channel image.
type Gray struct {
	W, H int
	Pix  []uint8
}

// Float is a float32 single-channel image.
type Float struct {
	W, H int
	Pix  []float32
}

// ToGray converts like cv2.COLOR_BGR2GRAY: Rec. 601 weights in 14-bit fixed point.
func ToGray(img BGR) Gray {
	out := Gray{W: img.W, H: img.H, Pix: make([]uint8, img.W*img.H)}
	for i := range out.Pix {
		b, g, r := int(img.Pix[3*i]), int(img.Pix[3*i+1]), int(img.Pix[3*i+2])
		out.Pix[i] = uint8((b*1868 + g*9617 + r*4899 + (1 << 13)) >> 14)
	}
	return out
}

func reflect101(i, n int) int {
	if n == 1 {
		return 0
	}
	for i < 0 || i >= n {
		if i < 0 {
			i = -i
		} else {
			i = 2*n - 2 - i
		}
	}
	return i
}

func gaussianKernel(size int, sigma float64) []float32 {
	kernel := make([]float64, size)
	sum := 0.0
	scale := -0.5 / (sigma * sigma)
	for i := range kernel {
		x := float64(i - (size-1)/2)
		kernel[i] = math.Exp(scale * x * x)
		sum += kernel[i]
	}
	out := make([]float32, size)
	for i := range kernel {
		out[i] = float32(kernel[i] / sum)
	}
	return out
}

// GaussianBlur is cv2.GaussianBlur on float32 with BORDER_REFLECT_101. The
// sums run in float64 and are stored as float32, which reproduces OpenCV's
// result to float32 rounding; plain float32 sums drift by up to 1e-4 in the
// SSIM mean.
func GaussianBlur(src Float, size int, sigma float64) Float {
	k32 := gaussianKernel(size, sigma)
	k := make([]float64, len(k32))
	for i, v := range k32 {
		k[i] = float64(v)
	}
	r := size / 2
	tmp := make([]float32, len(src.Pix))
	for y := 0; y < src.H; y++ {
		row := src.Pix[y*src.W : (y+1)*src.W]
		for x := 0; x < src.W; x++ {
			acc := 0.0
			for i, w := range k {
				acc += w * float64(row[reflect101(x+i-r, src.W)])
			}
			tmp[y*src.W+x] = float32(acc)
		}
	}
	out := Float{W: src.W, H: src.H, Pix: make([]float32, len(src.Pix))}
	for y := 0; y < src.H; y++ {
		for x := 0; x < src.W; x++ {
			acc := 0.0
			for i, w := range k {
				acc += w * float64(tmp[reflect101(y+i-r, src.H)*src.W+x])
			}
			out.Pix[y*src.W+x] = float32(acc)
		}
	}
	return out
}

// SSIMLoss returns 1 - mean local SSIM (7x7 Gaussian window, sigma 1.5),
// clipped to [0, 1].
func SSIMLoss(a, b Gray) float64 {
	n := len(a.Pix)
	x := Float{W: a.W, H: a.H, Pix: make([]float32, n)}
	y := Float{W: a.W, H: a.H, Pix: make([]float32, n)}
	xx := Float{W: a.W, H: a.H, Pix: make([]float32, n)}
	yy := Float{W: a.W, H: a.H, Pix: make([]float32, n)}
	xy := Float{W: a.W, H: a.H, Pix: make([]float32, n)}
	for i := 0; i < n; i++ {
		fx, fy := float32(a.Pix[i]), float32(b.Pix[i])
		x.Pix[i], y.Pix[i] = fx, fy
		xx.Pix[i], yy.Pix[i], xy.Pix[i] = fx*fx, fy*fy, fx*fy
	}
	muX, muY := GaussianBlur(x, 7, 1.5), GaussianBlur(y, 7, 1.5)
	sXX, sYY, sXY := GaussianBlur(xx, 7, 1.5), GaussianBlur(yy, 7, 1.5), GaussianBlur(xy, 7, 1.5)
	const c1 = float32((0.01 * 255) * (0.01 * 255))
	const c2 = float32((0.03 * 255) * (0.03 * 255))
	sum := 0.0
	for i := 0; i < n; i++ {
		mx, my := muX.Pix[i], muY.Pix[i]
		sx := sXX.Pix[i] - mx*mx
		sy := sYY.Pix[i] - my*my
		sxy := sXY.Pix[i] - mx*my
		num := (2*mx*my + c1) * (2*sxy + c2)
		den := (mx*mx + my*my + c1) * (sx + sy + c2)
		similarity := float32(1)
		if den > 1e-6 {
			similarity = num / den
		}
		sum += float64(similarity)
	}
	return math.Min(math.Max(1-sum/float64(n), 0), 1)
}

const hsvShift = 12

var sdivTable, hdivTable [256]int

func init() {
	for i := 1; i < 256; i++ {
		sdivTable[i] = int(math.RoundToEven(float64(255<<hsvShift) / float64(i)))
		hdivTable[i] = int(math.RoundToEven(float64(180<<hsvShift) / (6 * float64(i))))
	}
}

// hsv8 converts one pixel like cv2.COLOR_BGR2HSV for 8-bit input (H in [0, 180)).
func hsv8(b, g, r int) (h, s int) {
	v, vmin := b, b
	v = max(v, g, r)
	vmin = min(vmin, g, r)
	diff := v - vmin
	vr, vg := 0, 0
	if v == r {
		vr = -1
	}
	if v == g {
		vg = -1
	}
	s = (diff*sdivTable[v] + (1 << (hsvShift - 1))) >> hsvShift
	h = (vr & (g - b)) + (^vr & ((vg & (b - r + 2*diff)) + (^vg & (r - g + 4*diff))))
	h = (h*hdivTable[diff] + (1 << (hsvShift - 1))) >> hsvShift
	if h < 0 {
		h += 180
	}
	return h, s
}

// hueSatHistogram is cv2.calcHist over H (24 bins of [0, 180)) and S (16 bins
// of [0, 256)), L1-normalised to float32 like cv2.normalize.
func hueSatHistogram(img BGR) []float32 {
	const hBins, sBins = 24, 16
	var hIndex, sIndex [256]int
	for j := 0; j < 256; j++ {
		hIndex[j] = int(math.Floor(float64(j) * (float64(hBins) / 180.0)))
		sIndex[j] = int(math.Floor(float64(j) * (float64(sBins) / 256.0)))
	}
	counts := make([]float64, hBins*sBins)
	for i := 0; i < img.W*img.H; i++ {
		h, s := hsv8(int(img.Pix[3*i]), int(img.Pix[3*i+1]), int(img.Pix[3*i+2]))
		hi, si := hIndex[h], sIndex[s]
		if hi < hBins && si < sBins {
			counts[hi*sBins+si]++
		}
	}
	total := 0.0
	for _, c := range counts {
		total += c
	}
	out := make([]float32, len(counts))
	if total == 0 {
		return out
	}
	scale := 1.0 / total
	for i, c := range counts {
		out[i] = float32(c * scale)
	}
	return out
}

// HistogramDistance is the Bhattacharyya distance between the H-S histograms
// of two BGR images, as cv2.compareHist(..., HISTCMP_BHATTACHARYYA).
func HistogramDistance(a, b BGR) float64 {
	h1, h2 := hueSatHistogram(a), hueSatHistogram(b)
	s1, s2, result := 0.0, 0.0, 0.0
	for i := range h1 {
		p, q := float64(h1[i]), float64(h2[i])
		s1 += p
		s2 += q
		result += math.Sqrt(p * q)
	}
	norm := s1 * s2
	if math.Abs(norm) > 1.1920928955078125e-07 {
		norm = 1 / math.Sqrt(norm)
	} else {
		norm = 1
	}
	return math.Sqrt(math.Max(1-result*norm, 0))
}

// Canny is cv2.Canny with a 3x3 Sobel aperture and the L1 gradient norm.
// Edge pixels are 255.
func Canny(src Gray, low, high float64) Gray {
	w, h := src.W, src.H
	at := func(x, y int) int {
		x = min(max(x, 0), w-1)
		y = min(max(y, 0), h-1)
		return int(src.Pix[y*w+x])
	}
	dx := make([]int, w*h)
	dy := make([]int, w*h)
	mag := make([]int, (w+2)*(h+2))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			gx := (at(x+1, y-1) + 2*at(x+1, y) + at(x+1, y+1)) - (at(x-1, y-1) + 2*at(x-1, y) + at(x-1, y+1))
			gy := (at(x-1, y+1) + 2*at(x, y+1) + at(x+1, y+1)) - (at(x-1, y-1) + 2*at(x, y-1) + at(x+1, y-1))
			dx[y*w+x], dy[y*w+x] = gx, gy
			mag[(y+1)*(w+2)+x+1] = abs(gx) + abs(gy)
		}
	}
	lowI, highI := int(math.Floor(low)), int(math.Floor(high))
	const tg22 = 13573 // round(tan(22.5 deg) * 2^15)
	// 0: not an edge, 1: weak candidate, 2: strong edge.
	state := make([]uint8, w*h)
	stack := make([]int, 0, 1024)
	m := func(x, y int) int { return mag[(y+1)*(w+2)+x+1] }
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := m(x, y)
			if v <= lowI {
				continue
			}
			xs, ys := dx[y*w+x], dy[y*w+x]
			ax, ay := abs(xs), abs(ys)<<15
			tg22x := ax * tg22
			keep := false
			if ay < tg22x {
				keep = v > m(x-1, y) && v >= m(x+1, y)
			} else if tg67x := tg22x + ax<<16; ay > tg67x {
				keep = v > m(x, y-1) && v >= m(x, y+1)
			} else {
				s := 1
				if xs^ys < 0 {
					s = -1
				}
				keep = v > m(x-s, y-1) && v > m(x+s, y+1)
			}
			if !keep {
				continue
			}
			if v > highI {
				state[y*w+x] = 2
				stack = append(stack, y*w+x)
			} else {
				state[y*w+x] = 1
			}
		}
	}
	for len(stack) > 0 {
		p := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		px, py := p%w, p/w
		for ny := py - 1; ny <= py+1; ny++ {
			for nx := px - 1; nx <= px+1; nx++ {
				if nx < 0 || ny < 0 || nx >= w || ny >= h {
					continue
				}
				q := ny*w + nx
				if state[q] == 1 {
					state[q] = 2
					stack = append(stack, q)
				}
			}
		}
	}
	out := Gray{W: w, H: h, Pix: make([]uint8, w*h)}
	for i, s := range state {
		if s == 2 {
			out.Pix[i] = 255
		}
	}
	return out
}

// Dilate3 is cv2.dilate with a 3x3 rectangular kernel.
func Dilate3(src Gray) Gray {
	out := Gray{W: src.W, H: src.H, Pix: make([]uint8, len(src.Pix))}
	for y := 0; y < src.H; y++ {
		for x := 0; x < src.W; x++ {
			var v uint8
			for ny := max(y-1, 0); ny <= min(y+1, src.H-1); ny++ {
				for nx := max(x-1, 0); nx <= min(x+1, src.W-1); nx++ {
					v = max(v, src.Pix[ny*src.W+nx])
				}
			}
			out.Pix[y*src.W+x] = v
		}
	}
	return out
}

type areaWeight struct {
	dst, src int
	alpha    float32
}

// areaTable follows OpenCV's computeResizeAreaTab.
func areaTable(ssize, dsize int, scale float64) []areaWeight {
	var tab []areaWeight
	for dx := 0; dx < dsize; dx++ {
		fsx1 := float64(dx) * scale
		fsx2 := fsx1 + scale
		cell := math.Min(scale, float64(ssize)-fsx1)
		sx1, sx2 := int(math.Ceil(fsx1)), int(math.Floor(fsx2))
		sx2 = min(sx2, ssize-1)
		sx1 = min(sx1, sx2)
		if float64(sx1)-fsx1 > 1e-3 {
			tab = append(tab, areaWeight{dx, sx1 - 1, float32((float64(sx1) - fsx1) / cell)})
		}
		for sx := sx1; sx < sx2; sx++ {
			tab = append(tab, areaWeight{dx, sx, float32(1.0 / cell)})
		}
		if fsx2-float64(sx2) > 1e-3 {
			tab = append(tab, areaWeight{dx, sx2, float32(math.Min(math.Min(fsx2-float64(sx2), 1), cell) / cell)})
		}
	}
	return tab
}

// ResizeArea is cv2.resize(..., interpolation=INTER_AREA) for downscaling.
func ResizeArea(src Gray, w, h int) Gray {
	xtab := areaTable(src.W, w, 1/(float64(w)/float64(src.W)))
	ytab := areaTable(src.H, h, 1/(float64(h)/float64(src.H)))
	acc := make([]float32, w*h)
	row := make([]float32, w)
	for _, yw := range ytab {
		clear(row)
		line := src.Pix[yw.src*src.W:]
		for _, xw := range xtab {
			row[xw.dst] += float32(line[xw.src]) * xw.alpha
		}
		for x := 0; x < w; x++ {
			acc[yw.dst*w+x] += row[x] * yw.alpha
		}
	}
	out := Gray{W: w, H: h, Pix: make([]uint8, w*h)}
	for i, v := range acc {
		out.Pix[i] = uint8(min(max(math.RoundToEven(float64(v)), 0), 255))
	}
	return out
}

// DCT2 is the orthonormal two-dimensional DCT-II, as cv2.dct on float32.
func DCT2(src []float64, n int) []float64 {
	basis := make([]float64, n*n)
	for k := 0; k < n; k++ {
		c := math.Sqrt(2 / float64(n))
		if k == 0 {
			c = math.Sqrt(1 / float64(n))
		}
		for i := 0; i < n; i++ {
			basis[k*n+i] = c * math.Cos(math.Pi*float64(2*i+1)*float64(k)/float64(2*n))
		}
	}
	tmp := make([]float64, n*n)
	for y := 0; y < n; y++ {
		for k := 0; k < n; k++ {
			s := 0.0
			for i := 0; i < n; i++ {
				s += basis[k*n+i] * src[y*n+i]
			}
			tmp[y*n+k] = s
		}
	}
	out := make([]float64, n*n)
	for k := 0; k < n; k++ {
		for x := 0; x < n; x++ {
			s := 0.0
			for i := 0; i < n; i++ {
				s += basis[k*n+i] * tmp[i*n+x]
			}
			out[k*n+x] = s
		}
	}
	return out
}

func abs(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

func lanczos3(x float64) float64 {
	x = math.Abs(x)
	if x >= 3 {
		return 0
	}
	if x < 1e-12 {
		return 1
	}
	px := math.Pi * x
	return 3 * math.Sin(px) * math.Sin(px/3) / (px * px)
}

type tap struct {
	start   int
	weights []float64
}

// lanczosTaps widens the kernel by the scale factor when shrinking, as
// Pillow's LANCZOS filter does, so downscaled text stays legible.
func lanczosTaps(src, dst int) []tap {
	scale := float64(src) / float64(dst)
	support := 3 * math.Max(scale, 1)
	filterScale := math.Max(scale, 1)
	taps := make([]tap, dst)
	for i := range taps {
		center := (float64(i) + 0.5) * scale
		lo := max(int(center-support+0.5), 0)
		hi := min(int(center+support+0.5), src)
		weights := make([]float64, hi-lo)
		sum := 0.0
		for j := lo; j < hi; j++ {
			w := lanczos3((float64(j) - center + 0.5) / filterScale)
			weights[j-lo] = w
			sum += w
		}
		if sum != 0 {
			for k := range weights {
				weights[k] /= sum
			}
		}
		taps[i] = tap{lo, weights}
	}
	return taps
}

func clamp8(v float64) uint8 {
	return uint8(min(max(math.Round(v), 0), 255))
}

// ResizeLanczos resamples img to w x h with a Lanczos-3 filter.
func ResizeLanczos(img image.Image, w, h int) *image.RGBA {
	b := img.Bounds()
	sw, sh := b.Dx(), b.Dy()
	src := make([]float64, sw*sh*3)
	for y := 0; y < sh; y++ {
		for x := 0; x < sw; x++ {
			r, g, bl, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
			i := 3 * (y*sw + x)
			src[i], src[i+1], src[i+2] = float64(r>>8), float64(g>>8), float64(bl>>8)
		}
	}
	xt, yt := lanczosTaps(sw, w), lanczosTaps(sh, h)
	mid := make([]float64, w*sh*3)
	for y := 0; y < sh; y++ {
		for x, t := range xt {
			for c := 0; c < 3; c++ {
				acc := 0.0
				for k, wt := range t.weights {
					acc += wt * src[3*(y*sw+t.start+k)+c]
				}
				mid[3*(y*w+x)+c] = acc
			}
		}
	}
	out := image.NewRGBA(image.Rect(0, 0, w, h))
	for y, t := range yt {
		for x := 0; x < w; x++ {
			var px [3]float64
			for k, wt := range t.weights {
				for c := 0; c < 3; c++ {
					px[c] += wt * mid[3*((t.start+k)*w+x)+c]
				}
			}
			out.Set(x, y, color.RGBA{clamp8(px[0]), clamp8(px[1]), clamp8(px[2]), 255})
		}
	}
	return out
}
