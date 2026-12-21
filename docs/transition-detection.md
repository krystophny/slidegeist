# Transition detection

Slidegeist finds slide changes from the video alone. It never chooses a
target slide count, assumes a cadence, or stops after an expected number of
slides. `--scene-threshold` only biases sensitivity around the neutral 0.025.

## Sources

- Wang et al., SSIM: structural rather than raw-pixel comparison,
  <https://doi.org/10.1109/TIP.2003.819861>.
- SliTraNet: slide transitions differ from generic shot boundaries,
  <https://arxiv.org/abs/2202.03540>.
- TransNet V2: temporal evidence for shot boundaries; its trained model is
  deliberately not a runtime requirement, <https://arxiv.org/abs/2008.04838>.
- PySceneDetect `ContentDetector`: HSV and edge differences with an adaptive
  rather than global threshold, and presentation timestamps instead of
  average-frame-rate arithmetic for variable-frame-rate video,
  <https://github.com/Breakthrough/PySceneDetect>.
- Adams and MacKay: cadence-free change-point inference,
  <https://arxiv.org/abs/0710.3742>.

## Evidence

ffmpeg selects one frame every Δt on the source presentation-time grid,
starting at `--start-offset`, scales it to at most 480 px width and pipes it
as BGR24. Δt is the multiple of the frame period closest to 0.5 s (0.48 s at
25 fps). For consecutive samples the detector computes six channels:

| Channel | Definition | Floor |
|---|---|---|
| SSIM loss | 1 − mean SSIM, 7×7 Gaussian window, σ = 1.5 | 0.085 |
| histogram | Bhattacharyya distance of 24×16 H–S histograms | 0.10 |
| edge change | changed / union pixels of dilated Canny(60, 180) edges | 0.22 |
| perceptual hash | fraction of differing bits of the 8×8 DCT hash of a 32×32 area-resized frame | 0.075 |
| coverage | fraction of 8×6 tiles whose mean absolute grey difference is at least 0.045 | 0.14 |
| luminance | mean absolute grey difference | 0.035 |

Each channel c gets the per-video threshold

    T_c = max(floor_c, median_c + 6 · 1.4826 · MAD_c),

without an upper-percentile term, so the transitions of a transition-rich
clip do not raise their own threshold. With r_c = min(x_c / T_c, 3) the score
is

    S = 0.28 r_ssim + 0.20 r_hist + 0.18 r_edge + 0.18 r_hash + 0.12 r_cov + 0.04 r_lum.

A sample is a candidate when S ≥ 1 + b, where b = clip(8 (threshold − 0.025),
−0.18, 0.30), and both of the following hold:

- global support: r_cov ≥ 1, r_hist ≥ 1, or all three structural channels
  (SSIM, edge, hash) at or above 1. The last case covers sparse pages in
  screen-share margins, which change few tiles.
- structural support: two structural channels at or above 1, or one with
  S ≥ 1.25 + b.

Candidates closer than `--min-scene-len` merge into one transition at their
highest score. A last transition is kept only if the recording continues for
at least `--min-scene-len` − Δt after it, which rejects end-of-recording
fades and flashes. Localized presenter motion and brightness-only flashes fail
the support rules. Audio and speech pauses are not used: they correlate weakly
with slide changes and fail on silent or edited material.

`transition_detection.json` stores the transitions, Δt, all thresholds and
every sample's channels, score and candidate flag.

## Implementation

The image operations in `internal/vision` follow the OpenCV 4 routines the
thresholds were calibrated with: 14-bit fixed-point grey conversion, the
integer 8-bit HSV conversion, OpenCV's area-resize weights, Canny with a 3×3
Sobel aperture, L1 gradient and its non-maximum suppression, and the
orthonormal DCT. `internal/vision/vision_test.go` checks them against values
computed with OpenCV 4.14.

On the same decoded frames the Go detector reproduces the OpenCV-based
detector exactly in edge change, hash and coverage, to 1e-8 in histogram and
luminance, and to 2e-4 in SSIM loss. The SSIM difference is float32 error on
the OpenCV side: on the pair with the largest difference, OpenCV gives
0.104724 and Go 0.104893, while a float64 evaluation gives 0.104894.

## Instructional-state filtering

Every supported visual change is a state, including a desktop, file chooser or
recording control. The multimodal description pass classifies each extracted
state as `SLIDE` or `NON-SLIDE`. A rejected state is removed from the deck,
its time joins the preceding accepted state (the following one at the start), and its classification and image
hash are stored under `rejected_states`; the detector's boundaries remain under
`raw_timestamps`. The image is renamed with a `.non-slide` suffix, so the
filter is reversible. A missing or contradictory frame type, or a `SLIDE`
answer without all five reconstruction sections, is a resumable failure and
never an implicit acceptance. The rejection plan is written before any rename;
a restart verifies the hashes and completes an interrupted rename set.

## Tests

`internal/detect/detect_test.go` writes synthetic recordings with known,
irregular transition times (`internal/synth`): a moving presenter-like
occluder, a full-frame brightness flash, a rapid pair after a long hold, dense
transitions, an end-of-recording fade, sparse pages in black margins and a
variable-frame-rate file. Every oracle transition must be found within one
sample plus the source frame period, and no flash or fade may create one.
