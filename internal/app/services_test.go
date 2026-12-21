package app

import (
	"encoding/base64"
	"encoding/json"
	"image"
	"image/color"
	"image/jpeg"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func noSleep(t *testing.T) *[]time.Duration {
	t.Helper()
	var slept []time.Duration
	old := sleep
	sleep = func(d time.Duration) { slept = append(slept, d) }
	t.Cleanup(func() { sleep = old })
	return &slept
}

type recorder struct {
	mu       sync.Mutex
	bodies   []map[string]any
	headers  []http.Header
	statuses []int
}

func llamaServer(t *testing.T, statuses []int, retryAfter string) (*httptest.Server, *recorder) {
	rec := &recorder{statuses: statuses}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Write([]byte(`{"data":[{"id":"advertised"}]}`))
			return
		}
		var body map[string]any
		json.NewDecoder(r.Body).Decode(&body)
		rec.mu.Lock()
		rec.bodies = append(rec.bodies, body)
		rec.headers = append(rec.headers, r.Header.Clone())
		status := http.StatusOK
		if len(rec.statuses) > 0 {
			status, rec.statuses = rec.statuses[0], rec.statuses[1:]
		}
		rec.mu.Unlock()
		if status != http.StatusOK {
			if retryAfter != "" {
				w.Header().Set("Retry-After", retryAfter)
			}
			w.WriteHeader(status)
			return
		}
		w.Write([]byte(`{"choices":[{"message":{"content":"<think>hidden</think>answer"}}]}`))
	}))
	t.Cleanup(srv.Close)
	t.Setenv("SLIDEGEIST_LLAMACPP_URL", srv.URL)
	modelOnce.Delete(srv.URL)
	return srv, rec
}

func writeJPEG(t *testing.T, path string, w, h int) {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.Set(x, y, color.RGBA{uint8(x), uint8(y), 128, 255})
		}
	}
	f, _ := os.Create(path)
	defer f.Close()
	jpeg.Encode(f, img, nil)
}

func imageSize(t *testing.T, body map[string]any) (int, int) {
	t.Helper()
	content := body["messages"].([]any)[0].(map[string]any)["content"].([]any)
	url := content[1].(map[string]any)["image_url"].(map[string]any)["url"].(string)
	_, encoded, _ := strings.Cut(url, ",")
	raw, _ := base64.StdEncoding.DecodeString(encoded)
	cfg, _, err := image.DecodeConfig(strings.NewReader(string(raw)))
	if err != nil {
		t.Fatal(err)
	}
	return cfg.Width, cfg.Height
}

func TestLlamaCompletionSendsImageModelAndKey(t *testing.T) {
	_, rec := llamaServer(t, nil, "")
	t.Setenv("SLIDEGEIST_LLAMACPP_MODEL", "")
	t.Setenv("SLIDEGEIST_LLAMACPP_API_KEY", "secret")
	t.Setenv("SLIDEGEIST_LLAMACPP_MAX_IMAGE_DIMENSION", "1024")
	path := filepath.Join(t.TempDir(), "slide.jpg")
	writeJPEG(t, path, 1920, 1080)
	got, err := llamaCppComplete("prompt", path, 512)
	if err != nil || got != "answer" {
		t.Fatalf("got %q, %v", got, err)
	}
	body := rec.bodies[0]
	if body["model"] != "advertised" || body["max_tokens"] != 512.0 || body["repeat_penalty"] != 1.1 {
		t.Fatalf("payload = %v", body)
	}
	if rec.headers[0].Get("Authorization") != "Bearer secret" {
		t.Fatal("gateway key not sent")
	}
	if w, h := imageSize(t, body); w != 1024 || h != 576 {
		t.Fatalf("service copy is %dx%d, want 1024x576", w, h)
	}
	if cfg, _ := os.Open(path); cfg != nil {
		c, _, _ := image.DecodeConfig(cfg)
		cfg.Close()
		if c.Width != 1920 {
			t.Fatal("frame on disk was modified")
		}
	}
}

func TestLlamaRetriesThenUsesFallbackModel(t *testing.T) {
	_, rec := llamaServer(t, []int{500, 500, 500, 200}, "")
	slept := noSleep(t)
	t.Setenv("SLIDEGEIST_LLAMACPP_MODEL", "mtp")
	t.Setenv("SLIDEGEIST_LLAMACPP_FALLBACK_MODEL", "plain")
	t.Setenv("SLIDEGEIST_LLAMACPP_ATTEMPTS", "3")
	got, err := llamaCppComplete("p", "", 256)
	if err != nil || got != "answer" {
		t.Fatalf("got %q, %v", got, err)
	}
	var models []any
	for _, b := range rec.bodies {
		models = append(models, b["model"])
	}
	if len(models) != 4 || models[2] != "mtp" || models[3] != "plain" {
		t.Fatalf("models = %v", models)
	}
	if len(*slept) != 2 || (*slept)[0] != 2*time.Second || (*slept)[1] != 4*time.Second {
		t.Fatalf("backoff = %v", *slept)
	}
}

func TestLlamaFailsWithoutFallback(t *testing.T) {
	llamaServer(t, []int{500, 500}, "")
	noSleep(t)
	t.Setenv("SLIDEGEIST_LLAMACPP_MODEL", "m")
	t.Setenv("SLIDEGEIST_LLAMACPP_FALLBACK_MODEL", "")
	t.Setenv("SLIDEGEIST_LLAMACPP_ATTEMPTS", "2")
	if _, err := llamaCppComplete("p", "", 256); err == nil || !strings.Contains(err.Error(), "after 2 attempts") {
		t.Fatalf("err = %v", err)
	}
}

func TestLlamaWaitsForFullGatewayWithoutSpendingAttempts(t *testing.T) {
	_, rec := llamaServer(t, []int{429, 503, 429, 200}, "0")
	slept := noSleep(t)
	t.Setenv("SLIDEGEIST_LLAMACPP_MODEL", "m")
	t.Setenv("SLIDEGEIST_LLAMACPP_ATTEMPTS", "1")
	t.Setenv("SLIDEGEIST_LLAMACPP_BUSY_WAIT", "600")
	if _, err := llamaCppComplete("p", "", 256); err != nil {
		t.Fatal(err)
	}
	if len(rec.bodies) != 4 || len(*slept) != 3 || (*slept)[0] != time.Second {
		t.Fatalf("requests %d, waits %v", len(rec.bodies), *slept)
	}
}

func TestLlamaBusyWaitIsBounded(t *testing.T) {
	llamaServer(t, []int{429, 429, 429, 429, 429, 429}, "")
	slept := noSleep(t)
	t.Setenv("SLIDEGEIST_LLAMACPP_MODEL", "m")
	t.Setenv("SLIDEGEIST_LLAMACPP_ATTEMPTS", "1")
	t.Setenv("SLIDEGEIST_LLAMACPP_BUSY_WAIT", "5")
	if _, err := llamaCppComplete("p", "", 256); err == nil {
		t.Fatal("expected failure once the busy budget is spent")
	}
	total := time.Duration(0)
	for _, d := range *slept {
		total += d
	}
	if total != 5*time.Second {
		t.Fatalf("waited %v, want 5s", total)
	}
}

func voxtralServer(t *testing.T, statuses []int) (*recorder, *[][]string) {
	rec := &recorder{statuses: statuses}
	var forms [][]string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		r.ParseMultipartForm(1 << 20)
		var fields []string
		for k, v := range r.MultipartForm.Value {
			fields = append(fields, k+"="+strings.Join(v, ","))
		}
		f, _, _ := r.FormFile("file")
		data, _ := io.ReadAll(f)
		fields = append(fields, "file="+string(data), "auth="+r.Header.Get("Authorization"))
		rec.mu.Lock()
		forms = append(forms, fields)
		status := http.StatusOK
		if len(rec.statuses) > 0 {
			status, rec.statuses = rec.statuses[0], rec.statuses[1:]
		}
		rec.mu.Unlock()
		w.WriteHeader(status)
		w.Write([]byte(`{"language":null,"segments":[{"start":0,"end":1.5,"text":" hi ","speaker_id":"speaker_7"}]}`))
	}))
	t.Cleanup(srv.Close)
	t.Setenv("SLIDEGEIST_MISTRAL_URL", srv.URL)
	t.Setenv("MISTRAL_API_KEY", "k")
	return rec, &forms
}

func TestVoxtralRequestFieldsAndCapacityWait(t *testing.T) {
	_, forms := voxtralServer(t, []int{429, 429, 200})
	slept := noSleep(t)
	audio := filepath.Join(t.TempDir(), "a.ogg")
	os.WriteFile(audio, []byte("AUDIO"), 0o644)
	out, err := voxtralTranscribe(audio, "voxtral-mini-latest", false)
	if err != nil {
		t.Fatal(err)
	}
	if len(*forms) != 3 || len(*slept) != 2 || (*slept)[1] != 4*time.Second {
		t.Fatalf("requests %d, waits %v", len(*forms), *slept)
	}
	got := strings.Join((*forms)[0], ";")
	for _, want := range []string{"diarize=false", "timestamp_granularities=segment", "model=voxtral-mini-latest", "file=AUDIO", "auth=Bearer k"} {
		if !strings.Contains(got, want) {
			t.Fatalf("missing %s in %s", want, got)
		}
	}
	if strings.Contains(got, "language") {
		t.Fatal("Mistral rejects a language field together with timestamp granularities")
	}
	language, segments := normalizeTranscript(out, false, "speaker_id")
	if language != "unknown" || len(segments) != 1 || segments[0].Text != "hi" || segments[0].Speaker != "speaker_7" {
		t.Fatalf("normalized %q %+v", language, segments)
	}
}

func TestVoxtralClientErrorIsNotRetried(t *testing.T) {
	_, forms := voxtralServer(t, []int{400})
	noSleep(t)
	audio := filepath.Join(t.TempDir(), "a.ogg")
	os.WriteFile(audio, []byte("x"), 0o644)
	if _, err := voxtralTranscribe(audio, "m", true); err == nil {
		t.Fatal("expected error")
	}
	if len(*forms) != 1 {
		t.Fatalf("400 was retried %d times", len(*forms))
	}
}

func TestIncompleteDescriptionIsRepairedWithImage(t *testing.T) {
	var prompts []string
	answers := []string{"0. FRAME TYPE\nSLIDE\n\n1. TITLE\nCut", description("SLIDE")}
	got, err := describeWithRepair(func(p string) (string, error) {
		prompts = append(prompts, p)
		a := answers[0]
		answers = answers[1:]
		return a, nil
	}, "spoken", "ocr . . . . text")
	if err != nil || got != description("SLIDE") {
		t.Fatalf("got %q %v", got, err)
	}
	if len(prompts) != 2 || !strings.Contains(prompts[1], "Incomplete attempt:\n0. FRAME TYPE") ||
		!strings.Contains(prompts[0], "OCR text: ocr [leader] text") {
		t.Fatalf("prompts = %q", prompts)
	}
}

func TestCleanTextKeepsSectionsAndDropsControls(t *testing.T) {
	in := "0. FRAME TYPE\nSLIDE\n\n\n\n1. TITLE\tÄquator \x07 ∇·B = 0 x²"
	// Spacing collapses before symbols are dropped, as before the port.
	want := "0. FRAME TYPE\nSLIDE\n\n1. TITLE Äquator  B = 0 x²"
	if got := CleanText(in); got != want {
		t.Fatalf("CleanText = %q, want %q", got, want)
	}
}
