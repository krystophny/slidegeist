package app

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/jpeg"
	_ "image/png"
	"io"
	"log/slog"
	"math"
	"mime"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/krystophny/slidegeist/internal/jsonx"
	"github.com/krystophny/slidegeist/internal/vision"
)

// sleep is replaced in tests.
var sleep = time.Sleep

// HTTPError is a non-2xx answer.
type HTTPError struct {
	Status     int
	Body       string
	RetryAfter string
}

func (e *HTTPError) Error() string {
	return fmt.Sprintf("HTTP %d: %s", e.Status, truncate(e.Body, 400))
}

func truncate(s string, n int) string {
	r := []rune(s)
	if len(r) > n {
		return string(r[:n])
	}
	return s
}

// client returns an HTTP client whose timeout bounds the wait for the answer
// to start, like a socket timeout, not the whole upload.
func client(timeout time.Duration) *http.Client {
	return &http.Client{Transport: &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		DialContext:           (&net.Dialer{Timeout: 30 * time.Second}).DialContext,
		TLSHandshakeTimeout:   30 * time.Second,
		ResponseHeaderTimeout: timeout,
	}}
}

func doJSON(method, url string, payload any, headers map[string]string, timeout time.Duration) (map[string]any, error) {
	var body io.Reader
	if payload != nil {
		data, err := jsonx.Marshal(payload)
		if err != nil {
			return nil, err
		}
		body = bytes.NewReader(data)
	}
	req, err := http.NewRequestWithContext(context.Background(), method, url, body)
	if err != nil {
		return nil, err
	}
	if payload != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	return send(client(timeout), req)
}

func send(c *http.Client, req *http.Request) (map[string]any, error) {
	resp, err := c.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 400 {
		return nil, &HTTPError{Status: resp.StatusCode, Body: string(raw), RetryAfter: resp.Header.Get("Retry-After")}
	}
	out := map[string]any{}
	if len(bytes.TrimSpace(raw)) == 0 {
		return out, nil
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, fmt.Errorf("invalid JSON from %s: %w", req.URL.Host, err)
	}
	return out, nil
}

// busyBudget is the admission wait shared by all requests for one item.
type busyBudget struct {
	remaining, delay float64
}

func retryAfter(e *HTTPError, fallback float64) float64 {
	if e.RetryAfter == "" {
		return fallback
	}
	v, err := strconv.ParseFloat(strings.TrimSpace(e.RetryAfter), 64)
	if err != nil || math.IsInf(v, 0) || math.IsNaN(v) {
		return fallback
	}
	return v
}

func llamaCppPost(endpoint string, payload map[string]any, timeout time.Duration, busy *busyBudget) (map[string]any, error) {
	for {
		out, err := doJSON(http.MethodPost, endpoint, payload, llamaCppHeaders(), timeout)
		var httpErr *HTTPError
		if err == nil || !errors.As(err, &httpErr) || (httpErr.Status != 429 && httpErr.Status != 503) || busy.remaining <= 0 {
			return out, err
		}
		// At least 1 s per wait, so Retry-After: 0 cannot spin.
		pause := math.Min(math.Min(math.Max(retryAfter(httpErr, busy.delay), 1), 60), busy.remaining)
		slog.Info(fmt.Sprintf("llama.cpp gateway busy (HTTP %d); waiting %.0fs", httpErr.Status, pause))
		sleep(time.Duration(pause * float64(time.Second)))
		busy.remaining -= pause
		busy.delay = math.Min(busy.delay*2, 60)
	}
}

var (
	modelOnce sync.Map // base URL -> advertised model id
)

// llamaCppModel returns the first model the server advertises.
func llamaCppModel() string {
	base := LlamaCppURL()
	if v, ok := modelOnce.Load(base); ok {
		return v.(string)
	}
	payload, err := doJSON(http.MethodGet, base+"/v1/models", nil, llamaCppHeaders(), 5*time.Second)
	model := ""
	if err == nil {
		model = advertisedModel(payload)
	} else {
		slog.Debug("could not query llama.cpp models", "error", err)
	}
	modelOnce.Store(base, model)
	return model
}

func advertisedModel(payload map[string]any) string {
	if data, ok := payload["data"].([]any); ok {
		for _, item := range data {
			if m, ok := item.(map[string]any); ok {
				if id, ok := m["id"].(string); ok && id != "" {
					return id
				}
			}
		}
	}
	if models, ok := payload["models"].([]any); ok {
		for _, item := range models {
			if m, ok := item.(map[string]any); ok {
				for _, key := range []string{"model", "name"} {
					if id, ok := m[key].(string); ok && id != "" {
						return id
					}
				}
			}
		}
	}
	return ""
}

var thinkBlock = regexp.MustCompile(`(?is)<think>.*?</think>`)
var openThink = regexp.MustCompile(`(?is)<think>.*`)

// stripReasoning removes reasoning blocks, including one cut off by the token limit.
func stripReasoning(text string) string {
	text = thinkBlock.ReplaceAllString(text, "")
	text = openThink.ReplaceAllString(text, "")
	return strings.TrimSpace(text)
}

func completionText(response map[string]any, service string) (string, error) {
	choices, ok := response["choices"].([]any)
	if !ok || len(choices) == 0 {
		return "", fmt.Errorf("%s returned no completion choices", service)
	}
	choice, ok := choices[0].(map[string]any)
	if !ok {
		return "", fmt.Errorf("%s returned an invalid completion payload", service)
	}
	message, _ := choice["message"].(map[string]any)
	content, present := message["content"]
	if !present || content == nil {
		return "", nil
	}
	text, ok := content.(string)
	if !ok {
		return "", fmt.Errorf("%s completion text was not a string", service)
	}
	return stripReasoning(text), nil
}

func messageContent(prompt, imagePath string) (any, error) {
	if imagePath == "" {
		return prompt, nil
	}
	url, err := imageDataURL(imagePath)
	if err != nil {
		return nil, err
	}
	return []any{
		map[string]any{"type": "text", "text": prompt},
		map[string]any{"type": "image_url", "image_url": map[string]any{"url": url}},
	}, nil
}

// llamaCppComplete runs a chat completion against the multimodal server.
// Thinking is disabled through the chat template; any reasoning the server
// still emits is stripped.
func llamaCppComplete(prompt, imagePath string, maxTokens int) (string, error) {
	content, err := messageContent(prompt, imagePath)
	if err != nil {
		return "", err
	}
	payload := map[string]any{
		"messages":             []any{map[string]any{"role": "user", "content": content}},
		"max_tokens":           maxTokens,
		"temperature":          0.0,
		"repeat_penalty":       1.1,
		"chat_template_kwargs": map[string]any{"enable_thinking": false},
	}
	model := llamaCppModelOverride()
	if model == "" {
		model = llamaCppModel()
	}
	if model != "" {
		payload["model"] = model
	}
	attempts, err := llamaCppAttempts()
	if err != nil {
		return "", err
	}
	wait, err := llamaCppBusyWait()
	if err != nil {
		return "", err
	}
	busy := &busyBudget{remaining: wait, delay: 2}
	endpoint := LlamaCppURL() + "/v1/chat/completions"
	fallback := llamaCppFallbackModel()
	const timeout = 180 * time.Second
	delay := 2.0
	var response map[string]any
	for attempt := 1; ; attempt++ {
		response, err = llamaCppPost(endpoint, payload, timeout, busy)
		if err == nil {
			break
		}
		if attempt == attempts {
			if fallback != "" && payload["model"] != fallback {
				slog.Warn(fmt.Sprintf("llama.cpp failed %d times (%v); retrying once on fallback model %s", attempts, err, fallback))
				payload["model"] = fallback
				if response, err = llamaCppPost(endpoint, payload, timeout, busy); err != nil {
					return "", err
				}
				break
			}
			return "", fmt.Errorf("llama.cpp failed after %d attempts: %w", attempts, err)
		}
		slog.Warn(fmt.Sprintf("llama.cpp attempt %d/%d failed (%v); retrying in %.0fs", attempt, attempts, err, delay))
		sleep(time.Duration(delay * float64(time.Second)))
		delay *= 2
	}
	return completionText(response, "llama.cpp")
}

// openRouterComplete runs a vision chat completion against OpenRouter.
func openRouterComplete(prompt, imagePath, model string, maxTokens int) (string, error) {
	key := OpenRouterAPIKey()
	if key == "" {
		return "", errors.New("OPENROUTER_API_KEY is not set; export it or drop --cloud to describe slides with the local llama.cpp server")
	}
	content, err := messageContent(prompt, imagePath)
	if err != nil {
		return "", err
	}
	payload := map[string]any{
		"model": model, "max_tokens": maxTokens, "temperature": 0.0,
		"messages": []any{map[string]any{"role": "user", "content": content}},
	}
	headers := map[string]string{
		"Authorization": "Bearer " + key,
		"HTTP-Referer":  "https://github.com/krystophny/slidegeist",
		"X-Title":       "slidegeist",
	}
	endpoint := openRouterURL() + "/v1/chat/completions"
	const attempts = 3
	delay := 2.0
	var last error
	for attempt := 1; attempt <= attempts; attempt++ {
		response, err := doJSON(http.MethodPost, endpoint, payload, headers, 180*time.Second)
		if err == nil {
			return completionText(response, "openrouter")
		}
		last = err
		var httpErr *HTTPError
		if errors.As(err, &httpErr) && httpErr.Status != 429 && httpErr.Status < 500 {
			return "", fmt.Errorf("openrouter %w", err)
		}
		if attempt == attempts {
			break
		}
		slog.Warn(fmt.Sprintf("OpenRouter attempt %d/%d failed (%v); retrying in %.0fs", attempt, attempts, err, delay))
		sleep(time.Duration(delay * float64(time.Second)))
		delay *= 4
	}
	return "", fmt.Errorf("openrouter failed after %d attempts: %w", attempts, last)
}

// imageDataURL inlines an image, shrinking only the copy sent to the
// service; the extracted frame on disk keeps its full resolution.
func imageDataURL(path string) (string, error) {
	limit, err := maxImageDimension()
	if err != nil {
		return "", err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	img, _, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		return "", fmt.Errorf("decoding %s: %w", path, err)
	}
	b := img.Bounds()
	if max(b.Dx(), b.Dy()) <= limit {
		mimeType := mime.TypeByExtension(strings.ToLower(filepath.Ext(path)))
		if mimeType == "" {
			mimeType = "image/jpeg"
		}
		return "data:" + mimeType + ";base64," + base64.StdEncoding.EncodeToString(raw), nil
	}
	w, h := thumbnailSize(b.Dx(), b.Dy(), limit)
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, vision.ResizeLanczos(img, w, h), &jpeg.Options{Quality: 90}); err != nil {
		return "", err
	}
	return "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(buf.Bytes()), nil
}

// thumbnailSize fits w x h into limit x limit preserving the aspect ratio.
func thumbnailSize(w, h, limit int) (int, int) {
	aspect := float64(w) / float64(h)
	if aspect >= 1 {
		return limit, max(1, int(math.Round(float64(limit)/aspect)))
	}
	return max(1, int(math.Round(float64(limit)*aspect))), limit
}

// postFile uploads one file as multipart form data, streaming it from disk.
func postFile(endpoint string, fields [][2]string, path string, headers map[string]string, timeout time.Duration) (map[string]any, error) {
	var prefix bytes.Buffer
	boundary := fmt.Sprintf("slidegeist-%d", time.Now().UnixNano())
	for _, f := range fields {
		fmt.Fprintf(&prefix, "--%s\r\nContent-Disposition: form-data; name=%q\r\n\r\n%s\r\n", boundary, f[0], f[1])
	}
	mimeType := mime.TypeByExtension(filepath.Ext(path))
	if mimeType == "" {
		mimeType = "application/octet-stream"
	}
	fmt.Fprintf(&prefix, "--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=%q\r\nContent-Type: %s\r\n\r\n",
		boundary, filepath.Base(path), mimeType)
	suffix := []byte(fmt.Sprintf("\r\n--%s--\r\n", boundary))
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	st, err := file.Stat()
	if err != nil {
		return nil, err
	}
	body := io.MultiReader(bytes.NewReader(prefix.Bytes()), file, bytes.NewReader(suffix))
	req, err := http.NewRequest(http.MethodPost, endpoint, body)
	if err != nil {
		return nil, err
	}
	req.ContentLength = int64(prefix.Len()) + st.Size() + int64(len(suffix))
	req.Header.Set("Content-Type", "multipart/form-data; boundary="+boundary)
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	return send(client(timeout), req)
}

func whisperTranscribe(audio, model string) (map[string]any, error) {
	fields := [][2]string{
		{"model", model}, {"language", "auto"}, {"response_format", "verbose_json"},
		{"timestamp_granularities[]", "segment"}, {"timestamp_granularities[]", "word"},
	}
	out, err := postFile(whisperURL()+"/v1/audio/transcriptions", fields, audio, nil, 1800*time.Second)
	if err != nil {
		return nil, fmt.Errorf("whisper %w", err)
	}
	return out, nil
}

// voxtralTranscribe sends one audio file to Mistral. Mistral rejects a
// language field together with timestamp granularities, accepts only one
// granularity, and with diarization only "segment".
func voxtralTranscribe(audio, model string, diarize bool) (map[string]any, error) {
	key := MistralAPIKey()
	if key == "" {
		return nil, errors.New("MISTRAL_API_KEY is not set; export it or transcribe with the local Whisper server")
	}
	fields := [][2]string{{"model", model}, {"diarize", strconv.FormatBool(diarize)}, {"timestamp_granularities", "segment"}}
	headers := map[string]string{"Authorization": "Bearer " + key}
	wait, err := voxtralBusyWait()
	if err != nil {
		return nil, err
	}
	busy := &busyBudget{remaining: wait, delay: 2}
	const attempts = 3
	delay := 2.0
	var last error
	for attempt := 0; ; {
		out, err := postFile(mistralURL()+"/v1/audio/transcriptions", fields, audio, headers, 1800*time.Second)
		if err == nil {
			return out, nil
		}
		last = fmt.Errorf("voxtral %w", err)
		var httpErr *HTTPError
		if errors.As(err, &httpErr) {
			if (httpErr.Status == 429 || httpErr.Status == 503) && busy.remaining > 0 {
				pause := math.Min(math.Min(busy.delay, 120), busy.remaining)
				slog.Warn(fmt.Sprintf("Mistral transcription at capacity (HTTP %d); waiting %.0fs", httpErr.Status, pause))
				sleep(time.Duration(pause * float64(time.Second)))
				busy.remaining -= pause
				busy.delay = math.Min(busy.delay*2, 120)
				continue
			}
			if httpErr.Status != 429 && httpErr.Status < 500 {
				return nil, last
			}
		}
		attempt++
		if attempt >= attempts {
			break
		}
		slog.Warn(fmt.Sprintf("Voxtral attempt %d/%d failed (%v); retrying in %.0fs", attempt, attempts, last, delay))
		sleep(time.Duration(delay * float64(time.Second)))
		delay *= 4
	}
	return nil, fmt.Errorf("voxtral failed after %d attempts: %w", attempts, last)
}
