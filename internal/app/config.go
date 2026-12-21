package app

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
)

// Defaults. Every service is local unless a run opts into the cloud.
const (
	DefaultSceneThreshold = 0.025
	DefaultMinSceneLen    = 0.75 // collapses a transition burst, not short legitimate slides
	DefaultStartOffset    = 3.0  // skips mouse movement while the recording starts
	DefaultImageFormat    = "jpg"

	DefaultTranscriber  = "whisper"
	DefaultWhisperModel = "large-v3-turbo"
	DefaultWhisperURL   = "http://127.0.0.1:8427"
	WhisperChunkSeconds = 120 // keeps each upload within whisper-server limits

	DefaultMistralURL   = "https://api.mistral.ai"
	DefaultVoxtralModel = "voxtral-mini-latest"
	// Mistral documents 3 h per request, but on 2026-11-16 it refused 38 min
	// requests with 429 backend_out_of_capacity for over half an hour while
	// 20 min requests passed within seconds.
	DefaultVoxtralMaxChunkS = 1200
	// Capacity refusals come in bursts; waiting for them must not spend the
	// error attempts.
	DefaultVoxtralBusyWait = 1800.0

	DefaultDescriber   = "local"
	DefaultLlamaCppURL = "http://127.0.0.1:8081"
	// Speculative-decoding builds can abort on dense image prompts; retry
	// rather than avoid them.
	DefaultLlamaCppAttempts = 3
	// A shared gateway answers 429/503 while its slots are full; waiting for
	// admission must not spend the error attempts.
	DefaultLlamaCppBusyWait = 600.0
	DefaultOpenRouterURL    = "https://openrouter.ai/api"
	// Gemma transcribes formulas well but classified most Goodnotes
	// screenshots (macOS menu bar, sharing banner) as NON-SLIDE over a full
	// lecture, which deletes them; it is therefore opt-in via --cloud.
	DefaultOpenRouterModel     = "google/gemma-4-26b-a4b-it"
	DefaultDescribeConcurrency = 8
)

func env(name, fallback string) string {
	if v, ok := os.LookupEnv(name); ok {
		return v
	}
	return fallback
}

func envTrim(name string) string { return strings.TrimSpace(os.Getenv(name)) }

func envInt(name string, fallback, minimum int) (int, error) {
	raw := env(name, strconv.Itoa(fallback))
	v, err := strconv.Atoi(strings.TrimSpace(raw))
	if err != nil {
		return 0, fmt.Errorf("%s must be an integer", name)
	}
	if v < minimum {
		return 0, fmt.Errorf("%s must be at least %d", name, minimum)
	}
	return v, nil
}

func envSeconds(name string, fallback float64) (float64, error) {
	raw := env(name, strconv.FormatFloat(fallback, 'f', -1, 64))
	v, err := strconv.ParseFloat(strings.TrimSpace(raw), 64)
	if err != nil || math.IsNaN(v) {
		return 0, fmt.Errorf("%s must be a number", name)
	}
	if v < 0 {
		return 0, fmt.Errorf("%s must not be negative", name)
	}
	return v, nil
}

func firstEnv(names ...string) string {
	for _, name := range names {
		if v := envTrim(name); v != "" {
			return v
		}
	}
	return ""
}

// LlamaCppURL is the multimodal chat endpoint base.
func LlamaCppURL() string {
	return strings.TrimRight(env("SLIDEGEIST_LLAMACPP_URL", DefaultLlamaCppURL), "/")
}

func llamaCppHeaders() map[string]string {
	if key := envTrim("SLIDEGEIST_LLAMACPP_API_KEY"); key != "" {
		return map[string]string{"Authorization": "Bearer " + key}
	}
	return nil
}

func whisperURL() string {
	return strings.TrimRight(env("SLIDEGEIST_WHISPER_URL", DefaultWhisperURL), "/")
}
func mistralURL() string {
	return strings.TrimRight(env("SLIDEGEIST_MISTRAL_URL", DefaultMistralURL), "/")
}
func openRouterURL() string {
	return strings.TrimRight(env("SLIDEGEIST_OPENROUTER_URL", DefaultOpenRouterURL), "/")
}

// MistralAPIKey prefers a project-specific key over the vendor variable.
func MistralAPIKey() string { return firstEnv("SLIDEGEIST_MISTRAL_API_KEY", "MISTRAL_API_KEY") }

// OpenRouterAPIKey prefers a project-specific key over the vendor variable.
func OpenRouterAPIKey() string {
	return firstEnv("SLIDEGEIST_OPENROUTER_API_KEY", "OPENROUTER_API_KEY")
}

func voxtralModel() string {
	return strings.TrimSpace(env("SLIDEGEIST_VOXTRAL_MODEL", DefaultVoxtralModel))
}
func openRouterModel() string {
	return strings.TrimSpace(env("SLIDEGEIST_OPENROUTER_MODEL", DefaultOpenRouterModel))
}

func llamaCppModelOverride() string { return envTrim("SLIDEGEIST_LLAMACPP_MODEL") }
func llamaCppFallbackModel() string { return envTrim("SLIDEGEIST_LLAMACPP_FALLBACK_MODEL") }
func llamaCppAttempts() (int, error) {
	return envInt("SLIDEGEIST_LLAMACPP_ATTEMPTS", DefaultLlamaCppAttempts, 1)
}
func llamaCppMaxTokens() (int, error) { return envInt("SLIDEGEIST_LLAMACPP_MAX_TOKENS", 1024, 256) }
func maxImageDimension() (int, error) {
	return envInt("SLIDEGEIST_LLAMACPP_MAX_IMAGE_DIMENSION", 1024, 256)
}
func voxtralMaxChunkS() (int, error) {
	return envInt("SLIDEGEIST_VOXTRAL_MAX_CHUNK_S", DefaultVoxtralMaxChunkS, 60)
}
func describeConcurrency() (int, error) {
	return envInt("SLIDEGEIST_DESCRIBE_CONCURRENCY", DefaultDescribeConcurrency, 1)
}
func llamaCppBusyWait() (float64, error) {
	return envSeconds("SLIDEGEIST_LLAMACPP_BUSY_WAIT", DefaultLlamaCppBusyWait)
}
func voxtralBusyWait() (float64, error) {
	return envSeconds("SLIDEGEIST_VOXTRAL_BUSY_WAIT", DefaultVoxtralBusyWait)
}
