package app

import (
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// IsURL reports whether input names a remote video.
func IsURL(input string) bool {
	return (strings.HasPrefix(input, "http://") || strings.HasPrefix(input, "https://") ||
		strings.HasPrefix(input, "www.")) && len(input) > 7
}

var opencastEvent = regexp.MustCompile(`https?://([\w.:-]+)/(?:play|portal/watch|paella/ui/watch\.html\?id=)/?([0-9a-fA-F-]{36})`)
var tugrazPortal = regexp.MustCompile(`^https?://tube\.tugraz\.at/portal/watch/([0-9a-fA-F-]+)`)

// translateURL maps the TU Graz portal URL to the player URL yt-dlp knows.
func translateURL(url string) string {
	if m := tugrazPortal.FindStringSubmatch(url); m != nil {
		return "https://tube.tugraz.at/paella/ui/watch.html?id=" + m[1]
	}
	return url
}

// OutputName is the default output directory name for a URL. Opencast
// events are named by event id, which needs no login to determine.
func OutputName(url, browser string) (string, error) {
	if m := opencastEvent.FindStringSubmatch(url); m != nil {
		return m[2], nil
	}
	name, err := ytdlp(browser, "--print", "filename", "-o", "%(title)s.%(ext)s", "--skip-download", translateURL(url))
	if err != nil {
		return "", fmt.Errorf("failed to get video filename from %s: %w", url, err)
	}
	return stem(strings.TrimSpace(name)), nil
}

func ytdlp(browser string, args ...string) (string, error) {
	if _, err := exec.LookPath("yt-dlp"); err != nil {
		return "", errors.New("yt-dlp is not installed; install it to download from this site")
	}
	if browser != "" {
		args = append([]string{"--cookies-from-browser", browser}, args...)
	}
	cmd := exec.Command("yt-dlp", args...)
	var stderr strings.Builder
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return "", fmt.Errorf("yt-dlp: %v: %s", err, strings.TrimSpace(tail(stderr.String(), 400)))
	}
	return string(out), nil
}

func tail(s string, n int) string {
	if len(s) > n {
		return s[len(s)-n:]
	}
	return s
}

// opencastCookie reuses an SSO session cached by another tool instead of
// re-implementing the login.
func opencastCookie(host string) string {
	path := os.Getenv("SLIDEGEIST_OPENCAST_SESSION")
	if path == "" {
		home, _ := os.UserHomeDir()
		path = filepath.Join(home, ".config/helpy/tube_session.json")
	}
	if strings.HasPrefix(path, "~/") {
		home, _ := os.UserHomeDir()
		path = filepath.Join(home, path[2:])
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	var payload struct {
		Cookies map[string][]struct {
			Name  string `json:"name"`
			Value string `json:"value"`
		} `json:"cookies"`
	}
	if json.Unmarshal(data, &payload) != nil {
		return ""
	}
	var pairs []string
	for _, c := range payload.Cookies[host] {
		if c.Name != "" {
			pairs = append(pairs, c.Name+"="+c.Value)
		}
	}
	return strings.Join(pairs, "; ")
}

func collectTracks(node any, out *[]map[string]any) {
	switch v := node.(type) {
	case map[string]any:
		if _, ok := v["url"].(string); ok {
			*out = append(*out, v)
		}
		for _, child := range v {
			collectTracks(child, out)
		}
	case []any:
		for _, child := range v {
			collectTracks(child, out)
		}
	}
}

var opencastHTTP = &http.Client{Timeout: 60 * time.Second}

// resolveOpencast finds a downloadable track. The external API reports
// "media: []" for some older events whose MP4 tracks the search API still
// lists, so both are asked. A progressive MP4 beats HLS, which is paced by
// the stream. A refused request is reported, because the yt-dlp fallback
// then fails with an unrelated 404 on the player page.
func resolveOpencast(url string) (media, cookie string, err error) {
	m := opencastEvent.FindStringSubmatch(url)
	if m == nil {
		return "", "", nil
	}
	host, id := m[1], m[2]
	cookie = opencastCookie(host)
	var candidates []map[string]any
	var refused []string
	for _, endpoint := range []string{"api/events/" + id + "/publications", "search/episode.json?id=" + id} {
		req, _ := http.NewRequest(http.MethodGet, "https://"+host+"/"+endpoint, nil)
		if cookie != "" {
			req.Header.Set("Cookie", cookie)
		}
		if resp, err := opencastHTTP.Do(req); err == nil {
			if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
				refused = append(refused, fmt.Sprintf("%s: HTTP %d", strings.SplitN(endpoint, "?", 2)[0], resp.StatusCode))
			}
			var payload any
			if resp.StatusCode < 400 && json.NewDecoder(resp.Body).Decode(&payload) == nil {
				collectTracks(payload, &candidates)
			}
			resp.Body.Close()
		}
		best, bestSize := "", int64(-1)
		for _, t := range candidates {
			u := t["url"].(string)
			if !strings.HasSuffix(u, ".mp4") || !strings.Contains(u, "/static/") {
				continue
			}
			size := int64(0)
			switch s := t["size"].(type) {
			case float64:
				size = int64(s)
			case string:
				size, _ = strconv.ParseInt(s, 10, 64)
			}
			if size > bestSize {
				best, bestSize = u, size
			}
		}
		if best != "" {
			slog.Info(fmt.Sprintf("Resolved Opencast event %s to a progressive MP4", id[:8]))
			return best, cookie, nil
		}
	}
	for _, t := range candidates {
		if u := t["url"].(string); strings.Contains(u, ".m3u8") {
			slog.Info(fmt.Sprintf("Opencast event %s has no progressive MP4; falling back to HLS", id[:8]))
			return u, cookie, nil
		}
	}
	if len(refused) > 0 {
		return "", "", fmt.Errorf("Opencast refused event %s (%s); the session cookie is missing or expired, refresh it or set SLIDEGEIST_OPENCAST_SESSION",
			id, strings.Join(refused, ", "))
	}
	return "", "", nil
}

// downloadOpencast copies the streams at network speed, without re-encoding.
func downloadOpencast(url, dir string) (string, error) {
	mediaURL, cookie, err := resolveOpencast(url)
	if mediaURL == "" {
		return "", err
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	id := opencastEvent.FindStringSubmatch(url)[2]
	destination := filepath.Join(dir, id+".mp4")
	if st, err := os.Stat(destination); err == nil && st.Size() > 0 {
		slog.Info("Reusing existing download " + filepath.Base(destination))
		return destination, nil
	}
	args := []string{"-nostdin", "-loglevel", "error"}
	if cookie != "" {
		args = append(args, "-headers", "Cookie: "+cookie+"\r\n")
	}
	args = append(args, "-i", mediaURL, "-c", "copy", "-movflags", "+faststart", "-y", destination)
	slog.Info("Downloading Opencast media with ffmpeg (stream copy, no realtime pacing)")
	out, err := exec.Command("ffmpeg", args...).CombinedOutput()
	if st, statErr := os.Stat(destination); err != nil || statErr != nil || st.Size() == 0 {
		os.Remove(destination)
		return "", fmt.Errorf("opencast download failed for %s: %s", id, strings.TrimSpace(tail(string(out), 400)))
	}
	return destination, nil
}

// Download fetches a video into dir, reusing an earlier download.
func Download(url, dir, browser string) (string, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	path, opencastErr := downloadOpencast(url, dir)
	if opencastErr != nil {
		slog.Warn(fmt.Sprintf("Opencast direct download failed (%v); falling back to yt-dlp", opencastErr))
	} else if path != "" {
		return path, nil
	}
	target := translateURL(url)
	template := filepath.Join(dir, "%(title)s.%(ext)s")
	if name, err := ytdlp(browser, "--print", "filename", "-o", template, "--skip-download", target); err == nil {
		if existing := strings.TrimSpace(name); existing != "" {
			if _, err := os.Stat(existing); err == nil {
				slog.Info("Reusing existing video: " + existing)
				return existing, nil
			}
		}
	}
	slog.Info("Downloading video from: " + target)
	out, err := ytdlp(browser, "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
		"--merge-output-format", "mp4", "-o", template, "--print", "after_move:filepath", "--no-simulate", target)
	if err != nil {
		return "", fmt.Errorf("video download failed: %w", errors.Join(opencastErr, err))
	}
	lines := strings.Split(strings.TrimSpace(out), "\n")
	path = strings.TrimSpace(lines[len(lines)-1])
	if _, err := os.Stat(path); err != nil {
		return "", fmt.Errorf("downloaded file not found: %s", path)
	}
	slog.Info("Downloaded video to: " + path)
	return path, nil
}
